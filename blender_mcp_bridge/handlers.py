"""Blender 5.0+ command handlers executed on Blender's main thread."""

from __future__ import annotations

import base64
import contextlib
import io
import json
import math
import os
import tempfile
import time
from typing import Any

import bmesh
import bpy
import mathutils

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_PRINCIPLED_ALIASES: dict[str, str] = {
    "base_color": "Base Color",
    "base color": "Base Color",
    "color": "Base Color",
    "metallic": "Metallic",
    "roughness": "Roughness",
    "ior": "IOR",
    "alpha": "Alpha",
    "specular": "Specular IOR Level",
    "specular_ior_level": "Specular IOR Level",
    "specular ior level": "Specular IOR Level",
    "transmission": "Transmission Weight",
    "transmission_weight": "Transmission Weight",
    "transmission weight": "Transmission Weight",
    "coat": "Coat Weight",
    "coat_weight": "Coat Weight",
    "coat weight": "Coat Weight",
    "coat_roughness": "Coat Roughness",
    "coat roughness": "Coat Roughness",
    "emission": "Emission Color",
    "emission_color": "Emission Color",
    "emission color": "Emission Color",
    "emission_strength": "Emission Strength",
    "emission strength": "Emission Strength",
    "subsurface": "Subsurface Weight",
    "subsurface_weight": "Subsurface Weight",
    "subsurface weight": "Subsurface Weight",
    "sheen": "Sheen Weight",
    "sheen_weight": "Sheen Weight",
    "sheen weight": "Sheen Weight",
}


def _json_safe(value: Any, depth: int = 0) -> Any:
    """Convert Blender math/RNA objects into JSON-serializable Python primitives."""
    if depth > 6:
        return repr(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (mathutils.Vector, mathutils.Euler, mathutils.Color, mathutils.Quaternion)):
        return [round(float(x), 6) for x in value]
    if isinstance(value, mathutils.Matrix):
        return [[round(float(cell), 6) for cell in row] for row in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v, depth + 1) for v in value]
    if isinstance(value, bpy.types.bpy_struct):
        name = getattr(value, "name", None)
        return f"<{type(value).__name__} {name!r}>" if name else repr(value)
    return repr(value)


def _to_radians(values: list[float] | tuple[float, ...] | None, degrees: bool) -> list[float] | None:
    if values is None:
        return None
    if degrees:
        return [math.radians(float(v)) for v in values]
    return [float(v) for v in values]


def _normalize_rgba(color: list[float] | tuple[float, ...]) -> tuple[float, float, float, float]:
    if len(color) == 3:
        return (float(color[0]), float(color[1]), float(color[2]), 1.0)
    if len(color) == 4:
        return (float(color[0]), float(color[1]), float(color[2]), float(color[3]))
    raise ValueError(f"Expected RGB (3) or RGBA (4) sequence, got {len(color)} values.")


def _ensure_material_node_tree(mat: bpy.types.Material) -> bpy.types.NodeTree:
    """Return a material's node tree without triggering Blender 5.0 use_nodes warnings."""
    if mat.node_tree is None and hasattr(mat, "use_nodes"):
        mat.use_nodes = True
    if mat.node_tree is None:
        raise RuntimeError(f"Material '{mat.name}' has no node_tree.")
    return mat.node_tree


def _get_object(name: str) -> bpy.types.Object:
    obj = bpy.data.objects.get(name)
    if obj is None:
        raise KeyError(f"Object '{name}' not found in scene.")
    return obj


def _get_target_collection(collection_name: str | None) -> bpy.types.Collection:
    if not collection_name:
        return bpy.context.scene.collection
    col = bpy.data.collections.get(collection_name)
    if col is None:
        col = bpy.data.collections.new(collection_name)
        bpy.context.scene.collection.children.link(col)
    return col


def _link_and_select(obj: bpy.types.Object, collection: bpy.types.Collection) -> None:
    if obj.name not in collection.objects:
        collection.objects.link(obj)
    for other in bpy.context.selected_objects:
        other.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def _find_view3d_override() -> dict[str, Any] | None:
    wm = bpy.context.window_manager
    if wm is None:
        return None
    for window in wm.windows:
        screen = window.screen
        if screen is None:
            continue
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            region = next((r for r in area.regions if r.type == "WINDOW"), None)
            space = next((s for s in area.spaces if s.type == "VIEW_3D"), None)
            if region is not None and space is not None:
                return {
                    "window": window,
                    "screen": screen,
                    "area": area,
                    "region": region,
                    "space_data": space,
                }
    return None


def _resolve_render_engine(engine: str) -> str:
    upper = engine.strip().upper()
    aliases = {
        "EEVEE": "BLENDER_EEVEE",
        "BLENDER_EEVEE": "BLENDER_EEVEE",
        "BLENDER_EEVEE_NEXT": "BLENDER_EEVEE",
        "CYCLES": "CYCLES",
        "WORKBENCH": "BLENDER_WORKBENCH",
        "BLENDER_WORKBENCH": "BLENDER_WORKBENCH",
    }
    candidate = aliases.get(upper, upper)
    enum_items = bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items
    valid_ids = {item.identifier for item in enum_items}
    if candidate in valid_ids:
        return candidate
    if candidate == "BLENDER_EEVEE" and "BLENDER_EEVEE_NEXT" in valid_ids:
        return "BLENDER_EEVEE_NEXT"
    raise ValueError(f"Unsupported render engine '{engine}'. Valid engines: {sorted(valid_ids)}")


def _apply_look_at(obj: bpy.types.Object, target: list[float] | str) -> None:
    """Orient a camera or light toward either a 3D point [x,y,z] or an object name."""
    if isinstance(target, str):
        target_obj = _get_object(target)
        target_pos = target_obj.matrix_world.translation
    else:
        if len(target) != 3:
            raise ValueError("look_at coordinates must have exactly 3 floats [x, y, z].")
        target_pos = mathutils.Vector((float(target[0]), float(target[1]), float(target[2])))

    direction = target_pos - obj.location
    if direction.length < 1e-6:
        return
    rot_quat = direction.to_track_quat("-Z", "Y")
    obj.rotation_euler = rot_quat.to_euler()


def _create_torus_bmesh(
    bm: bmesh.types.BMesh,
    major_radius: float = 1.0,
    minor_radius: float = 0.25,
    major_segments: int = 48,
    minor_segments: int = 12,
) -> None:
    rings: list[list[bmesh.types.BMVert]] = []
    for i in range(major_segments):
        theta = (2.0 * math.pi * i) / major_segments
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        ring: list[bmesh.types.BMVert] = []
        for j in range(minor_segments):
            phi = (2.0 * math.pi * j) / minor_segments
            r = major_radius + minor_radius * math.cos(phi)
            x = r * cos_t
            y = r * sin_t
            z = minor_radius * math.sin(phi)
            ring.append(bm.verts.new((x, y, z)))
        rings.append(ring)

    for i in range(major_segments):
        next_i = (i + 1) % major_segments
        for j in range(minor_segments):
            next_j = (j + 1) % minor_segments
            bm.faces.new(
                (rings[i][j], rings[next_i][j], rings[next_i][next_j], rings[i][next_j])
            )


def _build_primitive_mesh(primitive: str, name: str, size: float, segments: int) -> bpy.types.Mesh:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    try:
        kind = primitive.upper()
        radius = size * 0.5
        if kind == "CUBE":
            bmesh.ops.create_cube(bm, size=size)
        elif kind == "PLANE":
            bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=radius)
        elif kind == "GRID":
            bmesh.ops.create_grid(bm, x_segments=max(2, segments), y_segments=max(2, segments), size=radius)
        elif kind == "CIRCLE":
            bmesh.ops.create_circle(bm, cap_ends=True, cap_tris=False, radius=radius, segments=max(3, segments))
        elif kind == "UV_SPHERE":
            bmesh.ops.create_uvsphere(bm, u_segments=max(8, segments), v_segments=max(4, segments // 2), radius=radius)
        elif kind == "ICO_SPHERE":
            bmesh.ops.create_icosphere(bm, subdivisions=2, radius=radius)
        elif kind == "CYLINDER":
            bmesh.ops.create_cone(
                bm,
                cap_ends=True,
                cap_tris=False,
                segments=max(3, segments),
                radius1=radius,
                radius2=radius,
                depth=size,
            )
        elif kind == "CONE":
            bmesh.ops.create_cone(
                bm,
                cap_ends=True,
                cap_tris=False,
                segments=max(3, segments),
                radius1=radius,
                radius2=0.0,
                depth=size,
            )
        elif kind == "MONKEY":
            bmesh.ops.create_monkey(bm)
            if abs(size - 2.0) > 1e-6:
                scale_factor = size / 2.0
                bmesh.ops.scale(bm, vec=(scale_factor, scale_factor, scale_factor), verts=bm.verts)
        elif kind == "TORUS":
            _create_torus_bmesh(bm, major_radius=radius, minor_radius=radius * 0.25)
        else:
            raise ValueError(f"Unknown mesh primitive '{primitive}'.")
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    return mesh


def _serialize_object_summary(obj: bpy.types.Object) -> dict[str, Any]:
    return {
        "name": obj.name,
        "type": obj.type,
        "location": [round(float(v), 4) for v in obj.location],
        "rotation_deg": [round(math.degrees(float(v)), 3) for v in obj.rotation_euler],
        "scale": [round(float(v), 4) for v in obj.scale],
        "dimensions": [round(float(v), 4) for v in obj.dimensions],
        "visible_viewport": not obj.hide_viewport,
        "visible_render": not obj.hide_render,
        "parent": obj.parent.name if obj.parent else None,
        "materials": [slot.material.name for slot in obj.material_slots if slot.material],
    }


def _read_png_as_base64(filepath: str) -> str:
    with open(filepath, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------


def handle_ping(_params: dict[str, Any]) -> dict[str, Any]:
    scene = bpy.context.scene
    return {
        "blender_version": bpy.app.version_string,
        "blender_version_tuple": list(bpy.app.version),
        "scene": scene.name,
        "render_engine": scene.render.engine,
        "filepath": bpy.data.filepath or None,
        "object_count": len(scene.objects),
    }


def handle_get_scene_info(params: dict[str, Any]) -> dict[str, Any]:
    scene = bpy.context.scene
    include_objects = bool(params.get("include_objects", True))
    max_objects = int(params.get("max_objects", 200))

    collections_info = [
        {
            "name": col.name,
            "objects": [obj.name for obj in col.objects],
        }
        for col in bpy.data.collections
    ]

    info: dict[str, Any] = {
        "blender_version": bpy.app.version_string,
        "scene_name": scene.name,
        "filepath": bpy.data.filepath or None,
        "frame_current": scene.frame_current,
        "frame_start": scene.frame_start,
        "frame_end": scene.frame_end,
        "active_object": bpy.context.active_object.name if bpy.context.active_object else None,
        "active_camera": scene.camera.name if scene.camera else None,
        "render": {
            "engine": scene.render.engine,
            "resolution_x": scene.render.resolution_x,
            "resolution_y": scene.render.resolution_y,
            "resolution_percentage": scene.render.resolution_percentage,
            "film_transparent": scene.render.film_transparent,
            "samples": (
                scene.cycles.samples
                if scene.render.engine == "CYCLES"
                else getattr(scene.eevee, "taa_render_samples", None)
            ),
        },
        "color_management": {
            "view_transform": scene.view_settings.view_transform,
            "look": scene.view_settings.look,
            "exposure": round(float(scene.view_settings.exposure), 4),
        },
        "world": scene.world.name if scene.world else None,
        "collections": collections_info,
        "object_count": len(scene.objects),
        "materials": [mat.name for mat in bpy.data.materials],
    }

    if include_objects:
        info["objects"] = [
            _serialize_object_summary(obj) for obj in list(scene.objects)[:max_objects]
        ]
    return info


def handle_get_object_info(params: dict[str, Any]) -> dict[str, Any]:
    name = str(params["name"])
    obj = _get_object(name)

    data: dict[str, Any] = _serialize_object_summary(obj)
    data["world_matrix"] = _json_safe(obj.matrix_world)
    data["bound_box"] = [[round(float(c), 4) for c in corner] for corner in obj.bound_box]
    data["collections"] = [col.name for col in obj.users_collection]
    data["modifiers"] = [
        {"name": mod.name, "type": mod.type, "show_viewport": mod.show_viewport, "show_render": mod.show_render}
        for mod in obj.modifiers
    ]
    data["constraints"] = [
        {"name": con.name, "type": con.type, "enabled": not con.mute}
        for con in obj.constraints
    ]
    data["custom_properties"] = {
        k: _json_safe(obj[k]) for k in obj.keys() if k != "_RNA_UI"
    }

    if obj.type == "MESH" and isinstance(obj.data, bpy.types.Mesh):
        mesh = obj.data
        data["mesh"] = {
            "vertices": len(mesh.vertices),
            "edges": len(mesh.edges),
            "polygons": len(mesh.polygons),
            "uv_layers": [uv.name for uv in mesh.uv_layers],
        }
    elif obj.type == "CAMERA" and isinstance(obj.data, bpy.types.Camera):
        cam = obj.data
        data["camera"] = {
            "lens": cam.lens,
            "sensor_width": cam.sensor_width,
            "clip_start": cam.clip_start,
            "clip_end": cam.clip_end,
            "dof_use": cam.dof.use_dof,
            "dof_focus_distance": cam.dof.focus_distance,
        }
    elif obj.type == "LIGHT" and isinstance(obj.data, bpy.types.Light):
        light = obj.data
        data["light"] = {
            "light_type": light.type,
            "energy": light.energy,
            "color": [round(float(c), 4) for c in light.color],
        }
    return data


def handle_create_object(params: dict[str, Any]) -> dict[str, Any]:
    kind = str(params.get("object_type", "CUBE")).upper()
    name = params.get("name") or kind.title()
    location = params.get("location") or [0.0, 0.0, 0.0]
    rotation = params.get("rotation")
    degrees = bool(params.get("rotation_degrees", True))
    scale = params.get("scale")
    size = float(params.get("size", 2.0))
    segments = int(params.get("segments", 32))
    collection = _get_target_collection(params.get("collection"))

    mesh_primitives = {
        "CUBE", "UV_SPHERE", "ICO_SPHERE", "CYLINDER", "CONE",
        "TORUS", "PLANE", "MONKEY", "CIRCLE", "GRID",
    }

    if kind in mesh_primitives:
        mesh = _build_primitive_mesh(kind, name=name, size=size, segments=segments)
        obj = bpy.data.objects.new(name, mesh)
    elif kind == "EMPTY":
        obj = bpy.data.objects.new(name, None)
        obj.empty_display_size = size * 0.5
    elif kind == "CAMERA":
        cam_data = bpy.data.cameras.new(name)
        obj = bpy.data.objects.new(name, cam_data)
    elif kind.startswith("LIGHT"):
        light_type = params.get("light_type", "AREA").upper()
        if kind != "LIGHT":
            light_type = kind.replace("LIGHT_", "")
        light_data = bpy.data.lights.new(name, type=light_type)
        obj = bpy.data.objects.new(name, light_data)
    elif kind == "TEXT":
        curve_data = bpy.data.curves.new(name=name, type="FONT")
        curve_data.body = str(params.get("text", "Text"))
        obj = bpy.data.objects.new(name, curve_data)
    else:
        raise ValueError(f"Unsupported object_type '{kind}'.")

    obj.location = (float(location[0]), float(location[1]), float(location[2]))
    rot_rad = _to_radians(rotation, degrees)
    if rot_rad is not None:
        obj.rotation_euler = tuple(rot_rad)
    if scale is not None:
        obj.scale = (float(scale[0]), float(scale[1]), float(scale[2]))

    _link_and_select(obj, collection)
    if params.get("smooth_shading") and obj.type == "MESH":
        mesh_data = obj.data
        mesh_data.polygons.foreach_set("use_smooth", [True] * len(mesh_data.polygons))
        mesh_data.update()

    if params.get("material"):
        handle_set_material({"object_name": obj.name, **params["material"]})

    return _serialize_object_summary(obj)


def handle_modify_object(params: dict[str, Any]) -> dict[str, Any]:
    name = str(params["name"])
    obj = _get_object(name)

    if params.get("delete"):
        deleted_name = obj.name
        bpy.data.objects.remove(obj, do_unlink=True)
        return {"deleted": deleted_name}

    if params.get("duplicate"):
        dup = obj.copy()
        if obj.data is not None:
            dup.data = obj.data.copy()
        dup.name = str(params.get("new_name") or f"{obj.name}_copy")
        for col in obj.users_collection or [bpy.context.scene.collection]:
            col.objects.link(dup)
        obj = dup
    elif params.get("new_name"):
        obj.name = str(params["new_name"])

    if "location" in params and params["location"] is not None:
        loc = params["location"]
        obj.location = (float(loc[0]), float(loc[1]), float(loc[2]))

    if "rotation" in params and params["rotation"] is not None:
        degrees = bool(params.get("rotation_degrees", True))
        rot_rad = _to_radians(params["rotation"], degrees)
        obj.rotation_euler = tuple(rot_rad)

    if "scale" in params and params["scale"] is not None:
        sc = params["scale"]
        obj.scale = (float(sc[0]), float(sc[1]), float(sc[2]))

    if "parent" in params:
        parent_name = params["parent"]
        obj.parent = _get_object(parent_name) if parent_name else None

    if "visible_viewport" in params and params["visible_viewport"] is not None:
        obj.hide_viewport = not bool(params["visible_viewport"])

    if "visible_render" in params and params["visible_render"] is not None:
        obj.hide_render = not bool(params["visible_render"])

    if "smooth_shading" in params and params["smooth_shading"] is not None and obj.type == "MESH":
        smooth = bool(params["smooth_shading"])
        mesh_data = obj.data
        mesh_data.polygons.foreach_set("use_smooth", [smooth] * len(mesh_data.polygons))
        mesh_data.update()

    if params.get("look_at") is not None:
        _apply_look_at(obj, params["look_at"])

    return _serialize_object_summary(obj)


def handle_add_modifier(params: dict[str, Any]) -> dict[str, Any]:
    obj = _get_object(str(params["object_name"]))
    mod_type = str(params["modifier_type"]).upper()
    mod_name = str(params.get("name") or mod_type.title())
    mod = obj.modifiers.new(name=mod_name, type=mod_type)

    settings = params.get("settings") or {}
    applied: dict[str, Any] = {}
    for key, value in settings.items():
        if not hasattr(mod, key):
            raise AttributeError(f"Modifier '{mod.type}' has no property '{key}'.")
        if key == "object" and isinstance(value, str):
            value = _get_object(value)
        setattr(mod, key, value)
        applied[key] = _json_safe(getattr(mod, key))

    if params.get("apply"):
        override = _find_view3d_override() or {}
        bpy.context.view_layer.objects.active = obj
        with bpy.context.temp_override(**override, active_object=obj, object=obj):
            bpy.ops.object.modifier_apply(modifier=mod.name)
        return {"object": obj.name, "applied_modifier": mod_name, "type": mod_type}

    return {"object": obj.name, "modifier": mod.name, "type": mod.type, "settings": applied}


def handle_set_material(params: dict[str, Any]) -> dict[str, Any]:
    obj = _get_object(str(params["object_name"]))
    if not hasattr(obj.data, "materials"):
        raise TypeError(f"Object '{obj.name}' of type '{obj.type}' does not support materials.")

    mat_name = str(params.get("material_name") or f"{obj.name}_Mat")
    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        mat = bpy.data.materials.new(name=mat_name)

    tree = _ensure_material_node_tree(mat)
    bsdf = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        tree.nodes.clear()
        bsdf = tree.nodes.new(type="ShaderNodeBsdfPrincipled")
        output = tree.nodes.new(type="ShaderNodeOutputMaterial")
        tree.links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])

    # Assign common PBR properties
    direct_fields = {
        "base_color": "Base Color",
        "metallic": "Metallic",
        "roughness": "Roughness",
        "ior": "IOR",
        "alpha": "Alpha",
        "emission_color": "Emission Color",
        "emission_strength": "Emission Strength",
        "transmission": "Transmission Weight",
        "coat_weight": "Coat Weight",
        "subsurface": "Subsurface Weight",
    }

    applied_inputs: dict[str, Any] = {}
    all_props: dict[str, Any] = dict(params.get("inputs") or {})
    for param_key, socket_name in direct_fields.items():
        if param_key in params and params[param_key] is not None:
            all_props[socket_name] = params[param_key]

    for raw_key, raw_val in all_props.items():
        socket_name = _PRINCIPLED_ALIASES.get(raw_key.lower(), raw_key)
        socket = bsdf.inputs.get(socket_name)
        if socket is None:
            available = [s.name for s in bsdf.inputs]
            raise KeyError(f"Principled BSDF input '{raw_key}' not found. Available: {available}")
        if socket.type == "RGBA":
            socket.default_value = _normalize_rgba(raw_val)
        else:
            socket.default_value = float(raw_val)
        applied_inputs[socket_name] = _json_safe(socket.default_value)

    if len(obj.data.materials) == 0:
        obj.data.materials.append(mat)
    else:
        slot_index = int(params.get("slot_index", 0))
        while len(obj.data.materials) <= slot_index:
            obj.data.materials.append(None)
        obj.data.materials[slot_index] = mat

    return {
        "object": obj.name,
        "material": mat.name,
        "inputs": applied_inputs,
    }


def handle_setup_camera(params: dict[str, Any]) -> dict[str, Any]:
    name = str(params.get("name", "Camera"))
    obj = bpy.data.objects.get(name)
    if obj is None:
        cam_data = bpy.data.cameras.new(name)
        obj = bpy.data.objects.new(name, cam_data)
        _link_and_select(obj, _get_target_collection(params.get("collection")))
    elif obj.type != "CAMERA":
        raise TypeError(f"Existing object '{name}' is '{obj.type}', not CAMERA.")

    if params.get("location") is not None:
        loc = params["location"]
        obj.location = (float(loc[0]), float(loc[1]), float(loc[2]))
    if params.get("rotation") is not None:
        rot = _to_radians(params["rotation"], bool(params.get("rotation_degrees", True)))
        obj.rotation_euler = tuple(rot)
    if params.get("look_at") is not None:
        _apply_look_at(obj, params["look_at"])

    cam: bpy.types.Camera = obj.data
    if params.get("lens") is not None:
        cam.lens = float(params["lens"])
    if params.get("clip_start") is not None:
        cam.clip_start = float(params["clip_start"])
    if params.get("clip_end") is not None:
        cam.clip_end = float(params["clip_end"])
    if params.get("dof_distance") is not None:
        cam.dof.use_dof = True
        cam.dof.focus_distance = float(params["dof_distance"])
        if params.get("fstop") is not None:
            cam.dof.aperture_fstop = float(params["fstop"])

    if params.get("set_active", True):
        bpy.context.scene.camera = obj

    return {
        "name": obj.name,
        "location": _json_safe(obj.location),
        "rotation_deg": [round(math.degrees(v), 3) for v in obj.rotation_euler],
        "lens": cam.lens,
        "is_active_camera": bpy.context.scene.camera == obj,
    }


def handle_setup_light(params: dict[str, Any]) -> dict[str, Any]:
    name = str(params.get("name", "Light"))
    light_type = str(params.get("light_type", "AREA")).upper()
    obj = bpy.data.objects.get(name)
    if obj is None:
        light_data = bpy.data.lights.new(name, type=light_type)
        obj = bpy.data.objects.new(name, light_data)
        _link_and_select(obj, _get_target_collection(params.get("collection")))
    elif obj.type != "LIGHT":
        raise TypeError(f"Existing object '{name}' is '{obj.type}', not LIGHT.")
    else:
        obj.data.type = light_type

    light: bpy.types.Light = obj.data
    if params.get("location") is not None:
        loc = params["location"]
        obj.location = (float(loc[0]), float(loc[1]), float(loc[2]))
    if params.get("rotation") is not None:
        rot = _to_radians(params["rotation"], bool(params.get("rotation_degrees", True)))
        obj.rotation_euler = tuple(rot)
    if params.get("look_at") is not None:
        _apply_look_at(obj, params["look_at"])
    if params.get("energy") is not None:
        light.energy = float(params["energy"])
    if params.get("color") is not None:
        c = params["color"]
        light.color = (float(c[0]), float(c[1]), float(c[2]))
    if params.get("size") is not None:
        if light.type == "AREA":
            light.size = float(params["size"])
        elif light.type in {"POINT", "SPOT"}:
            light.shadow_soft_size = float(params["size"])
        elif light.type == "SUN":
            light.angle = math.radians(float(params["size"]))
    if params.get("spot_size_deg") is not None and light.type == "SPOT":
        light.spot_size = math.radians(float(params["spot_size_deg"]))

    return {
        "name": obj.name,
        "light_type": light.type,
        "energy": light.energy,
        "color": _json_safe(light.color),
        "location": _json_safe(obj.location),
    }


def handle_set_render_settings(params: dict[str, Any]) -> dict[str, Any]:
    scene = bpy.context.scene
    render = scene.render

    if params.get("engine") is not None:
        render.engine = _resolve_render_engine(str(params["engine"]))
    if params.get("resolution_x") is not None:
        render.resolution_x = int(params["resolution_x"])
    if params.get("resolution_y") is not None:
        render.resolution_y = int(params["resolution_y"])
    if params.get("resolution_percentage") is not None:
        render.resolution_percentage = int(params["resolution_percentage"])
    if params.get("film_transparent") is not None:
        render.film_transparent = bool(params["film_transparent"])
    if params.get("samples") is not None:
        samples = int(params["samples"])
        if render.engine == "CYCLES":
            scene.cycles.samples = samples
        elif hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = samples
    if params.get("use_denoising") is not None and render.engine == "CYCLES":
        scene.cycles.use_denoising = bool(params["use_denoising"])
    if params.get("view_transform") is not None:
        scene.view_settings.view_transform = str(params["view_transform"])
    if params.get("look") is not None:
        scene.view_settings.look = str(params["look"])
    if params.get("exposure") is not None:
        scene.view_settings.exposure = float(params["exposure"])
    if params.get("frame_current") is not None:
        scene.frame_set(int(params["frame_current"]))

    return {
        "engine": render.engine,
        "resolution_x": render.resolution_x,
        "resolution_y": render.resolution_y,
        "resolution_percentage": render.resolution_percentage,
        "film_transparent": render.film_transparent,
        "view_transform": scene.view_settings.view_transform,
        "look": scene.view_settings.look,
        "exposure": round(float(scene.view_settings.exposure), 4),
    }


def handle_capture_viewport(params: dict[str, Any]) -> dict[str, Any]:
    scene = bpy.context.scene
    width = int(params.get("width", 960))
    height = int(params.get("height", 540))
    shading_type = params.get("shading")
    camera_view = params.get("camera_view")

    fd, temp_path = tempfile.mkstemp(prefix="blender_mcp_vp_", suffix=".png")
    os.close(fd)

    render = scene.render
    prev_filepath = render.filepath
    prev_format = render.image_settings.file_format
    prev_x = render.resolution_x
    prev_y = render.resolution_y
    prev_pct = render.resolution_percentage

    override = _find_view3d_override()
    prev_shading = None
    prev_persp = None
    space = override["space_data"] if override else None

    try:
        render.filepath = temp_path
        render.image_settings.file_format = "PNG"
        render.resolution_x = width
        render.resolution_y = height
        render.resolution_percentage = 100

        if override is not None and space is not None:
            if shading_type:
                prev_shading = space.shading.type
                space.shading.type = str(shading_type).upper()
            if camera_view is not None:
                prev_persp = space.region_3d.view_perspective
                space.region_3d.view_perspective = "CAMERA" if camera_view else "PERSP"
            with bpy.context.temp_override(**override):
                bpy.ops.render.opengl(write_still=True)
            method = "opengl_viewport"
        else:
            bpy.ops.render.render(write_still=True)
            method = "fallback_render"

        image_b64 = _read_png_as_base64(temp_path)
    finally:
        if space is not None:
            if prev_shading is not None:
                space.shading.type = prev_shading
            if prev_persp is not None:
                space.region_3d.view_perspective = prev_persp
        render.filepath = prev_filepath
        render.image_settings.file_format = prev_format
        render.resolution_x = prev_x
        render.resolution_y = prev_y
        render.resolution_percentage = prev_pct
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass

    return {
        "method": method,
        "width": width,
        "height": height,
        "image_base64": image_b64,
        "mime_type": "image/png",
    }


def handle_render_image(params: dict[str, Any]) -> dict[str, Any]:
    scene = bpy.context.scene
    render = scene.render

    output_path = params.get("output_path")
    cleanup_temp = False
    if not output_path:
        fd, output_path = tempfile.mkstemp(prefix="blender_mcp_render_", suffix=".png")
        os.close(fd)
        cleanup_temp = True

    prev_filepath = render.filepath
    prev_format = render.image_settings.file_format
    prev_x = render.resolution_x
    prev_y = render.resolution_y
    prev_pct = render.resolution_percentage
    prev_engine = render.engine
    prev_samples = (
        scene.cycles.samples
        if render.engine == "CYCLES"
        else getattr(scene.eevee, "taa_render_samples", None)
    )

    # Temporarily pause any active RENDERED 3D Viewport to avoid GPU/EEVEE contention.
    paused_spaces: list[tuple[Any, str]] = []
    wm = bpy.context.window_manager
    if wm is not None:
        for win in wm.windows:
            if win.screen is None:
                continue
            for area in win.screen.areas:
                if area.type == "VIEW_3D":
                    for space in area.spaces:
                        if space.type == "VIEW_3D" and space.shading.type == "RENDERED":
                            paused_spaces.append((space, "RENDERED"))
                            space.shading.type = "SOLID"

    started = time.perf_counter()
    try:
        if params.get("engine"):
            render.engine = _resolve_render_engine(str(params["engine"]))
        if params.get("resolution_x"):
            render.resolution_x = int(params["resolution_x"])
        if params.get("resolution_y"):
            render.resolution_y = int(params["resolution_y"])
        if params.get("resolution_percentage"):
            render.resolution_percentage = int(params["resolution_percentage"])
        if params.get("samples"):
            samples = int(params["samples"])
            if render.engine == "CYCLES":
                scene.cycles.samples = samples
            elif hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
                scene.eevee.taa_render_samples = samples

        render.filepath = os.path.abspath(output_path)
        render.image_settings.file_format = "PNG"
        bpy.ops.render.render(write_still=True)

        image_b64 = _read_png_as_base64(render.filepath)
        actual_path = None if cleanup_temp else render.filepath
        out_w = int(render.resolution_x * render.resolution_percentage / 100)
        out_h = int(render.resolution_y * render.resolution_percentage / 100)
        used_engine = render.engine
    finally:
        render.filepath = prev_filepath
        render.image_settings.file_format = prev_format
        render.resolution_x = prev_x
        render.resolution_y = prev_y
        render.resolution_percentage = prev_pct
        render.engine = prev_engine
        if prev_samples is not None:
            if prev_engine == "CYCLES":
                scene.cycles.samples = prev_samples
            elif hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
                scene.eevee.taa_render_samples = prev_samples
        if cleanup_temp and os.path.exists(output_path):
            try:
                os.remove(output_path)
            except OSError:
                pass
        for space, prev_mode in paused_spaces:
            try:
                space.shading.type = prev_mode
            except Exception:
                pass

    return {
        "engine": used_engine,
        "width": out_w,
        "height": out_h,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "saved_path": actual_path,
        "image_base64": image_b64,
        "mime_type": "image/png",
    }


def handle_execute_code(params: dict[str, Any]) -> dict[str, Any]:
    code = str(params["code"])
    namespace: dict[str, Any] = {
        "__builtins__": __builtins__,
        "bpy": bpy,
        "bmesh": bmesh,
        "mathutils": mathutils,
        "math": math,
        "os": os,
        "json": json,
    }

    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
        exec(compile(code, "<blender_mcp_exec>", "exec"), namespace, namespace)

    return {
        "stdout": stdout_buf.getvalue(),
        "stderr": stderr_buf.getvalue(),
        "result": _json_safe(namespace.get("result")),
    }


def handle_manage_file(params: dict[str, Any]) -> dict[str, Any]:
    action = str(params["action"]).lower()
    filepath = params.get("filepath")

    if action == "new_scene":
        use_empty = bool(params.get("empty", False))
        bpy.ops.wm.read_factory_settings(use_empty=use_empty)
        return {"action": "new_scene", "empty": use_empty, "object_count": len(bpy.context.scene.objects)}

    if not filepath:
        raise ValueError(f"Action '{action}' requires 'filepath'.")
    abs_path = os.path.abspath(str(filepath))
    ext = os.path.splitext(abs_path)[1].lower()

    if action == "open_blend":
        bpy.ops.wm.open_mainfile(filepath=abs_path)
        return {"action": "open_blend", "filepath": abs_path, "object_count": len(bpy.context.scene.objects)}

    if action == "save_blend":
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=abs_path)
        return {"action": "save_blend", "filepath": abs_path}

    if action == "import_file":
        if ext in {".glb", ".gltf"}:
            bpy.ops.import_scene.gltf(filepath=abs_path)
        elif ext == ".fbx":
            bpy.ops.import_scene.fbx(filepath=abs_path)
        elif ext == ".obj":
            bpy.ops.wm.obj_import(filepath=abs_path)
        elif ext == ".stl":
            bpy.ops.wm.stl_import(filepath=abs_path)
        elif ext in {".usd", ".usda", ".usdc", ".usdz"}:
            bpy.ops.wm.usd_import(filepath=abs_path)
        elif ext == ".ply":
            bpy.ops.wm.ply_import(filepath=abs_path)
        else:
            raise ValueError(f"Unsupported import extension '{ext}'.")
        return {"action": "import_file", "filepath": abs_path, "object_count": len(bpy.context.scene.objects)}

    if action == "export_file":
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        selected_only = bool(params.get("selected_only", False))
        if ext in {".glb", ".gltf"}:
            export_fmt = "GLB" if ext == ".glb" else "GLTF_SEPARATE"
            bpy.ops.export_scene.gltf(
                filepath=abs_path,
                export_format=export_fmt,
                use_selection=selected_only,
            )
        elif ext == ".fbx":
            bpy.ops.export_scene.fbx(filepath=abs_path, use_selection=selected_only)
        elif ext == ".obj":
            bpy.ops.wm.obj_export(filepath=abs_path, export_selected_objects=selected_only)
        elif ext == ".stl":
            bpy.ops.wm.stl_export(filepath=abs_path, export_selected_objects=selected_only)
        elif ext in {".usd", ".usda", ".usdc", ".usdz"}:
            bpy.ops.wm.usd_export(filepath=abs_path, selected_objects_only=selected_only)
        elif ext == ".ply":
            bpy.ops.wm.ply_export(filepath=abs_path, export_selected_objects=selected_only)
        else:
            raise ValueError(f"Unsupported export extension '{ext}'.")
        return {"action": "export_file", "filepath": abs_path}

    raise ValueError(f"Unknown file action '{action}'.")


COMMAND_HANDLERS = {
    "ping": handle_ping,
    "get_scene_info": handle_get_scene_info,
    "get_object_info": handle_get_object_info,
    "create_object": handle_create_object,
    "modify_object": handle_modify_object,
    "add_modifier": handle_add_modifier,
    "set_material": handle_set_material,
    "setup_camera": handle_setup_camera,
    "setup_light": handle_setup_light,
    "set_render_settings": handle_set_render_settings,
    "capture_viewport": handle_capture_viewport,
    "render_image": handle_render_image,
    "execute_code": handle_execute_code,
    "manage_file": handle_manage_file,
}


def dispatch_command(command: str, params: dict[str, Any]) -> dict[str, Any]:
    handler = COMMAND_HANDLERS.get(command)
    if handler is None:
        raise ValueError(
            f"Unknown command '{command}'. Available commands: {sorted(COMMAND_HANDLERS)}"
        )
    return handler(params)
