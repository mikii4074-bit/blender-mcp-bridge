"""Blender 5.0+ MCP Bridge Extension.

Provides a localhost TCP bridge and 3D Viewport UI panel so an external MCP
server (such as Antigravity) can inspect and control Blender safely on the
main thread.
"""

from __future__ import annotations

import bpy
from bpy.props import BoolProperty, IntProperty, StringProperty

from .server import get_server, start_server, stop_server

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 9876


class BLENDERMCP_AddonPreferences(bpy.types.AddonPreferences):
    """Preferences for configuring the Blender MCP Bridge socket server."""

    bl_idname = __package__

    host: StringProperty(
        name="Host",
        description="Bind address for the local MCP bridge (keep 127.0.0.1 for local only)",
        default=DEFAULT_HOST,
    )
    port: IntProperty(
        name="Port",
        description="TCP port for the MCP bridge",
        default=DEFAULT_PORT,
        min=1024,
        max=65535,
    )
    auto_start: BoolProperty(
        name="Auto-Start on Blender Launch",
        description="Automatically start the MCP bridge server when Blender loads",
        default=True,
    )

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        col = layout.column(align=True)
        col.prop(self, "host")
        col.prop(self, "port")
        col.prop(self, "auto_start")

        srv = get_server()
        row = layout.row()
        if srv is not None and srv.is_running:
            row.label(text=f"Status: Running on {srv.host}:{srv.port}", icon="CHECKMARK")
            row.operator("blendermcp.stop_server", text="Stop Server", icon="PAUSE")
        else:
            row.label(text="Status: Stopped", icon="X")
            row.operator("blendermcp.start_server", text="Start Server", icon="PLAY")


def _get_prefs() -> BLENDERMCP_AddonPreferences | None:
    addon = bpy.context.preferences.addons.get(__package__)
    if addon is not None:
        return addon.preferences
    return None


class BLENDERMCP_OT_StartServer(bpy.types.Operator):
    """Start the Blender MCP Bridge TCP server."""

    bl_idname = "blendermcp.start_server"
    bl_label = "Start MCP Server"
    bl_options = {"REGISTER"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        prefs = _get_prefs()
        host = prefs.host if prefs else DEFAULT_HOST
        port = prefs.port if prefs else DEFAULT_PORT
        try:
            start_server(host=host, port=port)
        except OSError as exc:
            self.report({"ERROR"}, f"Failed to start MCP server on {host}:{port}: {exc}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Blender MCP Bridge listening on {host}:{port}")
        return {"FINISHED"}


class BLENDERMCP_OT_StopServer(bpy.types.Operator):
    """Stop the Blender MCP Bridge TCP server."""

    bl_idname = "blendermcp.stop_server"
    bl_label = "Stop MCP Server"
    bl_options = {"REGISTER"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        stop_server()
        self.report({"INFO"}, "Blender MCP Bridge stopped")
        return {"FINISHED"}


class BLENDERMCP_PT_Panel(bpy.types.Panel):
    """Sidebar panel in the 3D Viewport for managing the MCP Bridge."""

    bl_label = "Blender MCP Bridge"
    bl_idname = "VIEW3D_PT_blender_mcp"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MCP"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        prefs = _get_prefs()
        srv = get_server()

        box = layout.box()
        if srv is not None and srv.is_running:
            box.label(text="Connected / Listening", icon="LINKED")
            box.label(text=f"{srv.host}:{srv.port}", icon="NETWORK_DRIVE")
            box.operator("blendermcp.stop_server", text="Stop Bridge", icon="PAUSE")
        else:
            box.label(text="Bridge Stopped", icon="UNLINKED")
            if prefs is not None:
                box.label(text=f"Target: {prefs.host}:{prefs.port}")
            box.operator("blendermcp.start_server", text="Start Bridge", icon="PLAY")

        if prefs is not None:
            col = layout.column(align=True)
            col.prop(prefs, "port")
            col.prop(prefs, "auto_start")


CLASSES = (
    BLENDERMCP_AddonPreferences,
    BLENDERMCP_OT_StartServer,
    BLENDERMCP_OT_StopServer,
    BLENDERMCP_PT_Panel,
)


def _auto_start_callback() -> float | None:
    prefs = _get_prefs()
    should_start = prefs.auto_start if prefs else True
    if should_start and get_server() is None:
        host = prefs.host if prefs else DEFAULT_HOST
        port = prefs.port if prefs else DEFAULT_PORT
        try:
            start_server(host=host, port=port)
            print(f"[Blender MCP Bridge] Listening on {host}:{port}")
        except OSError as exc:
            print(f"[Blender MCP Bridge] Auto-start failed on {host}:{port}: {exc}")
    return None


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.app.timers.register(_auto_start_callback, first_interval=0.5)


def unregister() -> None:
    if bpy.app.timers.is_registered(_auto_start_callback):
        bpy.app.timers.unregister(_auto_start_callback)
    stop_server()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
