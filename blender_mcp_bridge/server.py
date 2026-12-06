"""Thread-safe localhost TCP server and Blender main-thread command dispatcher."""

from __future__ import annotations

import atexit
import json
import queue
import socket
import struct
import threading
import traceback
from dataclasses import dataclass
from typing import Any

import bpy

from .handlers import dispatch_command

HEADER_STRUCT = struct.Struct("!I")
MAX_MESSAGE_BYTES = 64 * 1024 * 1024  # 64 MiB safety cap
TIMER_INTERVAL_SECONDS = 0.02


@dataclass
class _QueuedCommand:
    command: str
    params: dict[str, Any]
    done_event: threading.Event
    response: dict[str, Any] | None = None


def _recv_exact(sock: socket.socket, length: int) -> bytes | None:
    chunks: list[bytes] = []
    remaining = length
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_framed_json(sock: socket.socket) -> dict[str, Any] | None:
    """Read a 4-byte length-prefixed UTF-8 JSON message from a socket."""
    header = _recv_exact(sock, HEADER_STRUCT.size)
    if header is None:
        return None
    (payload_len,) = HEADER_STRUCT.unpack(header)
    if payload_len > MAX_MESSAGE_BYTES:
        raise ValueError(f"Payload too large: {payload_len} bytes")
    payload = _recv_exact(sock, payload_len)
    if payload is None:
        return None
    return json.loads(payload.decode("utf-8"))


def write_framed_json(sock: socket.socket, data: dict[str, Any]) -> None:
    """Write a 4-byte length-prefixed UTF-8 JSON message to a socket."""
    encoded = json.dumps(data, ensure_ascii=False).encode("utf-8")
    sock.sendall(HEADER_STRUCT.pack(len(encoded)) + encoded)


class BlenderMCPServer:
    """TCP server running in a daemon thread that executes commands on Blender's main thread."""

    def __init__(self, host: str = "127.0.0.1", port: int = 9876) -> None:
        self.host = host
        self.port = port
        self._sock: socket.socket | None = None
        self._running = False
        self._accept_thread: threading.Thread | None = None
        self._command_queue: queue.Queue[_QueuedCommand] = queue.Queue()

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> None:
        if self._running:
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.port))
        sock.listen(8)
        sock.settimeout(0.5)
        self._sock = sock
        self._running = True

        if not bpy.app.timers.is_registered(self._process_queue):
            bpy.app.timers.register(
                self._process_queue,
                first_interval=TIMER_INTERVAL_SECONDS,
                persistent=True,
            )

        self._accept_thread = threading.Thread(
            target=self._accept_loop,
            name="BlenderMCPAcceptLoop",
            daemon=True,
        )
        self._accept_thread.start()

    def stop(self) -> None:
        self._running = False
        if bpy.app.timers.is_registered(self._process_queue):
            bpy.app.timers.unregister(self._process_queue)

        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

        if self._accept_thread is not None and self._accept_thread.is_alive():
            self._accept_thread.join(timeout=1.5)
        self._accept_thread = None

        # Unblock any pending callers so background client threads exit promptly.
        while not self._command_queue.empty():
            try:
                item = self._command_queue.get_nowait()
            except queue.Empty:
                break
            item.response = {"ok": False, "error": "Blender MCP Bridge is shutting down."}
            item.done_event.set()

    def _accept_loop(self) -> None:
        while self._running and self._sock is not None:
            try:
                client, _addr = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(
                target=self._handle_client,
                args=(client,),
                name="BlenderMCPClient",
                daemon=True,
            ).start()

    def _handle_client(self, client: socket.socket) -> None:
        with client:
            client.settimeout(300.0)
            while self._running:
                try:
                    request = read_framed_json(client)
                except (OSError, ValueError, json.JSONDecodeError) as exc:
                    try:
                        write_framed_json(client, {"ok": False, "error": str(exc)})
                    except OSError:
                        pass
                    break

                if request is None:
                    break

                command = str(request.get("command", ""))
                params = request.get("params") or {}
                if not isinstance(params, dict):
                    write_framed_json(
                        client,
                        {"ok": False, "error": "Field 'params' must be a JSON object."},
                    )
                    continue

                item = _QueuedCommand(
                    command=command,
                    params=params,
                    done_event=threading.Event(),
                )
                self._command_queue.put(item)
                completed = item.done_event.wait(timeout=300.0)
                if not completed:
                    response = {
                        "ok": False,
                        "error": f"Command '{command}' timed out waiting for Blender main thread.",
                    }
                else:
                    response = item.response or {
                        "ok": False,
                        "error": "Internal error: missing response.",
                    }

                try:
                    write_framed_json(client, response)
                except OSError:
                    break

    def _process_queue(self) -> float | None:
        if not self._running:
            return None

        while not self._command_queue.empty():
            try:
                item = self._command_queue.get_nowait()
            except queue.Empty:
                break

            try:
                result = dispatch_command(item.command, item.params)
                item.response = {"ok": True, "result": result}
            except Exception as exc:  # noqa: BLE001
                item.response = {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
            finally:
                item.done_event.set()

        return TIMER_INTERVAL_SECONDS


_SERVER_INSTANCE: BlenderMCPServer | None = None


def get_server() -> BlenderMCPServer | None:
    return _SERVER_INSTANCE


def start_server(host: str = "127.0.0.1", port: int = 9876) -> BlenderMCPServer:
    global _SERVER_INSTANCE
    if _SERVER_INSTANCE is not None:
        _SERVER_INSTANCE.stop()
    server = BlenderMCPServer(host=host, port=port)
    server.start()
    _SERVER_INSTANCE = server
    return server


def stop_server() -> None:
    global _SERVER_INSTANCE
    if _SERVER_INSTANCE is not None:
        _SERVER_INSTANCE.stop()
        _SERVER_INSTANCE = None


atexit.register(stop_server)
