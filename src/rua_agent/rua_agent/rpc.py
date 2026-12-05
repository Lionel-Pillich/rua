"""Local RPC between the agent's kernel and the harness server (multiprocessing.connection,
authenticated with a per-user key). Requests are (name, args, kwargs); replies are
(True, value) or (False, message). Only names in CALLS are served."""

import os
import secrets
import threading
import time
import traceback
from multiprocessing.connection import Client, Listener
from pathlib import Path

SERVER_ADDR = ("127.0.0.1", int(os.environ.get("RUA_SERVER_PORT", "6021")))  # RUA_PORT is the arm's serial port (pixi tasks)
KERNEL_ADDR = ("127.0.0.1", int(os.environ.get("RUA_KERNEL_PORT", "6022")))

# Every Harness method that crosses the wire, declared once: serve() answers these, the agent's
# client (sdk.py) offers the "agent" ones as ep.<name>, test_calls.py checks each is one method.
# "<who> <wait>": who is agent (ep.<name>) or server (the viewer only); wait is lock (waits for a
# running motion), free (never waits, so a motion can always be stopped) or idle (never waits, and
# its perceive=True holds only while nothing else runs).
CALLS = {
    "observe": "agent free", "objects": "agent free", "lidar": "agent free", "reperceive": "agent lock", "segment": "agent lock",
    "define_object": "agent lock", "forget_object": "agent lock", "grasps": "agent lock",
    "rgb": "agent lock", "depth": "agent lock", "height_map": "agent lock", "camera": "agent free",
    "view": "agent lock", "annotate": "agent free",
    "allow_touch": "agent lock", "allow_contact": "agent lock", "look_for": "agent lock", "attach": "agent lock", "detach": "agent lock", "ik": "agent lock",
    "plan_pose": "agent lock", "plan_joints": "agent lock", "plan_named": "agent lock", "plan_line": "agent lock",
    "plan_swivel": "agent lock", "preview": "agent free", "execute": "agent lock", "gripper": "agent lock", "stop": "agent free",
    "sim_setup": "agent lock", "sim_truth": "agent lock",
    "calibrate_scene": "agent lock", "calibrate_depth": "agent lock", "calibrate_wrist": "agent lock",
    "relocalize_camera": "agent lock", "check_calibration": "agent lock",
    "view_state": "server idle",
}


# What the cell itself answers (cell.py). In a cell an arm's call carries its arm: "orange.plan_pose" is CALLS["plan_pose"] on the orange.
CELL_CALLS = {"describe": "agent free", "objects": "agent free", "lidar": "agent free", "who_reaches": "agent lock", "handover": "agent lock", "reach_map": "agent lock", "stop": "agent free",
              "plan_together": "agent lock", "execute": "agent lock", "view_state": "server idle"}


class HarnessError(Exception):
    """A refusal the agent should react to: its message says what to fix."""


def authkey() -> bytes:
    """Random key in ~/.config/rua/authkey (mode 600). The sockets carry pickles, so a known key
    would let any local program drive the arm."""
    if os.environ.get("RUA_AUTHKEY"):
        return os.environ["RUA_AUTHKEY"].encode()
    f = Path.home() / ".config" / "rua" / "authkey"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as fh:
                fh.write(secrets.token_hex(16))
        except FileExistsError:
            time.sleep(0.2)
    return f.read_text().strip().encode()


def resolve(target, name):
    """(the bound method, how it waits) for a call's name. `target`: one arm's Harness, or a Cell with `.arms`."""
    arm, _, method = name.rpartition(".")
    arms = getattr(target, "arms", None)
    if arms is None:
        table, obj = CALLS, target
        if arm:
            raise HarnessError(f"'{name}': this server drives one arm; its calls carry no arm name")
    elif arm:
        table, obj = CALLS, arms.get(arm)
        if obj is None:
            raise HarnessError(f"'{name}': no arm '{arm}'. Arms: {sorted(arms)}")
    else:
        table, obj = CELL_CALLS, target
    if method not in table:
        hint = f" (an arm's call needs its arm: {sorted(arms)[0]}.{method})" if arms is not None and not arm and method in CALLS else ""
        raise HarnessError(f"'{name}' is not part of the API{hint}: {list(table)}")
    return getattr(obj, method), table[method].split()[1]


def serve(harness, address=SERVER_ADDR):
    """Serve the harness methods in CALLS. Motions are serialised by a lock; the "free" calls
    (`stop`, `observe`, ...) never wait for it, so the agent (or you) can always stop a running motion."""
    lock = threading.Lock()
    listener = Listener(address, authkey=authkey())

    def handle(conn):
        try:
            while True:
                try:
                    name, args, kwargs = conn.recv()
                except (EOFError, OSError):
                    return
                try:
                    call, wait = resolve(harness, name)
                except HarnessError as e:
                    conn.send((False, f"HarnessError: {e}"))
                    continue
                try:
                    if wait == "idle":  # the viewer's poll never waits for a motion, and looks again only while nothing else runs
                        idle = lock.acquire(blocking=False)
                        try:
                            val = call(*args, **{**kwargs, "perceive": bool(kwargs.get("perceive")) and idle})
                        finally:
                            if idle:
                                lock.release()
                    elif wait == "free":
                        val = call(*args, **kwargs)
                    else:
                        with lock:
                            val = call(*args, **kwargs)
                    conn.send((True, val))
                except HarnessError as e:
                    conn.send((False, f"HarnessError: {e}"))
                except TypeError as e:
                    conn.send((False, f"HarnessError: {name}: {e}"))
                except Exception as e:
                    conn.send((False, f"InternalError in {name}: {type(e).__name__}: {e}\n{traceback.format_exc(limit=4)}"))
        finally:
            conn.close()

    def loop():
        while True:
            try:
                c = listener.accept()
            except OSError:
                return
            except Exception:
                continue  # a client with the wrong key
            threading.Thread(target=handle, args=(c,), daemon=True).start()

    t = threading.Thread(target=loop, daemon=True)
    t.start()
    return listener, t


class Remote:
    """Client-side proxy: remote.plan_pose(...) calls Harness.plan_pose on the server."""

    def __init__(self, address=SERVER_ADDR, retries=1):
        last = None
        for _ in range(retries):
            try:
                self._c = Client(address, authkey=authkey())
                break
            except ConnectionRefusedError as e:
                last = e
                time.sleep(1)
        else:
            raise ConnectionRefusedError(f"no harness server on {address[0]}:{address[1]}. Start it with `rua serve`.") from last
        self._lock = threading.Lock()

    def call(self, name, *args, **kwargs):
        with self._lock:
            self._c.send((name, args, kwargs))
            ok, val = self._c.recv()
        if ok:
            return val
        raise HarnessError(val)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *a, **k: self.call(name, *a, **k)
