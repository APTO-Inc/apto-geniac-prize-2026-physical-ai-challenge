"""Running a policy in its own process, as the official evaluation does.

The evaluator and the policy are two processes. They share one directory with two files:

- ``obs.bin``: the observation of the current step (state, images, depth), written by the evaluator and mapped
  read-only by the policy process;
- ``policy.sock``: a Unix socket for the calls.

The policy process gets the observation and nothing else: it has no handle on the environment, so object poses,
the layout and the seed are out of its reach. In the official evaluation the policy process also runs in a
container without network access.

Calls (evaluator to policy, one byte): ``R`` reset, ``A`` act on the observation now in ``obs.bin``, ``Q`` quit.
Replies (policy to evaluator): one status byte, and after ``A`` the action as 16 little-endian float32 (64 bytes).
The evaluator reads fixed-size replies only and never decodes anything else that comes from the policy process.
A policy's exception text goes to the policy process's standard error.

The inference clock is the evaluator's: from sending a call to receiving the complete reply. It includes the
policy process's copy of the observation out of ``obs.bin`` (a few milliseconds per step).

    geniac-eval --policy examples/03_my_policy.py:MyPolicy --isolated        # the same path, on your machine
    python -m geniac_sim.isolated serve --dir <shared dir> --policy <spec>   # the policy process by hand
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

PROTOCOL = 1
N_ACTION = 16
OBS_FILE = "obs.bin"
SOCK_FILE = "policy.sock"

OK, RAISED, BAD_SHAPE = 0, 1, 2
_REPLY_ACT = 1 + 4 * N_ACTION

# Limits on one call, in seconds. The limit on the total per episode is separate (rollout.POLICY_TIME_LIMIT_S).
START_LIMIT_S = 900.0  # building the policy object (loading the model)
CALL_LIMIT_S = 120.0  # one reset() or act(); a call that takes longer ends the evaluation of the policy


class PolicyFailure(Exception):
    """A call to the policy process failed. ``code`` is one of ``raised``, ``bad_shape``, ``dead``."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


# ---------------------------------------------------------------------------------------------------- layout
def layout_of(observation_space) -> dict:
    """Where every array of an observation sits in ``obs.bin``."""
    entries, offset = [], 0

    def add(key: str, space) -> None:
        nonlocal offset
        size = int(np.prod(space.shape)) * np.dtype(space.dtype).itemsize
        entries.append({"key": key, "dtype": np.dtype(space.dtype).str, "shape": list(space.shape),
                        "offset": offset})
        offset += size

    add("state", observation_space["state"])
    for group in ("images", "depth"):
        if group in observation_space.spaces:
            for name, space in observation_space[group].spaces.items():
                add(f"{group}/{name}", space)
    return {"protocol": PROTOCOL, "size": offset, "entries": entries}


def _views(buf, layout: dict) -> dict:
    return {e["key"]: np.frombuffer(buf, dtype=np.dtype(e["dtype"]), count=int(np.prod(e["shape"])),
                                    offset=e["offset"]).reshape(e["shape"]) for e in layout["entries"]}


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    chunks = []
    while n:
        b = conn.recv(n)
        if not b:
            raise ConnectionError("the other side closed the connection")
        chunks.append(b)
        n -= len(b)
    return b"".join(chunks)


# ------------------------------------------------------------------------------------------- evaluator side
class RemotePolicy:
    """The evaluator's handle on a policy that runs in another process. Same interface as a policy object.

    ``reset`` and ``act`` raise :class:`PolicyFailure`; the text of the policy's own exception stays in the policy
    process. After a call that does not return within ``call_limit_s`` or a lost connection the policy counts as
    dead and every later call fails at once.
    """

    def __init__(self, env, directory: str | os.PathLike, start_limit_s: float = START_LIMIT_S,
                 call_limit_s: float = CALL_LIMIT_S):
        self.dir = Path(directory)
        self.layout = layout_of(env.observation_space)
        self.call_limit_s = call_limit_s
        self.start_limit_s = start_limit_s
        self.dead = False
        self._conn: socket.socket | None = None
        path = self.dir / OBS_FILE
        with open(path, "wb") as f:
            f.truncate(self.layout["size"])
        os.chmod(path, 0o644)
        self._file = open(path, "r+b")
        self._map = mmap.mmap(self._file.fileno(), self.layout["size"])
        self._out = _views(self._map, self.layout)
        sock_path = self.dir / SOCK_FILE
        sock_path.unlink(missing_ok=True)
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server.bind(str(sock_path))
        os.chmod(sock_path, 0o666)
        self._server.listen(1)

    def wait_ready(self, alive=None) -> None:
        """Wait for the policy process to connect and to finish building the policy object.

        ``alive()`` (optional) returns False when the policy process has exited, so a crash at start is not waited
        out."""
        t_end = time.monotonic() + self.start_limit_s
        self._server.settimeout(1.0)
        while self._conn is None:
            if time.monotonic() > t_end or (alive is not None and not alive()):
                self.dead = True
                raise PolicyFailure("dead")
            try:
                self._conn, _ = self._server.accept()
            except TimeoutError:
                continue
        header = json.dumps(self.layout).encode()
        try:
            self._conn.settimeout(max(1.0, t_end - time.monotonic()))
            self._conn.sendall(struct.pack("<I", len(header)) + header)
            status = _recv_exact(self._conn, 1)[0]
        except (OSError, ConnectionError):
            self.dead = True
            raise PolicyFailure("dead") from None
        if status != OK:
            self.dead = True
            raise PolicyFailure("raised")
        self._conn.settimeout(self.call_limit_s)

    def _call(self, op: bytes, n_reply: int) -> bytes:
        if self.dead or self._conn is None:
            raise PolicyFailure("dead")
        try:
            self._conn.sendall(op)
            return _recv_exact(self._conn, n_reply)
        except (OSError, ConnectionError):  # includes the timeout of a call that hangs
            self.dead = True
            raise PolicyFailure("dead") from None

    def write_observation(self, observation: dict) -> None:
        """Copy an observation into ``obs.bin``. Not part of the inference time."""
        self._out["state"][...] = observation["state"]
        for group in ("images", "depth"):
            for name, a in observation.get(group, {}).items():
                self._out[f"{group}/{name}"][...] = a

    def reset(self) -> None:
        if self._call(b"R", 1)[0] != OK:
            raise PolicyFailure("raised")

    def act(self, observation: dict | None = None) -> np.ndarray:
        """The action for the observation last given to :meth:`write_observation`. An ``observation`` passed here
        is written first (then the copy counts as inference time)."""
        if observation is not None:
            self.write_observation(observation)
        reply = self._call(b"A", _REPLY_ACT)
        if reply[0] == BAD_SHAPE:
            raise PolicyFailure("bad_shape")
        if reply[0] != OK:
            raise PolicyFailure("raised")
        return np.frombuffer(reply, dtype="<f4", count=N_ACTION, offset=1).copy()

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.settimeout(1.0)
                self._conn.sendall(b"Q")
            except OSError:
                pass
            self._conn.close()
            self._conn = None
        self._server.close()
        self._out = {}
        try:
            self._map.close()
        except BufferError:
            pass
        self._file.close()


class LocalIsolatedPolicy(RemotePolicy):
    """A :class:`RemotePolicy` whose policy process is started here (``geniac-eval --isolated``)."""

    def __init__(self, env, spec: str, **limits):
        self._tmp = tempfile.TemporaryDirectory(prefix="geniac-policy-")
        super().__init__(env, self._tmp.name, **limits)
        self._proc = subprocess.Popen([sys.executable, "-m", "geniac_sim.isolated", "serve", "--dir", self._tmp.name,
                                       "--policy", spec])
        try:
            self.wait_ready(alive=lambda: self._proc.poll() is None)
        except PolicyFailure:
            self.close()
            raise RuntimeError(f"the policy process for {spec!r} did not start; its error is printed above") from None
        # Both processes now hold what they need (the connected socket and their mapping of obs.bin), so the directory
        # can go. Removed here, it does not outlive an evaluation worker that is terminated without running close().
        self._tmp.cleanup()

    def close(self) -> None:
        super().close()
        if self._proc.poll() is None:
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        self._tmp.cleanup()


# ---------------------------------------------------------------------------------------------- policy side
def serve(directory: str | os.PathLike, spec: str) -> int:
    """The policy process: build the policy object, then answer calls until the evaluator quits."""
    directory = Path(directory)
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    t_end = time.monotonic() + 600.0
    while True:  # the evaluator creates the socket; wait for it
        try:
            conn.connect(str(directory / SOCK_FILE))
            break
        except (FileNotFoundError, ConnectionRefusedError):
            if time.monotonic() > t_end:
                print("geniac policy process: no evaluator socket in the shared directory", file=sys.stderr)
                return 2
            time.sleep(0.2)
    (n,) = struct.unpack("<I", _recv_exact(conn, 4))
    layout = json.loads(_recv_exact(conn, n))
    if layout.get("protocol") != PROTOCOL:
        print(f"geniac policy process: protocol {layout.get('protocol')} from the evaluator, this kit speaks "
              f"{PROTOCOL}; install the kit version of the evaluation", file=sys.stderr)
        conn.sendall(bytes([RAISED]))
        return 2
    with open(directory / OBS_FILE, "rb") as f:
        shared = mmap.mmap(f.fileno(), layout["size"], access=mmap.ACCESS_READ)
    views = _views(shared, layout)

    def observation() -> dict:
        obs: dict = {}
        for key, view in views.items():
            group, _, name = key.partition("/")
            if name:
                obs.setdefault(group, {})[name] = view.copy()
            else:
                obs[group] = view.copy()
        return obs

    try:
        policy = _build(spec)
    except BaseException:  # noqa: BLE001 - reported to the evaluator as a failed start
        traceback.print_exc()
        conn.sendall(bytes([RAISED]))
        return 1
    conn.sendall(bytes([OK]))
    zeros = bytes(4 * N_ACTION)
    while True:
        try:
            op = _recv_exact(conn, 1)
        except ConnectionError:
            return 0
        if op == b"Q":
            return 0
        if op == b"R":
            try:
                policy.reset()
                conn.sendall(bytes([OK]))
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                conn.sendall(bytes([RAISED]))
        elif op == b"A":
            try:
                action = np.asarray(policy.act(observation()), dtype="<f4")
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                conn.sendall(bytes([RAISED]) + zeros)
                continue
            if action.shape != (N_ACTION,):
                print(f"act returned shape {action.shape}, expected ({N_ACTION},)", file=sys.stderr, flush=True)
                conn.sendall(bytes([BAD_SHAPE]) + zeros)
            else:
                conn.sendall(bytes([OK]) + action.tobytes())
        else:
            return 2


def _build(spec: str):
    """The policy object for ``<file.py>:<Class>`` or ``<module>:<Class>``, built without arguments. This file has
    no import from the rest of the kit, so the policy process needs only NumPy and the policy's own packages."""
    import importlib
    import importlib.util

    where, _, name = spec.rpartition(":")
    if not where:
        raise ValueError(f"cannot load policy {spec!r}: use <file.py>:<Class> or <module>:<Class>")
    if where.endswith(".py"):
        mod_spec = importlib.util.spec_from_file_location(Path(where).stem, where)
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(where)
    return getattr(module, name)()


def main() -> None:
    ap = argparse.ArgumentParser(description="The policy process of an isolated evaluation.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--dir", required=True, help="the directory shared with the evaluator")
    s.add_argument("--policy", required=True, help="<file.py>:<Class> or <module>:<Class>")
    a = ap.parse_args()
    sys.exit(serve(a.dir, a.policy))


if __name__ == "__main__":
    main()
