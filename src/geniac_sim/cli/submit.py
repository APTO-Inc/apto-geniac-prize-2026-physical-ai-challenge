"""Pack a submission directory and upload it to the evaluation dashboard.

    geniac-submit ./my_submission --label "act, 40k steps"
    geniac-submit ./my_submission --check          # validate and pack only, upload nothing

The directory holds everything the policy needs at evaluation time:

    submission.toml    policy = "package.module:ClassName"   (built without arguments)
    pyproject.toml     the dependencies
    uv.lock            their exact versions (`uv lock`); installed with `uv sync --frozen`, Python 3.12
    ...                your code and your weights

The evaluation has no network access after the dependencies are installed: put every weight file (including
pretrained ones) in the directory and load it from a path relative to your code.

The upload token comes from the dashboard's submission page: pass --token or set GENIAC_TOKEN. The upload resumes
when the command is run again on the same directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tarfile
import tempfile
import threading
import time
import tomllib
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT_API = os.environ.get("GENIAC_API", "")
SKIP_DIRS = {".venv", "__pycache__", ".git", ".mypy_cache", ".pytest_cache", ".ruff_cache", "wandb",
             ".ipynb_checkpoints"}
MAX_BYTES = 20 * 1024**3
STATE_FILE = ".geniac-submit.json"  # upload progress, for resuming
SPEC = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$")


def fail(msg: str) -> None:
    raise SystemExit(f"geniac-submit: {msg}")


def validate(d: Path) -> str:
    if not d.is_dir():
        fail(f"{d} is not a directory")
    for name in ("submission.toml", "pyproject.toml", "uv.lock"):
        if not (d / name).is_file():
            hint = " (run `uv lock` in the directory)" if name == "uv.lock" else ""
            fail(f"{name} is missing in {d}{hint}")
    try:
        spec = tomllib.loads((d / "submission.toml").read_text()).get("policy")
    except tomllib.TOMLDecodeError as e:
        fail(f"submission.toml is not valid TOML: {e}")
    if not isinstance(spec, str) or not SPEC.match(spec):
        fail('submission.toml needs a line like: policy = "my_package.policy:MyPolicy"')
    module = spec.split(":")[0].split(".")
    here = d.joinpath(*module)
    src = d.joinpath("src", *module)
    if not any(p.with_suffix(".py").is_file() or (p / "__init__.py").is_file() for p in (here, src)):
        print(f"note: {'.'.join(module)} is not a file in the directory or its src/; it must be importable after "
              f"`uv sync --frozen`", file=sys.stderr)
    requires = tomllib.loads((d / "pyproject.toml").read_text()).get("project", {}).get("requires-python", "")
    if requires and "3.12" not in requires and not re.search(r">=\s*3\.(\d|1[0-2])\b", requires):
        print(f"note: requires-python is {requires!r}; the evaluation uses Python 3.12", file=sys.stderr)
    return spec


def members(d: Path) -> list[Path]:
    out = []
    for root, dirs, files in os.walk(d, followlinks=False):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
        for f in sorted(files):
            if f == STATE_FILE:
                continue
            p = Path(root) / f
            if p.is_symlink():
                fail(f"{p.relative_to(d)} is a symbolic link; copy the file into the directory")
            out.append(p)
    return out


def pack(d: Path, dst: Path) -> tuple[int, str]:
    """Write an uncompressed tar with plain files only and return its size and SHA-256."""
    files = members(d)
    total = sum(p.stat().st_size for p in files)
    if total > MAX_BYTES:
        fail(f"the directory is {total / 1e9:.1f} GB; the limit is {MAX_BYTES / 1024**3:.0f} GB")
    print(f"packing {len(files)} files, {total / 1e9:.2f} GB", flush=True)
    with tarfile.open(dst, "w", format=tarfile.PAX_FORMAT) as t:
        for p in files:
            info = tarfile.TarInfo(p.relative_to(d).as_posix())
            st = p.stat()
            info.size, info.mode, info.mtime = st.st_size, 0o755 if st.st_mode & 0o100 else 0o644, int(st.st_mtime)
            with open(p, "rb") as f:
                t.addfile(info, f)
    h = hashlib.sha256()
    with open(dst, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return dst.stat().st_size, h.hexdigest()


class Api:
    def __init__(self, base: str, token: str):
        self.base, self.token = base.rstrip("/"), token

    def call(self, method: str, path: str, body: dict | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={"Authorization": f"Bearer {self.token}",
                                              "Content-Type": "application/json"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    return json.loads(r.read() or b"{}")
            except urllib.error.HTTPError as e:
                try:
                    err = json.loads(e.read())["error"]
                    message = f"{err['message']} ({err['code']})"
                except Exception:  # noqa: BLE001
                    message = f"HTTP {e.code}"
                if e.code < 500 and e.code != 429 or attempt == 4:
                    fail(message)
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                if attempt == 4:
                    fail(f"cannot reach {self.base}: {e}")
            time.sleep(2 ** attempt)
        return {}


def put_part(url: str, path: Path, offset: int, size: int) -> str:
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read(size)
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, data=data, method="PUT")
            with urllib.request.urlopen(req, timeout=600) as r:
                return r.headers["ETag"]
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def upload(api: Api, tar: Path, size: int, digest: str, label: str, state_path: Path) -> str:
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    if state.get("sha256") != digest or state.get("api") != api.base:
        state = {}
    if state:
        try:
            done = {p["part_number"]: p for p in api.call("GET", f"/submissions/{state['id']}/parts")["uploaded"]}
            print(f"resuming upload {state['id']} ({len(done)} of {state['part_count']} parts are there)")
        except SystemExit:
            state = {}
    if not state:
        r = api.call("POST", "/submissions", {"label": label, "size_bytes": size, "sha256": digest,
                                              "filename": tar.name})
        state = {"id": r["id"], "part_size": r["part_size"], "part_count": r["part_count"], "sha256": digest,
                 "api": api.base}
        state_path.write_text(json.dumps(state))
        done = {}
    part_size, count = state["part_size"], state["part_count"]
    todo = [n for n in range(1, count + 1)
            if n not in done or done[n]["size"] != min(part_size, size - (n - 1) * part_size)]
    sent = sum(p["size"] for n, p in done.items() if n not in todo)
    lock, t0 = threading.Lock(), time.monotonic()

    def one(n: int) -> None:
        nonlocal sent
        url = api.call("POST", f"/submissions/{state['id']}/parts", {"part_numbers": [n]})["urls"][str(n)]
        length = min(part_size, size - (n - 1) * part_size)
        put_part(url, tar, (n - 1) * part_size, length)
        with lock:
            sent += length
            rate = sent / max(1e-6, time.monotonic() - t0)
            print(f"\r  {100 * sent / size:5.1f}%  {sent / 1e9:.2f} / {size / 1e9:.2f} GB  {rate / 1e6:.0f} MB/s ",
                  end="", flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, todo))
    print()
    api.call("POST", f"/submissions/{state['id']}/complete", {"parts": []})
    state_path.unlink(missing_ok=True)
    return state["id"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directory")
    ap.add_argument("--label", default="", help="a note for your team's submission list (80 characters)")
    ap.add_argument("--token", default=os.environ.get("GENIAC_TOKEN", ""), help="upload token (or GENIAC_TOKEN)")
    ap.add_argument("--api", default=DEFAULT_API, help="dashboard API address (or GENIAC_API)")
    ap.add_argument("--check", action="store_true", help="validate and pack only")
    ap.add_argument("--keep", metavar="FILE", help="also keep the packed archive at FILE")
    a = ap.parse_args()

    d = Path(a.directory).resolve()
    spec = validate(d)
    print(f"policy: {spec}")
    if not a.check and (not a.token or not a.api):
        fail("an upload token and the API address are needed: --token / GENIAC_TOKEN and --api / GENIAC_API "
             "(both are shown on the dashboard's submission page)")
    with tempfile.TemporaryDirectory(prefix="geniac-submit-") as tmp:
        tar = Path(a.keep) if a.keep else Path(tmp) / "submission.tar"
        size, digest = pack(d, tar)
        print(f"archive: {size / 1e9:.2f} GB, sha256 {digest[:16]}...")
        if a.check:
            print("check passed: nothing was uploaded")
            return
        sub_id = upload(Api(a.api, a.token), tar, size, digest, a.label, d / STATE_FILE)
    print(f"submitted: {sub_id}\nIt is now in the queue. Follow it on the dashboard's submission page.")


if __name__ == "__main__":
    main()
