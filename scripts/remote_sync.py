#!/usr/bin/env python3
"""Local <-> remote SSH bridge for c600-inference-anatomy (SSH/SFTP, synchronous).

No host, user, password or image is stored in this repository. Configure by env vars:
  REMOTE_HOST      remote host/IP (required unless --host)
  REMOTE_USER      ssh user (required unless --user)
  REMOTE_PORT      ssh port (default: 22)
  REMOTE_PASSWORD  password auth (optional; if unset, key auth is tried)
  REMOTE_KEY       private key path (default: ~/.ssh/id_ed25519)

Examples:
  python scripts/remote_sync.py check
  python scripts/remote_sync.py install-key
  python scripts/remote_sync.py push-repo --remote <workspace>/c600-inference-anatomy
  python scripts/remote_sync.py exec --cmd "hostname; docker ps"
  python scripts/remote_sync.py pull-dir --remote <workspace>/c600-inference-anatomy/docs/env --local docs/env
"""
from __future__ import annotations

import argparse
import fnmatch
import io
import os
import posixpath
import shlex
import sys
import tarfile
import tempfile
import time
from pathlib import Path

try:
    import paramiko
except ImportError as e:  # pragma: no cover
    raise SystemExit("paramiko is required: python -m pip install paramiko") from e

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_USER = os.environ.get("REMOTE_USER")
DEFAULT_PORT = int(os.environ.get("REMOTE_PORT", "22"))
DEFAULT_KEY = os.environ.get("REMOTE_KEY", os.path.expanduser("~/.ssh/id_ed25519"))

# directories/files never uploaded by push-repo (relative posix paths)
PUSH_EXCLUDES = [
    ".venv/*", "venv/*", "*/__pycache__/*", "__pycache__/*", ".pytest_cache/*",
    "results/raw/*", "traces/*", "profiles/*", "*.pt.trace.json.gz",
    "*.zip", "*.tar.gz", "*.log", ".env", ".env.*", "private/*",
    ".git/index.lock",
]


def eprint(*a: object) -> None:
    print(*a, file=sys.stderr)


def _matches(rel: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(rel, p) or fnmatch.fnmatch(rel, p.lstrip("./")) for p in patterns)


def _decode(b: bytes) -> str:
    return b.decode("utf-8", "replace")


def connect(args: argparse.Namespace) -> paramiko.SSHClient:
    host = args.host or os.environ.get("REMOTE_HOST")
    if not host:
        raise SystemExit("missing host: pass --host or set REMOTE_HOST")
    user = args.user or DEFAULT_USER
    if not user:
        raise SystemExit("missing user: pass --user or set REMOTE_USER")
    port = args.port or DEFAULT_PORT
    password = os.environ.get("REMOTE_PASSWORD")
    key = os.path.expanduser(args.key or DEFAULT_KEY)
    order = ["key", "password"] if args.auth == "auto" else [args.auth]
    last_err: Exception | None = None
    for mode in order:
        if mode == "key" and not os.path.exists(key):
            continue
        if mode == "password" and not password:
            continue
        c = paramiko.SSHClient()
        c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            if mode == "key":
                c.connect(hostname=host, port=port, username=user, key_filename=key,
                          look_for_keys=False, allow_agent=False, timeout=args.connect_timeout,
                          banner_timeout=args.connect_timeout, auth_timeout=args.connect_timeout)
            else:
                c.connect(hostname=host, port=port, username=user, password=password,
                          look_for_keys=False, allow_agent=False, timeout=args.connect_timeout,
                          banner_timeout=args.connect_timeout, auth_timeout=args.connect_timeout)
            eprint(f"[remote] connected {user}@{host}:{port} auth={mode}")
            return c
        except Exception as e:  # noqa: BLE001
            last_err = e
            c.close()
    raise SystemExit(f"SSH connection failed for {user}@{host}:{port}: {last_err}")


def run(conn: paramiko.SSHClient, cmd: str, timeout: float = 0, quiet: bool = False) -> int:
    """Run a remote command synchronously, stream output; returns remote exit code."""
    chan = conn.get_transport().open_session()  # type: ignore[union-attr]
    chan.settimeout(1.0)
    chan.exec_command(cmd)
    start = time.time()
    out = sys.stdout.buffer
    err = sys.stderr.buffer
    try:
        while True:
            got = False
            while chan.recv_ready():
                data = chan.recv(65536)
                if not quiet:
                    out.write(data); out.flush()
                got = True
            while chan.recv_stderr_ready():
                data = chan.recv_stderr(65536)
                if not quiet:
                    err.write(data); err.flush()
                got = True
            if chan.exit_status_ready() and not chan.recv_ready() and not chan.recv_stderr_ready():
                break
            if timeout and (time.time() - start) > timeout:
                chan.close()
                eprint(f"[remote] TIMEOUT after {timeout:.0f}s: {cmd[:160]}")
                return 124
            if not got:
                time.sleep(0.05)
        return chan.recv_exit_status()
    finally:
        chan.close()


def _run_bash(conn: paramiko.SSHClient, cmd: str, timeout: float = 0, quiet: bool = False) -> int:
    return run(conn, "bash -lc " + shlex.quote(cmd), timeout=timeout, quiet=quiet)


def _put(conn: paramiko.SSHClient, local: str, remote: str) -> None:
    sftp = conn.open_sftp()
    try:
        rd = posixpath.dirname(remote)
        if rd:
            _mkdirs(sftp, rd)
        sftp.put(local, remote)
    finally:
        sftp.close()


def _get(conn: paramiko.SSHClient, remote: str, local: str) -> None:
    sftp = conn.open_sftp()
    try:
        lp = Path(local)
        lp.parent.mkdir(parents=True, exist_ok=True)
        sftp.get(remote, str(lp))
    finally:
        sftp.close()


def _mkdirs(sftp: paramiko.SFTPClient, path: str) -> None:
    parts = []
    cur = path
    while cur and cur != "/":
        parts.append(cur)
        cur = posixpath.dirname(cur)
    for d in reversed(parts):
        try:
            sftp.stat(d)
        except OSError:
            sftp.mkdir(d)


def _make_repo_tar(dest: str) -> tuple[int, int]:
    """Create tar.gz of repository (incl. .git) so remote can record commit."""
    n = 0
    with tarfile.open(dest, "w:gz") as tf:
        for dp, dn, fn in os.walk(ROOT):
            rel_dir = os.path.relpath(dp, ROOT).replace(os.sep, "/")
            rel_dir = "" if rel_dir == "." else rel_dir
            # prune excluded directories
            dn[:] = [d for d in dn if not _matches((rel_dir + "/" if rel_dir else "") + d + "/", PUSH_EXCLUDES)
                     and not _matches((rel_dir + "/" if rel_dir else "") + d, ["__pycache__", ".venv", "venv", "results/raw", "traces", "profiles"])]
            for d in dn:
                full = os.path.join(dp, d)
                arc = ((rel_dir + "/") if rel_dir else "") + d + "/"
                if arc.endswith(".git/objects/pack/") or True:
                    try:
                        tf.add(full, arcname=arc, recursive=False)
                    except Exception:
                        pass
            for f in fn:
                rel = ((rel_dir + "/") if rel_dir else "") + f
                if _matches(rel, PUSH_EXCLUDES):
                    continue
                full = os.path.join(dp, f)
                if not os.path.isfile(full):
                    continue
                ti = tf.gettarinfo(full, arcname=rel)
                ti.uid = ti.gid = 0
                ti.uname = ti.gname = ""
                with open(full, "rb") as fh:
                    tf.addfile(ti, fh)
                n += 1
    return n, os.path.getsize(dest)


def _pull_remote_dir(conn: paramiko.SSHClient, remote: str, local: str,
                     excludes: list[str], timeout: float = 600) -> int:
    remote_cmd = f"tar -czf - -C {shlex.quote(remote)} ."
    chan = conn.get_transport().open_session()  # type: ignore[union-attr]
    chan.settimeout(1.0)
    chan.exec_command(remote_cmd)
    buf = io.BytesIO()
    errbuf = io.BytesIO()
    start = time.time()
    while True:
        while chan.recv_ready():
            buf.write(chan.recv(65536))
        while chan.recv_stderr_ready():
            errbuf.write(chan.recv_stderr(65536))
        if chan.exit_status_ready() and not chan.recv_ready() and not chan.recv_stderr_ready():
            break
        if timeout and time.time() - start > timeout:
            chan.close()
            raise SystemExit(f"pull-dir timeout after {timeout:.0f}s")
        time.sleep(0.02)
    rc = chan.recv_exit_status()
    if rc != 0:
        raise SystemExit(f"remote tar failed rc={rc}: {_decode(errbuf.getvalue())[-500:]}")
    buf.seek(0)
    target = Path(local).resolve()
    target.mkdir(parents=True, exist_ok=True)
    count = 0
    with tarfile.open(fileobj=buf, mode="r:gz") as tf:
        for m in tf.getmembers():
            name = m.name.lstrip("./")
            if not name or name in (".",):
                continue
            if m.isdir() or _matches(name, excludes):
                continue
            dest = (target / name).resolve()
            if target not in dest.parents and dest != target:
                eprint(f"[remote] skip unsafe path: {m.name}")
                continue
            if m.issym() or m.islnk():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(m)
            if src is None:
                continue
            with open(dest, "wb") as out:
                out.write(src.read())
            count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Local<->remote SSH helper (no secrets stored)")
    ap.add_argument("--host", default=None)
    ap.add_argument("--user", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--key", default=DEFAULT_KEY)
    ap.add_argument("--auth", choices=["auto", "key", "password"], default="auto")
    ap.add_argument("--connect-timeout", type=float, default=10.0)
    sub = ap.add_subparsers(dest="action", required=True)

    p = sub.add_parser("check", help="connect and print basic remote info")
    p.add_argument("--timeout", type=float, default=60)

    p = sub.add_parser("wait", help="retry until reachable")
    p.add_argument("--seconds", type=float, default=300)
    p.add_argument("--interval", type=float, default=10)

    p = sub.add_parser("exec", help="run a remote command synchronously")
    p.add_argument("--cmd", required=True)
    p.add_argument("--timeout", type=float, default=0)

    p = sub.add_parser("put", help="upload one file")
    p.add_argument("--local", required=True)
    p.add_argument("--remote", required=True)

    p = sub.add_parser("get", help="download one file")
    p.add_argument("--remote", required=True)
    p.add_argument("--local", required=True)

    p = sub.add_parser("install-key", help="append local public key to remote authorized_keys")
    p.add_argument("--pub", default=DEFAULT_KEY + ".pub")

    p = sub.add_parser("push-repo", help="tar current repo (incl .git) and extract remotely")
    p.add_argument("--remote", required=True)

    p = sub.add_parser("pull-dir", help="tar a remote dir down to local")
    p.add_argument("--remote", required=True)
    p.add_argument("--local", required=True)
    p.add_argument("--exclude", action="append", default=[])

    args = ap.parse_args(argv)

    if args.action == "wait":
        deadline = time.time() + args.seconds
        last = None
        while time.time() < deadline:
            try:
                c = connect(args)
                return run(c, "hostname; date -Is", timeout=30)
            except SystemExit as e:
                last = e
                time.sleep(args.interval)
        raise SystemExit(f"wait failed: {last}")
    if args.action == "pull-dir":
        conn = connect(args)
        try:
            n = _pull_remote_dir(conn, args.remote, args.local, args.exclude)
            print(f"[remote] pulled {n} files -> {args.local}")
            return 0
        finally:
            conn.close()

    conn = connect(args)
    try:
        if args.action == "check":
            rc = _run_bash(conn, "hostname; id; uname -a; date -Is; command -v docker && docker --version; command -v mx-smi && mx-smi 2>&1 | head -30", timeout=args.timeout)
            return rc
        if args.action == "exec":
            return _run_bash(conn, args.cmd, timeout=args.timeout)
        if args.action == "put":
            _put(conn, args.local, args.remote)
            print(f"[remote] put {args.local} -> {args.remote}")
            return 0
        if args.action == "get":
            _get(conn, args.remote, args.local)
            print(f"[remote] get {args.remote} -> {args.local}")
            return 0
        if args.action == "install-key":
            pub = Path(os.path.expanduser(args.pub)).read_text(encoding="utf-8").strip()
            if not pub:
                raise SystemExit(f"empty pubkey: {args.pub}")
            cmd = (
                'mkdir -p "$HOME/.ssh" && touch "$HOME/.ssh/authorized_keys" && '
                'chmod 700 "$HOME/.ssh" && chmod 600 "$HOME/.ssh/authorized_keys" && '
                f'(grep -qxF {shlex.quote(pub)} "$HOME/.ssh/authorized_keys" && echo KEY_ALREADY_INSTALLED || '
                f'(printf "%s\\n" {shlex.quote(pub)} >> "$HOME/.ssh/authorized_keys" && echo KEY_INSTALLED))'
            )
            return _run_bash(conn, cmd, timeout=60)
        if args.action == "push-repo":
            fd, tmp = tempfile.mkstemp(prefix="c600_repo_", suffix=".tar.gz")
            os.close(fd)
            try:
                n, size = _make_repo_tar(tmp)
                remote_tmp = "/tmp/c600_repo_sync.tar.gz"
                _put(conn, tmp, remote_tmp)
                remote = args.remote
                cmd = (
                    f"mkdir -p {shlex.quote(remote)} && "
                    f"tar -xzf {shlex.quote(remote_tmp)} -C {shlex.quote(remote)} && "
                    f"cd {shlex.quote(remote)} && "
                    "echo '[remote] HEAD:' $(git rev-parse --short HEAD 2>&1 || true) && "
                    "git status --porcelain 2>/dev/null | head -20; "
                    f"rm -f {shlex.quote(remote_tmp)}"
                )
                rc = _run_bash(conn, cmd, timeout=300)
                print(f"[remote] pushed {n} files ({size} bytes gz) -> {remote} rc={rc}")
                return rc
            finally:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        raise SystemExit(f"unknown action {args.action}")
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
