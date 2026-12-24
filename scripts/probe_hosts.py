#!/usr/bin/env python3
"""Try SSH connectivity to a list of hosts (candidate machines) in order.

Hosts file: one host/IP per line, '#' comments allowed; or pass --hosts a,b,c.
Uses paramiko key auth (or REMOTE_PASSWORD env fallback). Prints the first
reachable host and a short machine summary; exit 0 if found else 1.

Example (hosts are private, not stored in the repo):
  python scripts/probe_hosts.py --hosts-file private/nodes.private.txt --user <user>
"""
from __future__ import annotations

import argparse
import os
import sys
import time

try:
    import paramiko
except ImportError as e:
    raise SystemExit("paramiko is required: python -m pip install paramiko") from e


def load_hosts(args) -> list[str]:
    hosts = []
    if args.hosts:
        hosts += [h.strip() for h in args.hosts.split(",") if h.strip()]
    if args.hosts_file:
        with open(args.hosts_file, encoding="utf-8") as f:
            for line in f:
                line = line.split("#", 1)[0].strip()
                if line:
                    hosts.append(line)
    seen = set()
    return [h for h in hosts if not (h in seen or seen.add(h))]


def try_host(host, user, key, password, port, timeout) -> tuple[bool, str]:
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        if key and os.path.exists(os.path.expanduser(key)):
            c.connect(hostname=host, port=port, username=user,
                      key_filename=os.path.expanduser(key), look_for_keys=False,
                      allow_agent=False, timeout=timeout, banner_timeout=timeout, auth_timeout=timeout)
        elif password:
            c.connect(hostname=host, port=port, username=user, password=password,
                      look_for_keys=False, allow_agent=False, timeout=timeout,
                      banner_timeout=timeout, auth_timeout=timeout)
        else:
            return False, "no usable key/password"
        cmd = "hostname; date -Is; command -v docker >/dev/null && docker --version; mx-smi -L 2>&1 | head -4"
        _, stdout, stderr = c.exec_command("bash -lc " + __import__("shlex").quote(cmd), timeout=timeout)
        out = stdout.read().decode("utf-8", "replace")
        err = stderr.read().decode("utf-8", "replace")
        return True, out + (("\nSTDERR: " + err) if err.strip() else "")
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"
    finally:
        try:
            c.close()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hosts", default=os.environ.get("REMOTE_HOSTS"))
    ap.add_argument("--hosts-file", default=None)
    ap.add_argument("--user", default=os.environ.get("REMOTE_USER"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("REMOTE_PORT", "22")))
    ap.add_argument("--key", default=os.environ.get("REMOTE_KEY", os.path.expanduser("~/.ssh/id_ed25519")))
    ap.add_argument("--timeout", type=float, default=8.0)
    ap.add_argument("--wait", type=float, default=0.0, help="seconds to keep retrying all hosts")
    args = ap.parse_args()
    hosts = load_hosts(args)
    if not args.user:
        raise SystemExit("missing user: pass --user or set REMOTE_USER")
    if not hosts:
        raise SystemExit("no hosts: use --hosts or --hosts-file")
    password = os.environ.get("REMOTE_PASSWORD")
    deadline = time.time() + args.wait
    while True:
        for h in hosts:
            ok, info = try_host(h, args.user, args.key, password, args.port, args.timeout)
            print(f"[{time.strftime('%H:%M:%S')}] {'OK' if ok else 'FAIL'} {h}: {info.splitlines()[0] if info else ''}", flush=True)
            if ok:
                print("REACHABLE_HOST=" + h)
                print(info)
                return 0
        if time.time() >= deadline:
            return 1
        time.sleep(min(10, max(1, deadline - time.time())))


if __name__ == "__main__":
    sys.exit(main())
