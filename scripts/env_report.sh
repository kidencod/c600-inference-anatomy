#!/usr/bin/env bash
# C600 上机环境采集脚本（只读，不做任何修改/清理）
# 用法： bash scripts/env_report.sh | tee docs/env/$(date +%Y%m%d)_env.txt
set -uo pipefail

section() { printf '\n========== %s ==========\n' "$1"; }
run() {
  local label="$1"; shift
  printf '\n--- %s ---\n' "$label"
  if command -v "$1" >/dev/null 2>&1; then
    "$@" 2>&1 | head -n 120
  else
    echo "[not found] $1"
  fi
}

section "basic"
date -Is 2>/dev/null || date
echo "hostname: $(hostname 2>/dev/null)"
echo "whoami: $(id 2>/dev/null)"
echo "pwd: $(pwd)"
uname -a 2>/dev/null || true

section "workdir & disk"
echo "target dirs:"
for d in "$HOME" "$PWD" /models /model /weights; do
  if [ -e "$d" ]; then
    ls -lad "$d" 2>&1 | head -n 5
  fi
done
echo "\ndf:"
df -h 2>/dev/null | head -n 40 || true
echo "\nmem / cpu:"
free -h 2>/dev/null || true
nproc 2>/dev/null || true

section "GPU (MetaX tools)"
if command -v mx-smi >/dev/null 2>&1; then
  echo "mx-smi path: $(command -v mx-smi)"
  mx-smi 2>&1 | head -n 100
  echo "\n--- mx-smi -L ---"
  mx-smi -L 2>&1 | head -n 40 || true
else
  echo "[not found] mx-smi"
  echo "candidate tools:"
  compgen -c 2>/dev/null | grep -iE '^(mx|mc)[-_]?(smi|ml|prof|tracer)' | sort -u | head -n 30 || true
fi
for t in mxsmi mx-smi; do command -v "$t" >/dev/null 2>&1 && echo "found: $t -> $(command -v $t)"; done

section "MACA / compiler / profilers"
echo "MACA_PATH=${MACA_PATH:-<unset>}"
env | grep -iE '^(MACA|MXC|MCCL|CUDA|HCCL|PATH|PYTHONPATH|LD_LIBRARY_PATH)=' | sort | head -n 60 || true
for t in mxcc mcprof mcprofiler mctracer mcoprof mcc gcc g++ cmake ninja; do
  if command -v "$t" >/dev/null 2>&1; then
    echo "\n--- $t ---"
    echo "path: $(command -v $t)"
    ("$t" --version 2>&1 || true) | head -n 6
  fi
done
if [ -d /opt/maca ]; then
  echo "\n--- /opt/maca ---"
  ls -la /opt/maca 2>&1 | head -n 30
fi

section "python / packages"
PY="$(command -v python3 || command -v python || true)"
echo "python: ${PY:-<not found>}"
if [ -n "$PY" ]; then
  "$PY" - <<'PY' 2>&1 | head -n 120
import sys, importlib, platform
print("python:", sys.version.replace("\n", " "))
print("executable:", sys.executable)
print("platform:", platform.platform())
mods = ["torch", "torch_maca", "vllm", "vllm_metax", "triton", "tilelang", "metax", "mcoplib"]
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"{m}: {getattr(mod, '__version__', 'n/a')} | {getattr(mod, '__file__', 'n/a')}")
    except Exception as e:
        print(f"{m}: [NOT IMPORTABLE] {type(e).__name__}: {str(e)[:160]}")
try:
    import torch
    print("torch.version:", getattr(torch.version, "__dict__", {}) and {k: getattr(torch.version, k) for k in dir(torch.version) if not k.startswith("_") and isinstance(getattr(torch.version, k), (str, type(None))) })
    print("torch.cuda.is_available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device_count:", torch.cuda.device_count())
        try:
            print("device_name[0]:", torch.cuda.get_device_name(0))
        except Exception as e:
            print("device_name err:", e)
except Exception as e:
    print("torch check err:", type(e).__name__, e)
PY
  echo "\n--- pip packages (filtered) ---"
  ("$PY" -m pip list 2>/dev/null || true) | grep -iE '^(torch|vllm|triton|tilelang|metax|maca|mcop|numpy|transformers|flash)' | head -n 60 || true
fi

section "repo / git"
if [ -d .git ]; then
  echo "commit: $(git rev-parse HEAD 2>&1)"
  echo "branch: $(git rev-parse --abbrev-ref HEAD 2>&1)"
  echo "status:"
  git status --porcelain 2>&1 | head -n 30
else
  echo "not a git repo (pwd=$(pwd))"
fi

section "notes"
echo "Done. 原始输出只保留本地（docs/env 已 gitignored）；请把脱敏后的关键事实填进 docs/01_environment.md"
