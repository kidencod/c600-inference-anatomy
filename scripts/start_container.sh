#!/usr/bin/env bash
# 在服务器宿主机上执行：启动本项目的 docker 容器（只启动自己的容器）。
# 用法： IMAGE=<your-vllm-metax-image> bash scripts/start_container.sh
# 所有本地/私有路径通过环境变量覆盖，不写进仓库。
set -euo pipefail

IMAGE="${IMAGE:-vllm-metax:0.27.0}"
NAME="${CONTAINER_NAME:-c600-anatomy}"
WORK_ROOT="${WORK_ROOT:-$HOME}"
REPO_DIR="${REPO_DIR:-$WORK_ROOT/c600-inference-anatomy}"
MODEL_ROOT="${MODEL_ROOT:-$WORK_ROOT/models}"
MODEL_MODE="${MODEL_MODE:-ro}"

if [ ! -d "$REPO_DIR" ]; then
  echo "ERROR: repo dir not found: $REPO_DIR (run remote_sync.py push-repo first or set REPO_DIR)" >&2
  exit 2
fi

if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  echo "container already exists: $NAME"
  docker ps -a --filter "name=^/${NAME}$" --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}'
  exit 0
fi

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "ERROR: docker image not found locally: $IMAGE" >&2
  echo "Set IMAGE to the local vLLM-metax image or pull it first." >&2
  exit 3
fi
echo "image_id: $(docker image inspect "$IMAGE" --format '{{.Id}}')"

docker run -d --name "$NAME" \
  --network host --ipc host --privileged --ulimit memlock=-1:-1 \
  -v "$WORK_ROOT:$WORK_ROOT" \
  -v "$MODEL_ROOT:$MODEL_ROOT:$MODEL_MODE" \
  -w "$REPO_DIR" \
  --entrypoint /bin/bash \
  "$IMAGE" -c "sleep infinity"

docker ps --filter "name=^/${NAME}$" --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}'
docker exec "$NAME" bash -lc "cd '$REPO_DIR' && pwd && git rev-parse --short HEAD 2>/dev/null || true"
echo "OK: container $NAME is running."
