# scripts/

| 脚本 | 运行位置 | 作用 |
|---|---|---|
| `env_report.sh` | 服务器/容器内 | 只读采集环境（GPU/MACA/Python/包/仓库）；原始输出本地保留，不提交 |
| `remote_sync.py` | 本地 | 本地 ↔ 服务器：SSH 检查、执行、上传/下载、`push-repo`、`pull-dir`、`install-key`（不保存凭据） |
| `start_container.sh` | 服务器宿主机 | 启动本项目容器 `c600-anatomy`（`sleep infinity` 常驻） |

## 常用命令

```powershell
# 凭据只在当前进程环境变量里
$env:REMOTE_HOST="<host>"; $env:REMOTE_USER="<user>"; $env:REMOTE_PASSWORD="<password>"

python scripts/remote_sync.py check
python scripts/remote_sync.py push-repo --remote <workspace>/c600-inference-anatomy

# 容器（把 IMAGE / WORK_ROOT / REPO_DIR / MODEL_ROOT 设成实际值）
python scripts/remote_sync.py exec --cmd "IMAGE=<image> REPO_DIR=<workspace>/c600-inference-anatomy MODEL_ROOT=<models> bash <workspace>/c600-inference-anatomy/scripts/start_container.sh"

python scripts/remote_sync.py exec --cmd "docker exec -w <workspace>/c600-inference-anatomy c600-anatomy bash -lc 'bash scripts/env_report.sh | tee docs/env/$(date +%Y%m%d)_env.txt'"
python scripts/remote_sync.py pull-dir --remote <workspace>/c600-inference-anatomy/docs/env --local docs/env
```

说明：

- `push-repo` 会带上 `.git` 与当前工作区文件（排除缓存/大文件/`private/`/`results/raw` 等），所以先 `git commit`（并 push）再推送，服务器上 `git rev-parse HEAD` 可对齐；
- 不要在服务器上改代码；本地改完 → commit/push → push-repo 覆盖；服务器产物用 `pull-dir` 拉回本地后提交；
- `remote_sync.py` 用 paramiko，优先 key（`~/.ssh/id_ed25519`），其次 `REMOTE_PASSWORD`；`install-key` 可把本地公钥装到远端；
- `private/` 存放本地私有笔记（主机、镜像 tag、实际路径等），已 gitignore 且不会被 `push-repo` 上传。
