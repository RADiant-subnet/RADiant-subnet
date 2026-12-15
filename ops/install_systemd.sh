#!/usr/bin/env bash
# Idempotent installer / upgrader for running the RADiant validator natively
# under systemd on any Linux VM (regular cloud VM, bare-metal, or Confidential VM).
#
# Usage:
#   sudo ./ops/install_systemd.sh
#
# Safe to re-run on upgrades: existing /etc/radiant/*.env files are never overwritten.
set -euo pipefail

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
    echo "error: run as root (e.g. sudo $0)" >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INSTALL_DIR="${RADIANT_INSTALL_DIR:-/opt/radiant}"
ETC_DIR="${RADIANT_ETC_DIR:-/etc/radiant}"
SCRATCH_DIR="${RADIANT_SCRATCH_DIR:-/var/lib/radiant/scratch}"
ROUND_SCRATCH_DIR="${RADIANT_ROUND_SCRATCH_DIR:-/var/lib/radiant/round-scratch}"
SYSTEMD_DIR="/etc/systemd/system"

UV_BIN="$(command -v uv || true)"
if [[ -z "$UV_BIN" ]]; then
    for candidate in /usr/local/bin/uv /root/.local/bin/uv /home/*/.local/bin/uv; do
        if [[ -x "$candidate" ]]; then
            UV_BIN="$candidate"
            break
        fi
    done
fi
if [[ -z "$UV_BIN" ]]; then
    echo "error: 'uv' not found in PATH; install uv first (https://docs.astral.sh/uv/)" >&2
    exit 1
fi

NOLOGIN="/usr/sbin/nologin"
[[ -x "$NOLOGIN" ]] || NOLOGIN="/sbin/nologin"
[[ -x "$NOLOGIN" ]] || NOLOGIN="/bin/false"

echo "==> Ensuring dedicated service users"
for svc_user in radiant-api radiant-watcher radiant-worker radiant-round-worker radiant-weights radiant-backup radiant-alert; do
    if ! id -u "$svc_user" >/dev/null 2>&1; then
        useradd --system --no-create-home --home-dir /nonexistent --shell "$NOLOGIN" "$svc_user"
    fi
done

echo "==> Syncing repository into ${INSTALL_DIR}"
mkdir -p "$INSTALL_DIR"
if command -v rsync >/dev/null 2>&1; then
    rsync -a --delete \
        --include='*.env.example' \
        --include='*.env.template' \
        --include='.env.example' \
        --include='.env.r45.example' \
        --include='.env.template' \
        --exclude='/.git/' \
        --exclude='/.venv/' \
        --exclude='/my-miner/' \
        --exclude='/.r0_scratch/' \
        --exclude='.env' \
        --exclude='.env.*' \
        --exclude='*.env' \
        --exclude='solution.zip' \
        --exclude='receipt.json' \
        --exclude='__pycache__/' \
        --exclude='.pytest_cache/' \
        --exclude='.mypy_cache/' \
        --exclude='.ruff_cache/' \
        "${REPO_ROOT}/" "${INSTALL_DIR}/"
else
    echo "warning: rsync not found; using tar copy (stale files in ${INSTALL_DIR} will not be pruned)" >&2
    tar -C "$REPO_ROOT" \
        --exclude='.git' --exclude='.venv' --exclude='./my-miner' --exclude='.r0_scratch' \
        --exclude='.env' --exclude='.env.local' --exclude='.env.r45' --exclude='*.env' \
        --exclude='solution.zip' --exclude='receipt.json' \
        --exclude='__pycache__' --exclude='.pytest_cache' --exclude='.mypy_cache' --exclude='.ruff_cache' \
        -cf - . | tar -C "$INSTALL_DIR" -xf -
fi
# Defense in depth: never leave nested secret env files (e.g. my-miner/.env) in INSTALL_DIR before a+rX.
find "$INSTALL_DIR" -type f \( -name '.env' -o \( -name '.env.*' ! -name '*.example' ! -name '*.template' \) -o -name '*.env' \) -delete

echo "==> Installing Python dependencies with uv"
(
    cd "$INSTALL_DIR"
    "$UV_BIN" sync --frozen --extra validator --extra chain --extra sdk
)
chown -R root:root "$INSTALL_DIR"
chmod -R a+rX "$INSTALL_DIR"

echo "==> Preparing ${SCRATCH_DIR}, ${ROUND_SCRATCH_DIR}, /var/lib/radiant/weights, /var/lib/radiant/deploy, and ${ETC_DIR}"
install -d -m 0755 /var/lib/radiant
install -d -o root -g root -m 0755 /var/lib/radiant/deploy
install -d -o radiant-worker -g radiant-worker -m 0750 "$SCRATCH_DIR"
install -d -o radiant-round-worker -g radiant-round-worker -m 0750 "$ROUND_SCRATCH_DIR"
install -d -o radiant-weights -g radiant-weights -m 0700 /var/lib/radiant/weights
install -d -o root -g root -m 0700 "$ETC_DIR"

for tmpl in "${INSTALL_DIR}"/ops/systemd/env/*.env.example; do
    base="$(basename "$tmpl" .example)"
    dest="${ETC_DIR}/${base}"
    if [[ ! -f "$dest" ]]; then
        install -o root -g root -m 0600 "$tmpl" "$dest"
        if [[ "$base" == "deploy.env" ]]; then
            # Point RADIANT_DEPLOY_REPO at the checkout that ran install_systemd.sh.
            python3 - "$dest" "$REPO_ROOT" <<'PY'
import sys
from pathlib import Path
p, repo = Path(sys.argv[1]), sys.argv[2]
lines = []
for line in p.read_text(encoding="utf-8").splitlines():
    if line.startswith("RADIANT_DEPLOY_REPO="):
        lines.append(f"RADIANT_DEPLOY_REPO={repo}")
    else:
        lines.append(line)
p.write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
        fi
        echo "    created ${dest} (fill in secrets before starting services)"
    else
        echo "    kept existing ${dest}"
    fi
done

echo "==> Installing out-of-repo radiant-deploy runner and tmpfiles.d config"
install -d -o root -g root -m 0755 /usr/local/lib/radiant-deploy /usr/local/bin /etc/tmpfiles.d
tmp_deploy="$(mktemp /usr/local/lib/radiant-deploy/.deploy.py.XXXXXX)"
install -o root -g root -m 0755 "${INSTALL_DIR}/ops/deploy.py" "$tmp_deploy"
mv -f "$tmp_deploy" /usr/local/lib/radiant-deploy/deploy.py

tmp_bin="$(mktemp /usr/local/bin/.radiant-deploy.XXXXXX)"
cat >"$tmp_bin" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
exec /usr/bin/python3 /usr/local/lib/radiant-deploy/deploy.py "$@"
EOF
chown root:root "$tmp_bin"
chmod 0755 "$tmp_bin"
mv -f "$tmp_bin" /usr/local/bin/radiant-deploy

install -o root -g root -m 0644 "${INSTALL_DIR}/ops/systemd/radiant-deploy.tmpfiles.conf" /etc/tmpfiles.d/radiant-deploy.conf
if command -v systemd-tmpfiles >/dev/null 2>&1; then
    systemd-tmpfiles --create /etc/tmpfiles.d/radiant-deploy.conf
else
    install -d -o root -g root -m 0755 /run/radiant-deploy
    touch /run/radiant-deploy/activity.lock
    chown root:root /run/radiant-deploy/activity.lock
    chmod 0644 /run/radiant-deploy/activity.lock
fi

echo "==> Installing systemd unit files"
for unit in \
    radiant-api.service \
    radiant-watcher.service \
    radiant-worker.service \
    radiant-round-worker.service \
    radiant-weights.service \
    radiant-usage-audit.service \
    radiant-usage-audit.timer \
    radiant-db-backup.service \
    radiant-db-backup.timer \
    radiant-deploy.service \
    radiant-deploy.timer \
    radiant-alert@.service; do
    install -o root -g root -m 0644 "${INSTALL_DIR}/ops/systemd/${unit}" "${SYSTEMD_DIR}/${unit}"
done

if command -v caddy >/dev/null 2>&1 || [[ -d /etc/caddy ]]; then
    echo "==> Installing Caddyfile and caddy.service drop-in"
    install -d -m 0755 /etc/caddy "${SYSTEMD_DIR}/caddy.service.d"
    install -o root -g root -m 0644 "${INSTALL_DIR}/Caddyfile" /etc/caddy/Caddyfile
    install -o root -g root -m 0644 "${INSTALL_DIR}/ops/systemd/caddy-override.conf" \
        "${SYSTEMD_DIR}/caddy.service.d/override.conf"
else
    echo "note: caddy not installed; skipping /etc/caddy/Caddyfile (install caddy and re-run)"
fi

systemctl daemon-reload

cat <<EOF

Done. Next steps:
  1. Populate ${ETC_DIR}/{admin,api,watcher,worker,round-worker,weights,backup,alerts,caddy}.env
     (either edit by hand or generate from a verified .env with:
        sudo bash -c 'set -a; source .env; set +a; ${INSTALL_DIR}/.venv/bin/python -m scripts.bootstrap_systemd_env --apply').
  2. Run database migrations & least-privilege SQL role setup (using Neon's DIRECT URL):
       sudo bash -c 'set -a; source ${ETC_DIR}/admin.env; set +a; \\
         cd ${INSTALL_DIR} && .venv/bin/python -m db.migrate'
  3. Seed and open a campaign (see ${INSTALL_DIR}/ops/README.md).
  4. Enable and start the services and timers:
       sudo systemctl enable --now radiant-api radiant-watcher radiant-worker radiant-round-worker radiant-weights radiant-usage-audit.timer radiant-db-backup.timer caddy
  5. Optional — enable automatic 60-second deploys from origin/main (keeps DB migrations manual):
       sudo systemctl enable --now radiant-deploy.timer
       sudo radiant-deploy status
EOF
