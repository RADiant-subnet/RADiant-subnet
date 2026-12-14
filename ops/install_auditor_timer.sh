#!/usr/bin/env bash
# Rootless installer for the 60-second RADiant auditor auto-update timer.
# Usage: ./ops/install_auditor_timer.sh [--manager pm2|systemd-user|systemd-system] [--service radiant-auditor] [--branch main]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANAGER="pm2"
SERVICE="radiant-auditor"
BRANCH="main"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --manager) MANAGER="$2"; shift 2 ;;
        --service) SERVICE="$2"; shift 2 ;;
        --branch)  BRANCH="$2"; shift 2 ;;
        *) echo "usage: $0 [--manager pm2|systemd-user|systemd-system] [--service radiant-auditor] [--branch main]" >&2; exit 2 ;;
    esac
done

mkdir -p "${HOME}/.local/bin" "${HOME}/.config/radiant" "${HOME}/.config/systemd/user"
install -m 0755 "${REPO_ROOT}/ops/auditor_deploy.py" "${HOME}/.local/bin/radiant-auditor-deploy"
install -m 0644 "${REPO_ROOT}/ops/systemd/user/radiant-auditor-deploy.service" "${HOME}/.config/systemd/user/radiant-auditor-deploy.service"
install -m 0644 "${REPO_ROOT}/ops/systemd/user/radiant-auditor-deploy.timer" "${HOME}/.config/systemd/user/radiant-auditor-deploy.timer"

ENV_FILE="${HOME}/.config/radiant/auditor-deploy.env"
if [[ ! -f "$ENV_FILE" ]]; then
    PM2_BIN="$(command -v pm2 || true)"
    UV_BIN="$(command -v uv || true)"
    EXTRA_PATH=""
    [[ -n "$PM2_BIN" ]] && EXTRA_PATH="$(dirname "$PM2_BIN"):${EXTRA_PATH}"
    [[ -n "$UV_BIN" ]] && EXTRA_PATH="$(dirname "$UV_BIN"):${EXTRA_PATH}"
    {
        echo "RADIANT_AUDITOR_REPO=${REPO_ROOT}"
        echo "RADIANT_AUDITOR_REMOTE=origin"
        echo "RADIANT_AUDITOR_BRANCH=${BRANCH}"
        echo "RADIANT_AUDITOR_MANAGER=${MANAGER}"
        echo "RADIANT_AUDITOR_SERVICE=${SERVICE}"
        [[ -n "$PM2_BIN" ]] && echo "RADIANT_AUDITOR_PM2_BIN=${PM2_BIN}"
        [[ -n "$UV_BIN" ]] && echo "RADIANT_AUDITOR_UV_BIN=${UV_BIN}"
        [[ -n "$EXTRA_PATH" ]] && echo "PATH=${EXTRA_PATH}/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    } >"$ENV_FILE"
    chmod 0600 "$ENV_FILE"
    echo "Created ${ENV_FILE}"
else
    echo "Kept existing ${ENV_FILE}"
fi

command -v systemctl >/dev/null 2>&1 && systemctl --user daemon-reload 2>/dev/null || true

cat <<EOF
Installed radiant-auditor-deploy (${MANAGER}:${SERVICE}). Enable the 60s timer with:
  systemctl --user enable --now radiant-auditor-deploy.timer
  sudo loginctl enable-linger "\$USER"
EOF
