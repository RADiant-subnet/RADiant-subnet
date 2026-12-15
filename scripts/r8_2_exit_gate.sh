#!/usr/bin/env bash
# R8.2 Exit Gate: Verify production systemd stack, tmpfs scratch mounts, Neon DB
# migrations/views, DataHive config, live off-Neon pg_dump backup + isolated
# restore drill, and auditor dry-run against the API (webhook alert test is
# optional and excluded by default; pass --test-alert to verify alerts.env).
#
# Run as root on the validator host after `install_systemd.sh` and starting services:
#   sudo ./scripts/r8_2_exit_gate.sh --api-url https://api.joinradiant.app
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: sudo ./scripts/r8_2_exit_gate.sh [OPTIONS]

Run the R8.2 validator host exit gate (preflight, off-Neon backup, isolated
restore drill, and recomputing auditor dry-run). Operator webhook alerts are
optional and excluded by default.

Options:
  --api-url URL             Public or local API URL (defaults from caddy.env or http://127.0.0.1:8000)
  --cvm-id ID               Hippius AMD SEV-SNP CVM ID for attestation check
  --report-dir DIR          Root-owned directory for gate reports (default: temp dir under /tmp)
  --skip-tmpfs              Skip tmpfs scratch mount check (non-production hosts only)
  --test-alert              Optional: verify live webhook delivery via /etc/radiant/alerts.env
  --allow-default-burn-uid  Allow RADIANT_BURN_UID=0 on finney during preflight
  -h, --help                Show this help message and exit
EOF
}

API_URL=""
CVM_ID=""
REPORT_DIR=""
SKIP_TMPFS=0
TEST_ALERT=0
ALLOW_DEFAULT_BURN_UID=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --api-url) API_URL="$2"; shift 2 ;;
    --cvm-id) CVM_ID="$2"; shift 2 ;;
    --report-dir) REPORT_DIR="$2"; shift 2 ;;
    --skip-tmpfs) SKIP_TMPFS=1; shift ;;
    --test-alert) TEST_ALERT=1; shift ;;
    --allow-default-burn-uid) ALLOW_DEFAULT_BURN_UID=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

INSTALL_DIR="${RADIANT_INSTALL_DIR:-/opt/radiant}"
ETC_DIR="${RADIANT_ETC_DIR:-/etc/radiant}"
PYTHON="${INSTALL_DIR}/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "error: ${PYTHON} not found; run sudo ./ops/install_systemd.sh first" >&2
  exit 1
fi

if [[ -z "$REPORT_DIR" ]]; then
  REPORT_DIR="$(mktemp -d /tmp/r8-2-reports.XXXXXX)"
else
  mkdir -p "$REPORT_DIR"
fi
if [[ ! -d "$REPORT_DIR" || -L "$REPORT_DIR" ]]; then
  echo "error: ${REPORT_DIR} must be a plain directory (not a symlink)" >&2
  exit 1
fi
if [[ "$(stat -c %u "$REPORT_DIR")" != "0" ]]; then
  echo "error: ${REPORT_DIR} must be owned by root" >&2
  exit 1
fi
chmod 0700 "$REPORT_DIR"
for report_file in preflight.txt backup.json restore-drill.md; do
  if [[ -L "${REPORT_DIR}/${report_file}" ]]; then
    echo "error: refusing to follow symlink ${REPORT_DIR}/${report_file}" >&2
    exit 1
  fi
done

if [[ -z "$API_URL" && -f "${ETC_DIR}/caddy.env" ]]; then
  SITE="$(grep -E '^RADIANT_API_SITE=' "${ETC_DIR}/caddy.env" | head -n1 | cut -d= -f2- | tr -d "'\"")"
  if [[ "$SITE" == ":80" || -z "$SITE" ]]; then
    API_URL="http://127.0.0.1:8000"
  else
    API_URL="https://${SITE}"
  fi
fi
API_URL="${API_URL:-http://127.0.0.1:8000}"

echo "==> [1/4] Preflight: config, Caddyfile, Neon DB, DataHive, tmpfs, systemd, API (${API_URL})"
PREFLIGHT_ARGS=(--check-db --check-datahive --check-systemd --api-url "$API_URL")
if [[ "$SKIP_TMPFS" -eq 0 ]]; then
  PREFLIGHT_ARGS+=(--require-tmpfs-scratch --scratch-dir /var/lib/radiant/scratch --scratch-dir /var/lib/radiant/round-scratch)
fi
if [[ -n "$CVM_ID" ]]; then
  PREFLIGHT_ARGS+=(--cvm-id "$CVM_ID")
fi
if [[ "$ALLOW_DEFAULT_BURN_UID" -eq 1 ]]; then
  PREFLIGHT_ARGS+=(--allow-default-burn-uid)
fi

(
  set -a
  source "${ETC_DIR}/api.env"
  source "${ETC_DIR}/round-worker.env"
  source "${ETC_DIR}/weights.env"
  # Re-apply admin.env RADIANT_DATABASE_URL for direct DB inspection
  source "${ETC_DIR}/admin.env"
  set +a
  cd "$INSTALL_DIR"
  "$PYTHON" -m scripts.preflight "${PREFLIGHT_ARGS[@]}" | tee "${REPORT_DIR}/preflight.txt"
)

echo "==> [2/4] Off-Neon pg_dump backup (least-privilege radiant_readonly -> private S3)"
BACKUP_JSON="${REPORT_DIR}/backup.json"
(
  set -a
  source "${ETC_DIR}/backup.env"
  set +a
  cd "$INSTALL_DIR"
  "$PYTHON" -m scripts.backup_db backup --json | tee "$BACKUP_JSON"
)
S3_KEY="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["s3_key"] or "")' "$BACKUP_JSON")"
if [[ -z "$S3_KEY" ]]; then
  echo "error: backup did not produce an S3 key" >&2
  exit 1
fi

echo "==> [3/4] Isolated off-Neon restore drill (${S3_KEY})"
(
  set -a
  source "${ETC_DIR}/admin.env"
  set +a
  cd "$INSTALL_DIR"
  "$PYTHON" -m scripts.backup_db restore-drill --s3-key "$S3_KEY" --out "${REPORT_DIR}/restore-drill.md"
)

if [[ "$TEST_ALERT" -eq 1 ]]; then
  echo "==> [3b/4] Testing optional operator webhook alert (${ETC_DIR}/alerts.env)"
  if [[ ! -f "${ETC_DIR}/alerts.env" ]]; then
    echo "error: ${ETC_DIR}/alerts.env not found (required when passing --test-alert)" >&2
    exit 1
  fi
  (
    set -a
    source "${ETC_DIR}/alerts.env"
    set +a
    cd "$INSTALL_DIR"
    "$PYTHON" -m ops.alerts --test
  )
fi

echo "==> [4/4] Recomputing auditor dry-run against ${API_URL}"
(
  set -a
  source "${ETC_DIR}/weights.env"
  set +a
  cd "$INSTALL_DIR"
  "$PYTHON" -m scripts.auditor \
    --api-url "$API_URL" \
    --network "${RADIANT_NETWORK:-test}" \
    --netuid "${RADIANT_NETUID:-706}" \
    --once --dry-run
)

echo "R8.2 exit gate PASSED. Reports written to ${REPORT_DIR}."
