#!/usr/bin/env bash
# R8.3 Exit Gate: Verify production DataHive cutover & mainnet (finney) launch readiness.
#
# Runs strictly read-only DataHive checks (0 production studies served, 0 daily quota
# consumed) alongside mainnet host/config/Neon preflight, live off-Neon backup +
# isolated restore drill, and recomputing auditor dry-run against the live API.
#
# Run as root on the mainnet validator host (preserve NEON_API_KEY & NEON_PROJECT_ID
# via `sudo -E` when verifying Neon PITR & production branch target):
#   sudo -E ./scripts/r8_3_exit_gate.sh \
#     --api-url https://api.joinradiant.app \
#     --manifest /opt/radiant/campaign/fixtures/mainnet-cxr-001.json
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: sudo -E ./scripts/r8_3_exit_gate.sh [OPTIONS]

Run the R8.3 production DataHive & mainnet (finney) exit gate:
  1. Mainnet & host preflight (finney burn UID/hotkey, SDK-pinned fee recipient,
     production HTTPS DataHive + RPM<=60, tmpfs scratch, swap-off, hotkey-only
     weights wallet, Neon production branch + PITR, migrations/view, systemd
     daemons + Caddy [timers stay paused until post-gate activation], API)
  2. Read-only production DataHive UAT (0 studies served)
  3. Read-only balanced-v2 Campaign Draw UAC against the mainnet manifest (0 studies served)
  4. Live least-privilege off-Neon pg_dump backup to private S3
  5. Isolated off-Neon restore drill on the production Neon branch
  6. Recomputing auditor dry-run against the live finney API

Options:
  --api-url URL             Public or local API URL (defaults from caddy.env or http://127.0.0.1:8000)
  --manifest PATH           Mainnet campaign manifest JSON (default: <install>/campaign/fixtures/mainnet-cxr-001.json)
  --cvm-id ID               Hippius AMD SEV-SNP CVM ID for attestation check
  --neon-branch NAME        Expected Neon branch name (default: production)
  --min-pitr-hours N        Minimum Neon PITR history retention in hours (default: 24)
  --simulate-rounds N       Consecutive disjoint rounds for Draw UAC (default: 3)
  --require-multi-label     Fail Draw UAC C4/C6 if multi-label co-occurrences are scarce
  --report-dir DIR          Root-owned directory for gate reports (default: temp dir under /tmp)
  --check-timers            Also require radiant-usage-audit.timer & radiant-db-backup.timer active in Stage 1
  --skip-tmpfs              Skip tmpfs scratch mount check (non-production hosts only)
  --skip-swap-check         Skip /proc/swaps check (non-production hosts only)
  --skip-neon-api           Skip Neon API branch/PITR verification (when NEON_API_KEY is not exported)
  --test-alert              Optional: verify live webhook delivery via /etc/radiant/alerts.env
  --allow-default-burn-uid  Allow RADIANT_BURN_UID=0 on finney (only if owner UID is truly 0)
  -h, --help                Show this help message and exit
EOF
}

INSTALL_DIR="${RADIANT_INSTALL_DIR:-/opt/radiant}"
ETC_DIR="${RADIANT_ETC_DIR:-/etc/radiant}"
PYTHON="${INSTALL_DIR}/.venv/bin/python"

API_URL=""
MANIFEST=""
CVM_ID=""
NEON_BRANCH_EXPECTED="production"
MIN_PITR_HOURS="24"
SIMULATE_ROUNDS="3"
REQUIRE_MULTI_LABEL=0
REPORT_DIR=""
CHECK_TIMERS=0
SKIP_TMPFS=0
SKIP_SWAP=0
SKIP_NEON_API=0
TEST_ALERT=0
ALLOW_DEFAULT_BURN_UID=0

need_val() {
  if [[ $# -lt 2 || -z "${2:-}" ]]; then
    echo "error: option $1 requires a value" >&2
    usage >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --api-url) need_val "$@"; API_URL="$2"; shift 2 ;;
    --manifest) need_val "$@"; MANIFEST="$2"; shift 2 ;;
    --cvm-id) need_val "$@"; CVM_ID="$2"; shift 2 ;;
    --neon-branch) need_val "$@"; NEON_BRANCH_EXPECTED="$2"; shift 2 ;;
    --min-pitr-hours) need_val "$@"; MIN_PITR_HOURS="$2"; shift 2 ;;
    --simulate-rounds) need_val "$@"; SIMULATE_ROUNDS="$2"; shift 2 ;;
    --require-multi-label) REQUIRE_MULTI_LABEL=1; shift ;;
    --report-dir) need_val "$@"; REPORT_DIR="$2"; shift 2 ;;
    --check-timers) CHECK_TIMERS=1; shift ;;
    --skip-tmpfs) SKIP_TMPFS=1; shift ;;
    --skip-swap-check) SKIP_SWAP=1; shift ;;
    --skip-neon-api) SKIP_NEON_API=1; shift ;;
    --test-alert) TEST_ALERT=1; shift ;;
    --allow-default-burn-uid) ALLOW_DEFAULT_BURN_UID=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ! -x "$PYTHON" ]]; then
  echo "error: ${PYTHON} not found; run sudo ./ops/install_systemd.sh first" >&2
  exit 1
fi

abspath_no_follow() {
  "$PYTHON" -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$1"
}

MANIFEST="${MANIFEST:-${INSTALL_DIR}/campaign/fixtures/mainnet-cxr-001.json}"
MANIFEST="$(abspath_no_follow "$MANIFEST")"
if [[ ! -f "$MANIFEST" ]]; then
  echo "error: manifest file not found: ${MANIFEST}" >&2
  exit 1
fi

if [[ -z "$REPORT_DIR" ]]; then
  REPORT_DIR="$(mktemp -d /tmp/r8-3-reports.XXXXXX)"
else
  REPORT_DIR="$(abspath_no_follow "$REPORT_DIR")"
  if [[ -L "$REPORT_DIR" ]]; then
    echo "error: ${REPORT_DIR} must be a plain directory (not a symlink)" >&2
    exit 1
  fi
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
for report_file in \
  preflight.txt \
  datahive-uat.md \
  datahive-uat.json \
  campaign-draw-uac.md \
  campaign-draw-uac.json \
  usage-audit-window.txt \
  backup.json \
  restore-drill.md; do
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

echo "==> [1/6] Mainnet & host preflight (${API_URL})"
PREFLIGHT_ARGS=(
  --check-db
  --check-datahive
  --check-systemd
  --check-mainnet
  --check-weights-wallet
  --api-url "$API_URL"
)
if [[ "$CHECK_TIMERS" -eq 0 ]]; then
  PREFLIGHT_ARGS+=(--skip-systemd-timers)
fi
if [[ "$SKIP_TMPFS" -eq 0 ]]; then
  PREFLIGHT_ARGS+=(--require-tmpfs-scratch --scratch-dir /var/lib/radiant/scratch --scratch-dir /var/lib/radiant/round-scratch)
fi
if [[ "$SKIP_SWAP" -eq 0 ]]; then
  PREFLIGHT_ARGS+=(--require-no-swap)
fi
if [[ -n "$CVM_ID" ]]; then
  PREFLIGHT_ARGS+=(--cvm-id "$CVM_ID")
fi
if [[ "$SKIP_NEON_API" -eq 0 ]]; then
  PREFLIGHT_ARGS+=(--check-neon-branch "$NEON_BRANCH_EXPECTED" --min-pitr-hours "$MIN_PITR_HOURS")
  for daemon_env in api.env watcher.env worker.env round-worker.env weights.env backup.env; do
    PREFLIGHT_ARGS+=(--neon-db-env-file "${ETC_DIR}/${daemon_env}")
  done
fi
if [[ "$ALLOW_DEFAULT_BURN_UID" -eq 1 ]]; then
  PREFLIGHT_ARGS+=(--allow-default-burn-uid)
fi

(
  set -a
  source "${ETC_DIR}/api.env"
  source "${ETC_DIR}/round-worker.env"
  source "${ETC_DIR}/weights.env"
  # Re-apply admin.env last for direct DB URL + RADIANT_FEE_RECIPIENT
  source "${ETC_DIR}/admin.env"
  set +a
  cd "$INSTALL_DIR"
  "$PYTHON" -m scripts.preflight "${PREFLIGHT_ARGS[@]}" | tee "${REPORT_DIR}/preflight.txt"
)

# Record the read-only DataHive verification window BEFORE any UAT/UAC calls and
# finalize it on both success and failure so operators can reconcile /usage events.
WINDOW_FILE="${REPORT_DIR}/usage-audit-window.txt"
READONLY_START_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
READONLY_WINDOW_OPEN=1
cat > "$WINDOW_FILE" <<EOF
# Authorized read-only DataHive operator verification window (0 studies served).
# Reconcile any listed/metadata_read /usage entries in this window when running
# radiant-usage-audit.timer for the first time after cutover.
read_only_uat_uac_start_utc=${READONLY_START_UTC}
EOF

finalize_usage_window() {
  local rc="$1"
  if [[ "${READONLY_WINDOW_OPEN:-0}" -eq 1 ]]; then
    READONLY_WINDOW_OPEN=0
    READONLY_END_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    local status_label="passed"
    if [[ "$rc" -ne 0 ]]; then
      status_label="failed(rc=${rc})"
    fi
    {
      echo "read_only_uat_uac_end_utc=${READONLY_END_UTC}"
      echo "read_only_uat_uac_status=${status_label}"
    } >> "$WINDOW_FILE"
  fi
}

trap 'rc=$?; finalize_usage_window "$rc"; exit "$rc"' EXIT

echo "==> [2/6] Read-only production DataHive UAT (0 studies served)"
(
  set -a
  source "${ETC_DIR}/round-worker.env"
  set +a
  cd "$INSTALL_DIR"
  "$PYTHON" -m scripts.datahive_uat \
    --read-only \
    --out "${REPORT_DIR}/datahive-uat.md" \
    --json-out "${REPORT_DIR}/datahive-uat.json"
)

echo "==> [3/6] Read-only Campaign Draw UAC (balanced-v2, ${SIMULATE_ROUNDS} rounds, manifest=${MANIFEST})"
UAC_ARGS=(
  --manifest "$MANIFEST"
  --simulate-rounds "$SIMULATE_ROUNDS"
  --out "${REPORT_DIR}/campaign-draw-uac.md"
  --json-out "${REPORT_DIR}/campaign-draw-uac.json"
)
if [[ "$REQUIRE_MULTI_LABEL" -eq 1 ]]; then
  UAC_ARGS+=(--require-multi-label)
fi
(
  set -a
  source "${ETC_DIR}/round-worker.env"
  set +a
  cd "$INSTALL_DIR"
  "$PYTHON" -m scripts.campaign_draw_uac "${UAC_ARGS[@]}" --max-rpm "${DATAHIVE_MAX_RPM:-55}"
)

finalize_usage_window 0

echo "==> [4/6] Off-Neon pg_dump backup (least-privilege radiant_readonly -> private S3)"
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

echo "==> [5/6] Isolated off-Neon restore drill (${S3_KEY})"
(
  set -a
  source "${ETC_DIR}/admin.env"
  set +a
  cd "$INSTALL_DIR"
  "$PYTHON" -m scripts.backup_db restore-drill --s3-key "$S3_KEY" --out "${REPORT_DIR}/restore-drill.md"
)

if [[ "$TEST_ALERT" -eq 1 ]]; then
  echo "==> [5b/6] Testing optional operator webhook alert (${ETC_DIR}/alerts.env)"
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

echo "==> [6/6] Recomputing auditor dry-run against ${API_URL}"
(
  set -a
  source "${ETC_DIR}/weights.env"
  set +a
  if [[ -z "${RADIANT_BURN_HOTKEY:-}" ]]; then
    echo "error: RADIANT_BURN_HOTKEY must be set in ${ETC_DIR}/weights.env for finney auditor verification" >&2
    exit 1
  fi
  cd "$INSTALL_DIR"
  "$PYTHON" -m scripts.auditor \
    --api-url "$API_URL" \
    --network "${RADIANT_NETWORK:-finney}" \
    --netuid "${RADIANT_NETUID:?RADIANT_NETUID must be set in weights.env}" \
    --burn-hotkey "${RADIANT_BURN_HOTKEY}" \
    --once --dry-run
)

echo "R8.3 exit gate PASSED."
echo "Reports written to ${REPORT_DIR}."
echo "Authorized read-only DataHive UAT/UAC UTC window: ${READONLY_START_UTC} .. ${READONLY_END_UTC}"
echo "Before enabling radiant-usage-audit.timer, reconcile verified operator read-only calls and verify 0 findings:"
echo "  sudo bash -c 'set -euo pipefail; set -a; source ${ETC_DIR}/round-worker.env; set +a; cd ${INSTALL_DIR}; .venv/bin/python -m data.usage_audit --reconcile-operator-report ${REPORT_DIR}/datahive-uat.json --reconcile-operator-report ${REPORT_DIR}/campaign-draw-uac.json --hours 25'"
echo "After enabling radiant-usage-audit.timer & radiant-db-backup.timer, verify all units with:"
echo "  sudo ${PYTHON} -m scripts.preflight --check-systemd"
