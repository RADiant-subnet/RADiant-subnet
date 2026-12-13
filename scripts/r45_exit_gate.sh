#!/usr/bin/env bash
# R4.5 Exit Gate (verbose): Production VM (Hippius CVM or regular/bare-metal VM),
# real Neon Postgres, Hippius S3, native systemd + Caddy, and base miner E2E
# with explicit Modal token credentials.
#
# Usage:
#   scripts/r45_exit_gate.sh                       # full 9-step E2E gate
#   scripts/r45_exit_gate.sh --neon-only           # steps 1-2 only (Neon API + RBAC checks)
#   scripts/r45_exit_gate.sh --skip-vm-create      # reuse HIPPIUS_VM_ID or R45_VM_HOST
#   scripts/r45_exit_gate.sh --skip-attestation    # for regular cloud VMs / bare-metal
#   scripts/r45_exit_gate.sh --skip-submit         # stop after VM validate (no chain submit)
#   scripts/r45_exit_gate.sh --resume sha256:...   # skip validate+submit; verify an existing submission
#   scripts/r45_exit_gate.sh --env-file .env.r45
#
# Secrets are NEVER printed to stdout/stderr.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO_ROOT="$(pwd)"

ENV_FILE=".env.r45"
NEON_ONLY=0
SKIP_VM_CREATE=0
SKIP_ATTESTATION=0
SKIP_SUBMIT=0
RESUME_SHA=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --env-file) ENV_FILE="$2"; shift 2 ;;
    --neon-only) NEON_ONLY=1; shift ;;
    --skip-vm-create) SKIP_VM_CREATE=1; shift ;;
    --skip-attestation) SKIP_ATTESTATION=1; shift ;;
    --skip-submit) SKIP_SUBMIT=1; shift ;;
    --resume) RESUME_SHA="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

ts() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
banner() { printf '\n\033[1;36m[%s] === %s ===\033[0m\n' "$(ts)" "$*"; }
info()   { printf '[%s]   INFO  %s\n' "$(ts)" "$*"; }
pass()   { printf '[%s]   \033[32mPASS\033[0m  %s\n' "$(ts)" "$*"; }
warn()   { printf '[%s]   \033[33mWARN\033[0m  %s\n' "$(ts)" "$*"; }
fail()   { printf '[%s]   \033[31mFAIL\033[0m  %s\n' "$(ts)" "$*" >&2; exit 1; }

WORKDIR="$(mktemp -d -t radiant-r45gate.XXXXXX)"
chmod 0700 "$WORKDIR"
CREATED_VM_ID=""
TUNNEL_PID=""

cleanup() {
  local rc=$?
  if [[ -n "$TUNNEL_PID" ]]; then
    kill "$TUNNEL_PID" >/dev/null 2>&1 || true
  fi
  if [[ -n "$CREATED_VM_ID" && "${R45_KEEP_VM:-1}" == "0" ]]; then
    info "Destroying temporary Hippius VM ${CREATED_VM_ID} (R45_KEEP_VM=0)..."
    python3 scripts/hippius_vm.py destroy "$CREATED_VM_ID" --yes || true
  elif [[ -n "$CREATED_VM_ID" ]]; then
    info "Keeping Hippius VM ${CREATED_VM_ID} running (R45_KEEP_VM=${R45_KEEP_VM:-1}); destroy later with:"
    info "  set -a; source ${ENV_FILE}; set +a; python3 scripts/hippius_vm.py destroy ${CREATED_VM_ID} --yes"
  fi
  rm -rf "$WORKDIR"
  exit "$rc"
}
trap cleanup EXIT

# ─────────────────────────────────────────────────────────────────────────────
banner "STEP 1/9: Load and validate environment (${ENV_FILE} + .env defaults)"
# ─────────────────────────────────────────────────────────────────────────────
[[ -f "$ENV_FILE" ]] || fail "Env file ${ENV_FILE} not found (copy .env.r45.example to ${ENV_FILE})"

# Load shared defaults from .env first (S3, Modal, HF, fee recipient), then override with .env.r45.
if [[ -f ".env" ]]; then
  info "Loading shared runtime defaults from .env"
  set -a; source .env; set +a
fi
info "Loading R4.5 configuration from ${ENV_FILE}"
set -a; source "$ENV_FILE"; set +a

# Fall back to R0_HIPPIUS_S3_* if RADIANT_S3_* wasn't explicitly set.
export RADIANT_S3_ENDPOINT_URL="${RADIANT_S3_ENDPOINT_URL:-${R0_HIPPIUS_S3_ENDPOINT:-https://s3.hippius.com}}"
export RADIANT_S3_PRESIGN_ENDPOINT_URL="${RADIANT_S3_PRESIGN_ENDPOINT_URL:-${RADIANT_S3_ENDPOINT_URL}}"
export RADIANT_S3_REGION="${RADIANT_S3_REGION:-${R0_HIPPIUS_S3_REGION:-decentralized}}"
export RADIANT_S3_BUCKET="${RADIANT_S3_BUCKET:-${R0_HIPPIUS_S3_BUCKET:-}}"
export RADIANT_S3_ACCESS_KEY="${RADIANT_S3_ACCESS_KEY:-${R0_HIPPIUS_S3_ACCESS_KEY:-}}"
export RADIANT_S3_SECRET_KEY="${RADIANT_S3_SECRET_KEY:-${R0_HIPPIUS_S3_SECRET_KEY:-}}"

R45_S3_PREFIX="${R45_S3_PREFIX:-radiant-r45gate}"
R45_CAMPAIGN_ID="${R45_CAMPAIGN_ID:-testnet-cxr-001}"
R45_POLL_INTERVAL_S="${R45_POLL_INTERVAL_S:-15}"
R45_VM_USER="${R45_VM_USER:-ubuntu}"
R45_SSH_KEY_PATH="${R45_SSH_KEY_PATH/#\~/$HOME}"
R45_MOUNT_TMPFS="${R45_MOUNT_TMPFS:-1}"
R45_TMPFS_SIZE="${R45_TMPFS_SIZE:-8G}"
R45_API_SITE="${R45_API_SITE:-:80}"
R45_MINER_WALLET="${R45_MINER_WALLET:-bruh_dev_coldkey}"
R45_MINER_HOTKEY="${R45_MINER_HOTKEY:-bruh_dev_hotkey_3}"
R45_KEEP_VM="${R45_KEEP_VM:-1}"
R45_KEEP_PIN="${R45_KEEP_PIN:-0}"

check_var() {
  local name="$1"
  if [[ -n "${!name:-}" ]]; then
    info "  [set]     ${name}"
  else
    fail "Required env var ${name} is empty (set it in ${ENV_FILE} or .env)"
  fi
}

check_var NEON_API_KEY
check_var NEON_PROJECT_ID
info "  [value]   NEON_BRANCH=${NEON_BRANCH:-r45-testnet}  NEON_DATABASE=${NEON_DATABASE:-neondb}"

if [[ "$NEON_ONLY" -eq 0 ]]; then
  check_var RADIANT_S3_BUCKET
  check_var RADIANT_S3_ACCESS_KEY
  check_var RADIANT_S3_SECRET_KEY
  check_var MODAL_TOKEN_ID
  check_var MODAL_TOKEN_SECRET
  check_var HF_PIN_ORG
  check_var HF_PIN_TOKEN
  check_var RADIANT_FEE_RECIPIENT
  if [[ -z "${R45_VM_HOST:-}" ]]; then
    check_var HIPPIUS_API_TOKEN
  fi
  [[ -f "$R45_SSH_KEY_PATH" ]] || fail "SSH private key not found at ${R45_SSH_KEY_PATH}"
  info "  [value]   S3=${RADIANT_S3_ENDPOINT_URL}/${RADIANT_S3_BUCKET}/${R45_S3_PREFIX}"
  info "  [value]   HF_PIN_ORG=${HF_PIN_ORG}  CAMPAIGN=${R45_CAMPAIGN_ID}  API_SITE=${R45_API_SITE}"
fi
pass "Environment validated"

# ─────────────────────────────────────────────────────────────────────────────
banner "STEP 2/9: Neon DB branch/roles setup & real-credential RBAC checks"
# ─────────────────────────────────────────────────────────────────────────────
NEON_URLS_FILE="${WORKDIR}/neon_urls.env"
uv run --extra validator python -m scripts.check_neon \
  --project-id "${NEON_PROJECT_ID}" \
  --branch "${NEON_BRANCH:-r45-testnet}" \
  --database "${NEON_DATABASE:-neondb}" \
  --owner-role "${NEON_OWNER_ROLE:-neondb_owner}" \
  --ensure-branch \
  --ensure-roles \
  --verbose \
  --export-env-file "${NEON_URLS_FILE}"

set -a; source "${NEON_URLS_FILE}"; set +a
pass "Neon DB migrations, pooled runtime queries, and 4-role RBAC checks passed"

if [[ "$NEON_ONLY" -eq 1 ]]; then
  banner "DONE (--neon-only): Neon Postgres integration checks passed"
  exit 0
fi

# ─────────────────────────────────────────────────────────────────────────────
banner "STEP 3/9: Provision / resolve target VM and verify attestation"
# ─────────────────────────────────────────────────────────────────────────────
VM_ID="${HIPPIUS_VM_ID:-}"
VM_IP="${R45_VM_HOST:-}"

if [[ -n "$VM_IP" ]]; then
  info "Using explicit R45_VM_HOST=${VM_IP} (regular VM / bare-metal or pre-resolved CVM)"
else
  if [[ -z "$VM_ID" && "$SKIP_VM_CREATE" -eq 0 ]]; then
    [[ -n "${HIPPIUS_VM_FLAVOR:-}" ]] || fail "Set HIPPIUS_VM_FLAVOR in ${ENV_FILE} (e.g. medium; run: python3 scripts/hippius_vm.py catalog)"
    [[ -n "${HIPPIUS_VM_REGION:-}" ]] || fail "Set HIPPIUS_VM_REGION in ${ENV_FILE} (e.g. FR; must have free public IPs)"
    CREATE_ARGS=(
      create
      --name "${HIPPIUS_VM_NAME:-radiant-r45-validator}"
      --flavor "${HIPPIUS_VM_FLAVOR}"
      --region "${HIPPIUS_VM_REGION}"
    )
    if [[ -n "${HIPPIUS_SSH_KEY_ID:-}" ]]; then
      CREATE_ARGS+=(--ssh-key-id "${HIPPIUS_SSH_KEY_ID}")
    elif [[ -f "${R45_SSH_KEY_PATH}.pub" ]]; then
      info "No HIPPIUS_SSH_KEY_ID set; passing ${R45_SSH_KEY_PATH}.pub directly"
      CREATE_ARGS+=(--ssh-public-key-file "${R45_SSH_KEY_PATH}.pub")
    else
      fail "Set HIPPIUS_SSH_KEY_ID or ensure ${R45_SSH_KEY_PATH}.pub exists"
    fi
    [[ -n "${HIPPIUS_VM_IMAGE:-}" ]] && CREATE_ARGS+=(--image "${HIPPIUS_VM_IMAGE}")
    info "Creating Hippius AMD SEV-SNP Confidential VM (${HIPPIUS_VM_NAME:-radiant-r45-validator}, flavor=${HIPPIUS_VM_FLAVOR}, region=${HIPPIUS_VM_REGION}, public_ip=true)..."
    VM_JSON="${WORKDIR}/vm.json"
    python3 scripts/hippius_vm.py --json "${CREATE_ARGS[@]}" > "$VM_JSON"
    VM_ID="$(python3 -c 'import json,sys; from scripts.hippius_vm import extract_vm_id; print(extract_vm_id(json.load(open(sys.argv[1]))))' "$VM_JSON")"
    [[ -n "$VM_ID" ]] || fail "Hippius VM creation returned empty vm_id"
    CREATED_VM_ID="$VM_ID"
    info "Waiting for Hippius CVM vm_id=${VM_ID} to become ready..."
    python3 scripts/hippius_vm.py --json status "$VM_ID" --wait --timeout 420 > "$VM_JSON"
    VM_IP="$(python3 -c 'import json,sys; from scripts.hippius_vm import extract_vm_ip; print(extract_vm_ip(json.load(open(sys.argv[1]))))' "$VM_JSON")"
    pass "Created Hippius CVM vm_id=${VM_ID} ip=${VM_IP}"
  else
    [[ -n "$VM_ID" ]] || fail "Set HIPPIUS_VM_ID or R45_VM_HOST when using --skip-vm-create"
    info "Fetching status for existing Hippius VM ${VM_ID}..."
    VM_JSON="${WORKDIR}/vm.json"
    python3 scripts/hippius_vm.py --json status "$VM_ID" --wait > "$VM_JSON"
    VM_IP="$(python3 -c 'import json,sys; from scripts.hippius_vm import extract_vm_ip; print(extract_vm_ip(json.load(open(sys.argv[1]))))' "$VM_JSON")"
    pass "Resolved Hippius VM vm_id=${VM_ID} ip=${VM_IP}"
  fi
fi
[[ -n "$VM_IP" ]] || fail "Could not resolve VM public IP"

if [[ -n "$VM_ID" ]]; then
  FW_PORTS=(22)
  [[ "$R45_API_SITE" != :* ]] && FW_PORTS+=(80 443)
  info "Ensuring Hippius edge firewall allows TCP ports (${FW_PORTS[*]}) on vm_id=${VM_ID}..."
  python3 scripts/hippius_vm.py open-ports "$VM_ID" "${FW_PORTS[@]}"
fi

if [[ -n "$VM_ID" && "$SKIP_ATTESTATION" -eq 0 ]]; then
  info "Checking Hippius SEV-SNP hardware attestation for vm_id=${VM_ID}..."
  python3 scripts/hippius_vm.py attestation "$VM_ID" --require-attested --wait 90
  pass "Hippius hardware attestation verified for vm_id=${VM_ID}"
else
  warn "Skipping Hippius hardware attestation check (regular/bare-metal host or --skip-attestation)"
fi

SSH_OPTS=(
  -i "$R45_SSH_KEY_PATH"
  -o StrictHostKeyChecking=accept-new
  -o BatchMode=yes
  -o ConnectTimeout=15
  -o ServerAliveInterval=15
)
remote() { ssh "${SSH_OPTS[@]}" "${R45_VM_USER}@${VM_IP}" "$@"; }

info "Waiting for SSH (${R45_VM_USER}@${VM_IP}:22)..."
for i in $(seq 1 40); do
  if remote "echo ssh_ready" >/dev/null 2>&1; then
    break
  fi
  sleep 5
  [[ $i -eq 40 ]] && fail "SSH to ${R45_VM_USER}@${VM_IP} did not become ready after 200s"
done
remote "uname -a && lsb_release -ds 2>/dev/null || cat /etc/os-release | head -n 2"
pass "SSH ready on ${VM_IP}"

# ─────────────────────────────────────────────────────────────────────────────
banner "STEP 4/9: Install prerequisites and run ops/install_systemd.sh on VM"
# ─────────────────────────────────────────────────────────────────────────────
info "Ensuring python3 (>=3.12), rsync, curl, uv, and caddy are installed on ${VM_IP}..."
remote "bash -s" <<'REMOTE_PREREQS'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update -qq
  sudo apt-get install -y -qq curl ca-certificates rsync python3 python3-venv debian-keyring debian-archive-keyring apt-transport-https gnupg
  if ! command -v caddy >/dev/null 2>&1; then
    curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | sudo gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg --yes
    curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' | sudo tee /etc/apt/sources.list.d/caddy-stable.list >/dev/null
    sudo apt-get update -qq && sudo apt-get install -y -qq caddy
  fi
fi
if ! command -v uv >/dev/null 2>&1 && [[ ! -x /usr/local/bin/uv && ! -x /root/.local/bin/uv ]]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  sudo install -m 0755 "$HOME/.local/bin/uv" /usr/local/bin/uv
fi
echo "python3=$(python3 --version)  uv=$(command -v uv || echo /usr/local/bin/uv)  caddy=$(caddy version)"
REMOTE_PREREQS

info "Rsyncing local repository to ${VM_IP}:/tmp/radiant-src (excluding .git, .venv, .env*)..."
rsync -az --delete -e "ssh ${SSH_OPTS[*]}" \
  --exclude='/.git/' \
  --exclude='/.venv/' \
  --exclude='/.env' \
  --exclude='/.env.*' \
  --exclude='__pycache__/' \
  --exclude='.pytest_cache/' \
  "${REPO_ROOT}/" "${R45_VM_USER}@${VM_IP}:/tmp/radiant-src/"

info "Running sudo /tmp/radiant-src/ops/install_systemd.sh on VM..."
remote "sudo /tmp/radiant-src/ops/install_systemd.sh && rm -rf /tmp/radiant-src"

if [[ "$R45_MOUNT_TMPFS" == "1" ]]; then
  info "Configuring RAM-backed tmpfs (${R45_TMPFS_SIZE}) on /var/lib/radiant/scratch..."
  remote "sudo bash -s" <<REMOTE_TMPFS
set -euo pipefail
LINE='tmpfs /var/lib/radiant/scratch tmpfs size=${R45_TMPFS_SIZE},mode=0750,uid=radiant-worker,gid=radiant-worker,noexec,nosuid,nodev 0 0'
grep -q ' /var/lib/radiant/scratch ' /etc/fstab || echo "\$LINE" >> /etc/fstab
mountpoint -q /var/lib/radiant/scratch || mount /var/lib/radiant/scratch
chown radiant-worker:radiant-worker /var/lib/radiant/scratch
chmod 0750 /var/lib/radiant/scratch
findmnt /var/lib/radiant/scratch
REMOTE_TMPFS
  pass "tmpfs mounted on /var/lib/radiant/scratch"
else
  info "Skipping tmpfs mount (R45_MOUNT_TMPFS=0); using disk-backed /var/lib/radiant/scratch"
fi
pass "Installed /opt/radiant and systemd units on ${VM_IP}"

# ─────────────────────────────────────────────────────────────────────────────
banner "STEP 5/9: Provision least-privilege /etc/radiant/*.env files (0600 root:root)"
# ─────────────────────────────────────────────────────────────────────────────
push_env() {
  local name="$1"
  local content="$2"
  printf '%s\n' "$content" | remote "sudo install -o root -g root -m 0600 /dev/stdin /etc/radiant/${name}.env"
}

push_env admin "$(cat <<EOF
RADIANT_NETWORK=test
RADIANT_NETUID=706
RADIANT_DATABASE_URL='${NEON_OWNER_DIRECT_URL}'
RADIANT_DB_READONLY_ROLE=radiant_readonly
RADIANT_DB_READONLY_PASSWORD='${RADIANT_DB_READONLY_PASSWORD}'
RADIANT_DB_API_ROLE=radiant_api
RADIANT_DB_API_PASSWORD='${RADIANT_DB_API_PASSWORD}'
RADIANT_DB_WATCHER_ROLE=radiant_watcher
RADIANT_DB_WATCHER_PASSWORD='${RADIANT_DB_WATCHER_PASSWORD}'
RADIANT_DB_WORKER_ROLE=radiant_worker
RADIANT_DB_WORKER_PASSWORD='${RADIANT_DB_WORKER_PASSWORD}'
RADIANT_FEE_RECIPIENT='${RADIANT_FEE_RECIPIENT}'
RADIANT_FEE_TAO='${RADIANT_FEE_TAO:-0.01}'
RADIANT_S3_ENDPOINT_URL='${RADIANT_S3_ENDPOINT_URL}'
RADIANT_S3_REGION='${RADIANT_S3_REGION}'
RADIANT_S3_BUCKET='${RADIANT_S3_BUCKET}'
RADIANT_S3_PREFIX='${R45_S3_PREFIX}'
RADIANT_S3_ACCESS_KEY='${RADIANT_S3_ACCESS_KEY}'
RADIANT_S3_SECRET_KEY='${RADIANT_S3_SECRET_KEY}'
EOF
)"

push_env api "$(cat <<EOF
RADIANT_NETWORK=test
RADIANT_NETUID=706
RADIANT_DATABASE_URL='${NEON_API_DATABASE_URL}'
RADIANT_S3_ENDPOINT_URL='${RADIANT_S3_ENDPOINT_URL}'
RADIANT_S3_PRESIGN_ENDPOINT_URL='${RADIANT_S3_PRESIGN_ENDPOINT_URL}'
RADIANT_S3_REGION='${RADIANT_S3_REGION}'
RADIANT_S3_BUCKET='${RADIANT_S3_BUCKET}'
RADIANT_S3_PREFIX='${R45_S3_PREFIX}'
RADIANT_S3_ACCESS_KEY='${RADIANT_S3_ACCESS_KEY}'
RADIANT_S3_SECRET_KEY='${RADIANT_S3_SECRET_KEY}'
RADIANT_API_HOST=127.0.0.1
RADIANT_API_PORT=8000
RADIANT_UPLOAD_AUTH_TTL_S=300
RADIANT_PRESIGN_EXPIRES_S=600
RADIANT_UPLOADS_PER_HOTKEY_PER_HOUR=20
EOF
)"

push_env watcher "$(cat <<EOF
RADIANT_NETWORK=test
RADIANT_NETUID=706
RADIANT_DATABASE_URL='${NEON_WATCHER_DATABASE_URL}'
RADIANT_S3_ENDPOINT_URL='${RADIANT_S3_ENDPOINT_URL}'
RADIANT_S3_REGION='${RADIANT_S3_REGION}'
RADIANT_S3_BUCKET='${RADIANT_S3_BUCKET}'
RADIANT_S3_PREFIX='${R45_S3_PREFIX}'
RADIANT_S3_ACCESS_KEY='${RADIANT_S3_ACCESS_KEY}'
RADIANT_S3_SECRET_KEY='${RADIANT_S3_SECRET_KEY}'
RADIANT_POLL_INTERVAL_S=${R45_POLL_INTERVAL_S}
RADIANT_FEE_EXEMPT_HOTKEYS='${RADIANT_FEE_EXEMPT_HOTKEYS:-}'
RADIANT_MAX_PAYMENT_AGE_BLOCKS=7200
EOF
)"

push_env worker "$(cat <<EOF
RADIANT_NETWORK=test
RADIANT_NETUID=706
RADIANT_DATABASE_URL='${NEON_WORKER_DATABASE_URL}'
RADIANT_S3_ENDPOINT_URL='${RADIANT_S3_ENDPOINT_URL}'
RADIANT_S3_REGION='${RADIANT_S3_REGION}'
RADIANT_S3_BUCKET='${RADIANT_S3_BUCKET}'
RADIANT_S3_PREFIX='${R45_S3_PREFIX}'
RADIANT_S3_ACCESS_KEY='${RADIANT_S3_ACCESS_KEY}'
RADIANT_S3_SECRET_KEY='${RADIANT_S3_SECRET_KEY}'
RADIANT_POLL_INTERVAL_S=${R45_POLL_INTERVAL_S}
RADIANT_WORKER_SCRATCH=/var/lib/radiant/scratch
SANDBOX_GPU_WAIT_S=900
RADIANT_INFRA_RETRY_AFTER_S=900
MODAL_TOKEN_ID='${MODAL_TOKEN_ID}'
MODAL_TOKEN_SECRET='${MODAL_TOKEN_SECRET}'
RADIANT_MODAL_ENVIRONMENT='${RADIANT_MODAL_ENVIRONMENT:-}'
HF_PIN_ORG='${HF_PIN_ORG}'
HF_PIN_TOKEN='${HF_PIN_TOKEN}'
EOF
)"

push_env caddy "$(cat <<EOF
RADIANT_API_SITE=${R45_API_SITE}
RADIANT_API_UPSTREAM=127.0.0.1:8000
EOF
)"

info "Verifying key separation and 0600 permissions in /etc/radiant/ (values redacted):"
remote "sudo bash -c '
  ls -la /etc/radiant/
  for f in /etc/radiant/*.env; do
    echo \"  --- \$(basename \"\$f\") ---\"
    cut -d= -f1 \"\$f\" | sed \"s/^/    /\"
  done
  if grep -qE \"^(MODAL_|HF_|DATAHIVE_)\" /etc/radiant/api.env; then
    echo \"ERROR: forbidden secret keys found in api.env\" >&2; exit 1
  fi
'"
pass "Least-privilege /etc/radiant/*.env files provisioned"

# ─────────────────────────────────────────────────────────────────────────────
banner "STEP 6/9: Migrate Neon DB, seed campaign, and start systemd services"
# ─────────────────────────────────────────────────────────────────────────────
remote "sudo bash -s" <<REMOTE_BOOT
set -euo pipefail
set -a; source /etc/radiant/admin.env; set +a
cd /opt/radiant
.venv/bin/python -m db.migrate
.venv/bin/python -m storage.bucket
.venv/bin/python -m campaign.seed --manifest campaign/fixtures/${R45_CAMPAIGN_ID}.json
.venv/bin/python -m campaign.set_status ${R45_CAMPAIGN_ID} open || true
systemctl enable --now radiant-api radiant-watcher radiant-worker caddy
systemctl restart radiant-api radiant-watcher radiant-worker caddy
sleep 3
systemctl --no-pager --lines=0 status radiant-api radiant-watcher radiant-worker caddy
echo "--- local API /health ---"
curl -fsS http://127.0.0.1:8000/health; echo
echo "--- local API /v1/info ---"
curl -fsS http://127.0.0.1:8000/v1/info; echo
REMOTE_BOOT

info "Waiting for radiant-watcher.service to sync netuid 706 metagraph into Neon..."
for i in $(seq 1 30); do
  COUNT="$(uv run --extra validator python -c "
from db.connection import connect
with connect('${NEON_READONLY_DATABASE_URL}') as c:
    print(c.execute('SELECT count(*) AS n FROM registered_hotkeys').fetchone()['n'])
" 2>/dev/null || echo 0)"
  info "  registered_hotkeys=${COUNT} (attempt ${i}/30)"
  if [[ "$COUNT" -gt 0 ]]; then
    break
  fi
  sleep 5
  [[ $i -eq 30 ]] && { remote "sudo journalctl -u radiant-watcher -n 40 --no-pager"; fail "watcher did not sync metagraph"; }
done
pass "All systemd services active and watcher synced ${COUNT} registered hotkeys into Neon"

# ─────────────────────────────────────────────────────────────────────────────
banner "STEP 7/9: Run base miner validate ON THE VM with explicit MODAL_TOKEN_*"
# ─────────────────────────────────────────────────────────────────────────────
if [[ -n "$RESUME_SHA" ]]; then
  info "Resuming existing submission ${RESUME_SHA}; skipping Step 7"
  SHA="$RESUME_SHA"
else
  info "Preparing and validating DenseNet base miner ON ${VM_IP} (clean HOME, no ~/.modal.toml, explicit MODAL_TOKEN_*)..."
  VM_MINER_DIR="/tmp/radiant-r45-miner-$$"
  {
    printf 'export MODAL_TOKEN_ID=%q\n' "$MODAL_TOKEN_ID"
    printf 'export MODAL_TOKEN_SECRET=%q\n' "$MODAL_TOKEN_SECRET"
    printf 'export RADIANT_MODAL_ENVIRONMENT=%q\n' "${RADIANT_MODAL_ENVIRONMENT:-}"
    cat <<REMOTE_VALIDATE
set -euo pipefail
WORK="${VM_MINER_DIR}"
rm -rf "\$WORK" && mkdir -p "\$WORK/home"
cp -r /opt/radiant/radiant_sdk/reference_miner "\$WORK/miner"
cp "\$WORK/miner/.env.template" "\$WORK/miner/.env"
cat > "\$WORK/miner/miner.env" <<MEOF
RADIANT_API_URL=http://127.0.0.1:8000
RADIANT_NETWORK=test
RADIANT_NETUID=706
MEOF
# Clean HOME ensures no ~/.modal.toml exists; auth MUST come from MODAL_TOKEN_ID/SECRET.
export HOME="\$WORK/home"
unset MODAL_PROFILE || true
cd "\$WORK/miner"
echo "[vm] running radiant-sdk prepare..."
/opt/radiant/.venv/bin/radiant-sdk prepare . --out build
echo "[vm] running radiant-sdk validate (real Modal T4 via MODAL_TOKEN_*)..."
/opt/radiant/.venv/bin/radiant-sdk validate build/solution.zip --campaign "${R45_CAMPAIGN_ID}"
echo "[vm] receipt contents:"
cat build/receipt.json; echo
REMOTE_VALIDATE
  } | remote "bash -s"

  mkdir -p "${WORKDIR}/miner/build"
  scp "${SSH_OPTS[@]}" \
    "${R45_VM_USER}@${VM_IP}:${VM_MINER_DIR}/miner/build/solution.zip" \
    "${R45_VM_USER}@${VM_IP}:${VM_MINER_DIR}/miner/build/receipt.json" \
    "${WORKDIR}/miner/build/"
  remote "rm -rf '${VM_MINER_DIR}'"
  pass "Base miner validated on Linux VM via MODAL_TOKEN_*; zip + receipt fetched locally"
fi

if [[ "$SKIP_SUBMIT" -eq 1 ]]; then
  banner "DONE (--skip-submit): Neon + Hippius CVM + systemd + VM base-miner validate passed"
  exit 0
fi

# ─────────────────────────────────────────────────────────────────────────────
banner "STEP 8/9: Submit validated base miner -> watcher -> worker -> queued + pin"
# ─────────────────────────────────────────────────────────────────────────────
if [[ "$R45_API_SITE" == :* ]]; then
  LOCAL_PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')"
  info "R45_API_SITE=${R45_API_SITE} (no TLS domain); opening SSH tunnel 127.0.0.1:${LOCAL_PORT} -> ${VM_IP}:8000"
  ssh "${SSH_OPTS[@]}" -N -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:8000" "${R45_VM_USER}@${VM_IP}" &
  TUNNEL_PID=$!
  sleep 2
  API_URL="http://127.0.0.1:${LOCAL_PORT}"
else
  API_URL="https://${R45_API_SITE}"
  info "Testing public Caddy HTTPS endpoint ${API_URL}/health..."
  curl -fsS "${API_URL}/health"; echo
fi

if [[ -z "$RESUME_SHA" ]]; then
  info "Submitting VM-validated zip via ${API_URL} (wallet=${R45_MINER_WALLET}, hotkey=${R45_MINER_HOTKEY})..."
  info "(If your hotkey is not fee-exempt, btcli will prompt once for the coldkey password to pay the testnet fee.)"
  SUBMIT_OUT="${WORKDIR}/submit.json"
  uv run --extra sdk --extra chain radiant-sdk submit "${WORKDIR}/miner/build/solution.zip" \
    --campaign "${R45_CAMPAIGN_ID}" \
    --api-url "${API_URL}" \
    --network test \
    --netuid 706 \
    --wallet-name "${R45_MINER_WALLET}" \
    --wallet-hotkey "${R45_MINER_HOTKEY}" \
    --yes | tee "$SUBMIT_OUT"
  SHA="$(python3 -c 'import json,sys; t=open(sys.argv[1]).read(); print(json.loads(t[t.index("{"):t.rindex("}")+1])["sha256"])' "$SUBMIT_OUT")"
  pass "Committed ${SHA} on testnet 706"
fi

info "Polling ${API_URL}/v1/submissions/${SHA} through watcher -> worker -> queued..."
FINAL_JSON="${WORKDIR}/submission.json"
LAST_STATE=""
for i in $(seq 1 90); do
  if curl -fsS "${API_URL}/v1/submissions/${SHA}" > "$FINAL_JSON" 2>/dev/null; then
    STATE="$(python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
subs = d.get("submissions") or []
rejs = d.get("rejections") or []
if subs:
    print(subs[0].get("state", ""))
elif rejs:
    print("intake_rejected:" + rejs[0].get("reason", "unknown"))
' "$FINAL_JSON")"
    if [[ -n "$STATE" && "$STATE" != "$LAST_STATE" ]]; then
      info "  state=${STATE}"
      LAST_STATE="$STATE"
    fi
    case "$STATE" in
      queued)
        break
        ;;
      rejected|rejected_duplicate|disqualified|intake_rejected:*)
        cat "$FINAL_JSON"; echo
        remote "sudo journalctl -u radiant-watcher -u radiant-worker -n 60 --no-pager"
        fail "Submission entered terminal failure state: ${STATE}"
        ;;
    esac
  fi
  sleep 10
  [[ $i -eq 90 ]] && { remote "sudo journalctl -u radiant-watcher -u radiant-worker -n 80 --no-pager"; fail "Timed out waiting for submission ${SHA} to reach queued (last state=${LAST_STATE:-none})"; }
done

cat "$FINAL_JSON"; echo
SUB_ID="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["submissions"][0]["submission_id"])' "$FINAL_JSON")"
API_PIN_REPO="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["submissions"][0].get("pin_repo") or "")' "$FINAL_JSON")"
[[ -z "$API_PIN_REPO" ]] || fail "Public API leaked unrevealed pin_repo: ${API_PIN_REPO!r}"
PIN_REPO="$(uv run --extra validator python -c '
import sys
from db.connection import connect
with connect(sys.argv[1]) as c:
    r = c.execute("SELECT pin_repo FROM submissions WHERE id = %s", (int(sys.argv[2]),)).fetchone()
    print((r["pin_repo"] or "") if r else "")
' "${NEON_READONLY_DATABASE_URL}" "${SUB_ID}")"
[[ "$PIN_REPO" == "${HF_PIN_ORG}/rad-${R45_CAMPAIGN_ID}-"* ]] || fail "Unexpected pin_repo in DB: ${PIN_REPO!r}"
pass "Submission ${SHA} (id=${SUB_ID}) reached state=queued with private pin ${PIN_REPO} (withheld from public API)"

info "Checking build & qualification logs via GET /v1/submissions/${SHA}/logs..."
LOGS_JSON="${WORKDIR}/logs.json"
curl -fsS "${API_URL}/v1/submissions/${SHA}/logs" > "$LOGS_JSON"
python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
by_kind = {item["kind"]: item["body"] for item in d.get("logs", [])}
assert "build" in by_kind and "qualification" in by_kind, f"missing log kinds: {list(by_kind)}"
b = by_kind["build"]
q = by_kind["qualification"]
assert len(b) > 0, "build log is empty"
print(f"  build_log={len(b)} chars, qualification_log={len(q)} chars")
' "$LOGS_JSON"
pass "Build and qualification logs served by API"

OBJECT_KEY="$(uv run --extra validator python -c '
import sys
from db.connection import connect
with connect(sys.argv[1]) as c:
    r = c.execute("SELECT COALESCE(stripped_object_key, object_key) AS k FROM submissions WHERE id = %s", (int(sys.argv[2]),)).fetchone()
    print(r["k"] if r else "")
' "${NEON_READONLY_DATABASE_URL}" "${SUB_ID}")"
[[ -n "$OBJECT_KEY" ]] || fail "Could not read object_key for submission ${SUB_ID} from Neon"

info "Checking stored zip in Hippius S3 (${OBJECT_KEY}) has .env stripped..."
RADIANT_S3_PREFIX="${R45_S3_PREFIX}" uv run --extra validator python -c '
import io, sys, zipfile
import config
from storage import s3
key = sys.argv[1]
data = s3.fetch_bounded(config.settings(), key, 20 * 1024 * 1024)
names = zipfile.ZipFile(io.BytesIO(data)).namelist()
assert ".env" not in names and not any(n.endswith("/.env") for n in names), f".env still present in {key}: {names}"
print(f"  verified {key} ({len(data)} bytes, {len(names)} files, no .env)")
' "$OBJECT_KEY"
pass "Stored zip in Hippius S3 verified stripped of .env"

info "Checking /var/lib/radiant/scratch on VM has no leftover .env files..."
remote "sudo bash -c '
  LEFTOVER=\$(find /var/lib/radiant/scratch -name .env 2>/dev/null || true)
  if [[ -n \"\$LEFTOVER\" ]]; then
    echo \"ERROR: leftover .env in scratch: \$LEFTOVER\" >&2; exit 1
  fi
  ls -la /var/lib/radiant/scratch
'"
pass "VM scratch directory clean"

# ─────────────────────────────────────────────────────────────────────────────
banner "STEP 9/9: Summary & optional pin cleanup"
# ─────────────────────────────────────────────────────────────────────────────
if [[ "$R45_KEEP_PIN" == "0" ]]; then
  info "Cleaning up test HF pin ${PIN_REPO} (set R45_KEEP_PIN=1 to keep)..."
  uv run --extra sdk python -c '
import os, sys
from huggingface_hub import HfApi
HfApi(token=os.environ["HF_PIN_TOKEN"]).delete_repo(sys.argv[1], repo_type="model")
print("  deleted", sys.argv[1])
' "$PIN_REPO"
else
  info "Keeping test HF pin ${PIN_REPO} (R45_KEEP_PIN=1)"
fi

pass "R4.5 EXIT GATE PASSED"
info "  VM:           ${VM_IP} (vm_id=${VM_ID:-non-hippius})"
info "  Neon branch:  ${NEON_BRANCH:-r45-testnet} (project=${NEON_PROJECT_ID})"
info "  Submission:   ${SHA} -> queued"
info "  HF pin:       ${PIN_REPO} (kept=${R45_KEEP_PIN})"
