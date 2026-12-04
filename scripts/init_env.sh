#!/usr/bin/env bash
# Create .env from .env.example with fresh random passwords. Never overwrites.
#   scripts/init_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -e .env ]]; then echo ".env already exists; edit it by hand"; exit 1; fi
rand() {
  local val
  val="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"
  [[ -n "$val" ]] || { echo "error: failed to generate random secret" >&2; return 1; }
  printf '%s\n' "$val"
}
rand32() {
  local val
  val="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
  [[ -n "$val" ]] || { echo "error: failed to generate random secret" >&2; return 1; }
  printf '%s\n' "$val"
}
pg_pw="$(rand)"
ro_pw="$(rand)"
api_pw="$(rand)"
watcher_pw="$(rand)"
worker_pw="$(rand)"
round_worker_pw="$(rand)"
weights_pw="$(rand)"
audit_hmac="$(rand32)"
shuffle_secret="$(rand32)"
minio_pw="$(rand)"
umask 077
sed -e "s|^POSTGRES_PASSWORD=$|POSTGRES_PASSWORD=${pg_pw}|" \
    -e "s|^RADIANT_DB_READONLY_PASSWORD=$|RADIANT_DB_READONLY_PASSWORD=${ro_pw}|" \
    -e "s|^RADIANT_DB_API_PASSWORD=$|RADIANT_DB_API_PASSWORD=${api_pw}|" \
    -e "s|^RADIANT_DB_WATCHER_PASSWORD=$|RADIANT_DB_WATCHER_PASSWORD=${watcher_pw}|" \
    -e "s|^RADIANT_DB_WORKER_PASSWORD=$|RADIANT_DB_WORKER_PASSWORD=${worker_pw}|" \
    -e "s|^RADIANT_DB_ROUND_WORKER_PASSWORD=$|RADIANT_DB_ROUND_WORKER_PASSWORD=${round_worker_pw}|" \
    -e "s|^RADIANT_DB_WEIGHTS_PASSWORD=$|RADIANT_DB_WEIGHTS_PASSWORD=${weights_pw}|" \
    -e "s|^RADIANT_AUDIT_HMAC_SECRET=$|RADIANT_AUDIT_HMAC_SECRET=${audit_hmac}|" \
    -e "s|^RADIANT_SHUFFLE_SECRET=$|RADIANT_SHUFFLE_SECRET=${shuffle_secret}|" \
    -e "s|^MINIO_ROOT_PASSWORD=$|MINIO_ROOT_PASSWORD=${minio_pw}|" .env.example > .env
chmod 600 .env
echo "wrote .env with generated database, round HMAC/shuffle, and MinIO secrets (mode 600)."
echo "Still to fill in yourself: storage keys if not using MinIO, RADIANT_FEE_RECIPIENT, RADIANT_BURN_UID (owner validator UID), Modal, HF, and DataHive keys."
