#!/usr/bin/env bash
# R8.1 Exit Gate: live DataHive staging cutover (DATAHIVE_API_MODE=spec) +
# R0 DataHive probe + Campaign Draw UAC (balanced-v2) + full 100-study stratified
# round on ephemeral Modal Volume v2 & offline Modal GPU sandbox + /usage breach audit
# + staging POST /reset cleanup.
#
# Usage:
#   scripts/r8_1_exit_gate.sh [r8_1_gate.py flags...]
#   scripts/r8_1_exit_gate.sh --docker [r8_1_gate.py flags...]
set -euo pipefail
cd "$(dirname "$0")/.."

USE_DOCKER=0
PASS_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --docker) USE_DOCKER=1; shift ;;
    *) PASS_ARGS+=("$1"); shift ;;
  esac
done

WORKDIR="$(mktemp -d -t radiant-r81gate.XXXXXX)"
chmod 0700 "$WORKDIR"
PG_CONTAINER=""
cleanup() {
  local rc=$?
  if [[ -n "$PG_CONTAINER" ]]; then
    docker rm -f "$PG_CONTAINER" >/dev/null 2>&1 || true
  fi
  rm -rf "$WORKDIR"
  exit "$rc"
}
trap cleanup EXIT

set -a
[[ -f .env ]] && source .env
[[ -f .env.r45 ]] && source .env.r45
set +a

if [[ "$USE_DOCKER" -eq 1 ]]; then
  echo "[r8_1_exit_gate] Using throwaway local Docker Postgres 17"
  PG_CONTAINER="radiant-r81gate-pg-$$"
  PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')"
  docker run -d --rm --name "$PG_CONTAINER" -e POSTGRES_PASSWORD=gate -p "127.0.0.1:${PORT}:5432" postgres:17.12-alpine >/dev/null
  for _ in $(seq 1 40); do docker exec "$PG_CONTAINER" pg_isready -U postgres >/dev/null 2>&1 && break; sleep 0.5; done
  sleep 1
  export RADIANT_DATABASE_URL="postgresql://postgres:gate@127.0.0.1:${PORT}/postgres"
  export RADIANT_DB_READONLY_PASSWORD="${RADIANT_DB_READONLY_PASSWORD:-gate-ro}"
  uv run --extra validator python -m db.migrate
  PASS_ARGS=(--use-current-db "${PASS_ARGS[@]}")
elif [[ -z "${RADIANT_DATABASE_URL:-}" && -n "${NEON_API_KEY:-}" && -n "${NEON_PROJECT_ID:-}" ]]; then
  echo "[r8_1_exit_gate] Using Neon Postgres (${NEON_PROJECT_ID} / branch=${NEON_BRANCH:-r45-testnet})"
  NEON_ENV="${WORKDIR}/neon.env"
  uv run --extra validator python -m scripts.check_neon \
    --project-id "${NEON_PROJECT_ID}" \
    --branch "${NEON_BRANCH:-r45-testnet}" \
    --database "${NEON_DATABASE:-neondb}" \
    --owner-role "${NEON_OWNER_ROLE:-neondb_owner}" \
    --ensure-branch \
    --export-env-file "${NEON_ENV}"
  set -a; source "${NEON_ENV}"; set +a
  export RADIANT_DATABASE_URL="${NEON_OWNER_DIRECT_URL}"
fi

uv run --extra validator --extra sdk --extra r0 python -m scripts.r8_1_gate "${PASS_ARGS[@]}"
echo "R8.1 exit gate passed."
