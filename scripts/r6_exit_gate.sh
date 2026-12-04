#!/usr/bin/env bash
# R6 Exit Gate: 5-challenger round on live Demo API + v1 stand-in + real Neon (or Docker) Postgres
# + real ephemeral Modal Volume + real offline Modal T4 sandbox (external timing, evidence reproduction,
# crash-as-wrong, leader/challenger infra-failure rules, /feedback, and MAX_ROUNDS_PER_24H=3 cap).
#
# Usage:
#   scripts/r6_exit_gate.sh            # uses Neon r45-testnet if .env.r45 has NEON_API_KEY, else Docker PG
#   scripts/r6_exit_gate.sh --docker   # force throwaway local Docker Postgres 17
set -euo pipefail
cd "$(dirname "$0")/.."

USE_DOCKER=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --docker) USE_DOCKER=1; shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

WORKDIR="$(mktemp -d -t radiant-r6gate.XXXXXX)"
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

if [[ "$USE_DOCKER" -eq 0 && -n "${NEON_API_KEY:-}" && -n "${NEON_PROJECT_ID:-}" ]]; then
  echo "[r6_exit_gate] Using Neon Postgres (${NEON_PROJECT_ID} / branch=${NEON_BRANCH:-r45-testnet})"
  NEON_ENV="${WORKDIR}/neon.env"
  uv run --extra validator python -m scripts.check_neon \
    --project-id "${NEON_PROJECT_ID}" \
    --branch "${NEON_BRANCH:-r45-testnet}" \
    --database "${NEON_DATABASE:-neondb}" \
    --owner-role "${NEON_OWNER_ROLE:-neondb_owner}" \
    --ensure-branch \
    --ensure-roles \
    --export-env-file "${NEON_ENV}"
  set -a; source "${NEON_ENV}"; set +a
  export RADIANT_DATABASE_URL="${NEON_OWNER_DIRECT_URL}"
else
  echo "[r6_exit_gate] Using throwaway local Docker Postgres 17"
  PG_CONTAINER="radiant-r6gate-pg-$$"
  PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')"
  docker run -d --rm --name "$PG_CONTAINER" -e POSTGRES_PASSWORD=gate -p "127.0.0.1:${PORT}:5432" postgres:17.12-alpine >/dev/null
  for i in $(seq 1 40); do docker exec "$PG_CONTAINER" pg_isready -U postgres >/dev/null 2>&1 && break; sleep 0.5; done
  sleep 1
  unset NEON_OWNER_DIRECT_URL NEON_OWNER_POOLED_URL NEON_WEIGHTS_DATABASE_URL NEON_WORKER_DATABASE_URL NEON_API_DATABASE_URL NEON_WATCHER_DATABASE_URL NEON_ROUND_WORKER_DATABASE_URL NEON_READONLY_DATABASE_URL
  export RADIANT_DATABASE_URL="postgresql://postgres:gate@127.0.0.1:${PORT}/postgres"
  export RADIANT_DB_READONLY_PASSWORD=gate-ro
  uv run --extra validator python -m db.migrate
fi

uv run --extra validator --extra sdk python -m scripts.r6_gate
echo "R6 exit gate passed."
