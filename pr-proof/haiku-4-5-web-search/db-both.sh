#!/usr/bin/env bash
# db-both.sh: the cases that need a database, on the before tree (591f6a70) and the after tree (4e2e2a0e product files):
# the previous_response_id conversation and the Admin UI screenshots. One Redis and one Postgres (a database per leg),
# both removed by name on exit, and one relay. The upstream token and the Postgres password stay in the environment.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ws=$AFTER_TREE
before=$BEFORE_TREE
relay=$here/relay.py
gateway=$UPSTREAM_URL
py=$ws/.venv/bin/python
free_port() { "$py" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
REDIS_NAME=haiku-db-redis-$$
PG_NAME=haiku-db-pg-$$
relay_unit=haiku-db-relay-$$
cleanup() {
	systemctl --user stop "$relay_unit.scope" 2> /dev/null || true
	docker rm -f "$REDIS_NAME" "$PG_NAME" > /dev/null 2>&1 || true
	echo "cleanup: stopped $relay_unit.scope, removed $REDIS_NAME and $PG_NAME"
}
trap cleanup EXIT
date -u +%FT%TZ

redis_port=$(free_port)
PG_PORT=$(free_port)
PG_PASSWORD=$(openssl rand -hex 16)
export PG_PASSWORD POSTGRES_PASSWORD=$PG_PASSWORD
docker run -d --init --name "$REDIS_NAME" -p "127.0.0.1:$redis_port:6379" redis:7 > /dev/null
docker run -d --init --name "$PG_NAME" -p "127.0.0.1:$PG_PORT:5432" -e POSTGRES_PASSWORD postgres:16 > /dev/null
for _ in $(seq 120); do docker exec "$PG_NAME" pg_isready -U postgres -h 127.0.0.1 > /dev/null 2>&1 && break; sleep 1; done
for leg in before after; do docker exec "$PG_NAME" createdb -U postgres "litellm_$leg"; done
echo "redis: $REDIS_NAME on 127.0.0.1:$redis_port: $(docker exec "$REDIS_NAME" redis-server --version | cut -d' ' -f1-3)"
echo "postgres: $PG_NAME on 127.0.0.1:$PG_PORT: $(docker exec "$PG_NAME" postgres --version), databases: $(docker exec "$PG_NAME" psql -U postgres -At -c "select string_agg(datname, ',') from pg_database where datname like 'litellm_%'")"
mkdir -p "$here/config-db"
CONFIG=$here/config-db/proxy_config.yaml
cat > "$CONFIG" << EOF
model_list:
  - model_name: claude-haiku-4-5
    litellm_params:
      model: anthropic/claude-haiku-4-5
      api_base: os.environ/PROVIDER_API_BASE
      api_key: os.environ/PROVIDER_API_KEY
  - model_name: azure_ai/claude-haiku-4-5
    litellm_params:
      model: azure_ai/claude-haiku-4-5
      api_base: os.environ/AZURE_AI_API_BASE
      api_key: os.environ/AZURE_AI_API_KEY
  - model_name: bedrock/claude_platform/claude-haiku-4-5
    litellm_params:
      model: bedrock/claude_platform/claude-haiku-4-5
      aws_region_name: us-east-1
      api_key: os.environ/CLAUDE_PLATFORM_API_KEY
      workspace_id: os.environ/CLAUDE_PLATFORM_WORKSPACE_ID

router_settings:
  redis_host: 127.0.0.1
  redis_port: $redis_port

general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
  store_prompts_in_spend_logs: true
  coordination_redis:
    host: 127.0.0.1
    port: $redis_port

litellm_settings:
  drop_params: True
  include_cost_in_streaming_usage: true
  responses:
    background_mode:
      polling_via_cache: "all"
EOF

relay_port=$(free_port)
systemd-run --user --scope -q -p MemoryMax=16G --unit="$relay_unit" -- "$py" "$relay" "$relay_port" "$gateway" > "$here/relay-db.log" 2>&1 &
PROVIDER_API_BASE="http://127.0.0.1:$relay_port"
PROVIDER_API_KEY=$UPSTREAM_TOKEN
PROOF_BROWSER=${PROOF_BROWSER:?}
export PROVIDER_API_BASE PROVIDER_API_KEY REDIS_NAME PG_NAME PG_PORT CONFIG PROOF_BROWSER
for _ in $(seq 30); do curl -s -m 2 -o /dev/null "$PROVIDER_API_BASE/health/liveliness" && break; sleep 1; done
echo "relay: $relay_unit.scope on $PROVIDER_API_BASE"

"$here/db-leg.sh" "$before" before
"$here/db-leg.sh" "$ws" after
date -u +%FT%TZ
