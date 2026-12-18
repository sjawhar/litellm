#!/usr/bin/env bash
# both.sh: one Redis, one relay, the relay control, leg.sh on the before tree (591f6a70) and on the workspace
# (4e2e2a0e), then the direct-provider yardstick. The gateway token is minted once into the environment, never printed.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ws=$AFTER_TREE
before=$BEFORE_TREE
relay=$here/relay.py
gateway=$UPSTREAM_URL
py=$ws/.venv/bin/python
free_port() { "$py" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
REDIS_NAME=haiku-proof-redis-$$
relay_unit=haiku-proof-relay-$$
cleanup() {
	systemctl --user stop "$relay_unit.scope" 2> /dev/null || true
	docker rm -f "$REDIS_NAME" > /dev/null 2>&1 || true
}
trap cleanup EXIT
date -u +%FT%TZ

redis_port=$(free_port)
docker run -d --init --name "$REDIS_NAME" -p "127.0.0.1:$redis_port:6379" redis:7 > /dev/null
echo "redis: container $REDIS_NAME on 127.0.0.1:$redis_port: $(docker exec "$REDIS_NAME" redis-server --version | cut -d' ' -f1-3)"
mkdir -p "$here/config"
CONFIG=$here/config/proxy_config.yaml
cat > "$CONFIG" << EOF
model_list:
  - model_name: claude-haiku-4-5
    litellm_params:
      model: anthropic/claude-haiku-4-5
      api_base: os.environ/PROVIDER_API_BASE
      api_key: os.environ/PROVIDER_API_KEY
  - model_name: claude-haiku-4-5-20251001
    litellm_params:
      model: anthropic/claude-haiku-4-5-20251001
      api_base: os.environ/PROVIDER_API_BASE
      api_key: os.environ/PROVIDER_API_KEY

router_settings:
  redis_host: 127.0.0.1
  redis_port: $redis_port

general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
  coordination_redis:
    host: 127.0.0.1
    port: $redis_port

litellm_settings:
  drop_params: True
  include_cost_in_streaming_usage: true
EOF

relay_port=$(free_port)
systemd-run --user --scope -q -p MemoryMax=16G --unit="$relay_unit" -- "$py" "$relay" "$relay_port" "$gateway" > "$here/relay.log" 2>&1 &
PROVIDER_API_BASE="http://127.0.0.1:$relay_port"
PROVIDER_API_KEY=$UPSTREAM_TOKEN
export PROVIDER_API_BASE PROVIDER_API_KEY REDIS_NAME CONFIG
for _ in $(seq 30); do curl -s -m 2 -o /dev/null "$PROVIDER_API_BASE/health/liveliness" && break; sleep 1; done
echo "relay: $relay_unit.scope on $PROVIDER_API_BASE"

echo "== relay control: x-litellm-* response headers on one /v1/messages call, directly to the gateway, then through the relay"
for target in "$gateway" "$PROVIDER_API_BASE"; do
	headers=$(printf 'Authorization: Bearer %s\n' "$PROVIDER_API_KEY" | curl -sS -m 120 -D - -o /dev/null "$target/v1/messages" -H @- \
		-H 'anthropic-version: 2023-06-01' -H 'content-type: application/json' \
		-d '{"model":"claude-haiku-4-5","max_tokens":8,"messages":[{"role":"user","content":"Say ok."}]}' | tr -d '\r')
	status=$(head -1 <<< "$headers")
	cost=$(grep -i -c '^x-litellm-response-cost:' <<< "$headers" || true)
	any=$(grep -i -c '^x-litellm-' <<< "$headers" || true)
	echo "$target: $status, x-litellm-response-cost headers: $cost, all x-litellm-* headers: $any"
done

"$here/leg.sh" "$before" before
"$here/leg.sh" "$ws" after

echo "== direct-provider yardstick: the gateway's /v1/messages in Anthropic's shape"
PROOF_BASE=$gateway PROOF_KEY=$PROVIDER_API_KEY systemd-run --user --scope -q -p MemoryMax=16G -- \
	"$py" "$here/cases.py" direct "$here/legs/direct"
date -u +%FT%TZ
