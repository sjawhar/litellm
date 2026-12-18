#!/usr/bin/env bash
# leg.sh TREE LABEL: the QA proxy from TREE (AGENTS.md's command, two workers, the shared Redis), its controls, and
# every case in cases.py. Needs PROVIDER_API_BASE, PROVIDER_API_KEY, REDIS_NAME and CONFIG in the environment.
set -euo pipefail
tree=$1 label=$2
here=$(cd "$(dirname "$0")" && pwd)
py=$AFTER_TREE/.venv/bin/python
work=$here/legs/$label
mkdir -p "$work"
: "${PROVIDER_API_BASE:?}" "${PROVIDER_API_KEY:?}" "${REDIS_NAME:?}" "${CONFIG:?}"
LITELLM_MASTER_KEY=sk-$(openssl rand -hex 16)
export LITELLM_MASTER_KEY LITELLM_LOCAL_MODEL_COST_MAP=True PYTHONPATH=$tree PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
port=$("$py" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
unit=haiku-proof-proxy-$label-$$
admin() { printf 'Authorization: Bearer %s\n' "$LITELLM_MASTER_KEY" | curl -sS -m 30 -H @- "http://127.0.0.1:$port$1"; }

echo "== leg $label: tree $tree"
docker exec "$REDIS_NAME" redis-cli FLUSHALL
(cd "$tree" && exec systemd-run --user --scope -q -p MemoryMax=16G --unit="$unit" -- bash -c \
	'"$0" litellm/proxy/proxy_cli.py --config "$1" --num_workers 2 --detailed_debug --reload --use_v2_migration_resolver --host 127.0.0.1 --port "$2" 2>&1 | tee "$3" > /dev/null' \
	"$py" "$CONFIG" "$port" "$work/litellm.log") &
trap 'systemctl --user stop "$unit.scope" 2> /dev/null || true' EXIT
ready=no
for _ in $(seq 600); do
	curl -sf -m 5 -o /dev/null "http://127.0.0.1:$port/health/liveliness" && ready=yes && break
	sleep 1
done
date -u +%FT%TZ
echo "proxy ready: $ready (unit $unit.scope, port $port)"
[[ $ready == yes ]] || exit 1

echo "-- cost map the proxy loaded (/model/cost_map/source)"
admin /model/cost_map/source | jq -c '{source, is_env_forced, source_revision, model_count}'
echo "-- the two Haiku 4.5 deployments as the proxy prices them (/model/info)"
admin /model/info | jq -c '.data[] | {model_name, search_context_cost_per_query: .model_info.search_context_cost_per_query, input_cost_per_token: .model_info.input_cost_per_token, output_cost_per_token: .model_info.output_cost_per_token}'
echo "-- coordination Redis source (/coordination_redis/settings)"
admin /coordination_redis/settings | jq -c '{source}'
echo "-- the two worker processes: worker_pid of 40 calls to /debug/memory/summary, each its own connection"
for _ in $(seq 40); do admin /debug/memory/summary | jq -r '.worker_pid'; done | sort | uniq -c
echo "-- processes in $unit.scope"
cgroup=$(systemctl --user show -p ControlGroup --value "$unit.scope")
while read -r pid; do
	printf '%s %s\n' "$pid" "$(tr '\0' ' ' < "/proc/$pid/cmdline" | cut -c1-150)"
done < "/sys/fs/cgroup$cgroup/cgroup.procs"
echo "-- log lines saying the workers or reload were turned off (expect 0)"
grep -c -e 'only a single worker reloads' -e '"workers" flag is ignored' "$work/litellm.log" || true

echo "-- cases"
PROOF_BASE="http://127.0.0.1:$port" PROOF_KEY=$LITELLM_MASTER_KEY systemd-run --user --scope -q -p MemoryMax=16G -- \
	"$py" "$here/cases.py" proxy "$work"

echo "-- Redis after the cases: connected clients, keys"
docker exec "$REDIS_NAME" redis-cli INFO clients | tr -d '\r' | grep -E '^connected_clients'
docker exec "$REDIS_NAME" redis-cli DBSIZE
docker exec "$REDIS_NAME" redis-cli --scan | sed -E 's/[0-9a-f]{16,}/<id>/g' | sort | uniq -c | sort -rn | head -20
date -u +%FT%TZ
