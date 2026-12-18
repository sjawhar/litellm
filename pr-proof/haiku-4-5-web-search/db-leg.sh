#!/usr/bin/env bash
# db-leg.sh TREE LABEL: the QA proxy from TREE with a Postgres database (litellm_LABEL), the two workers and the shared
# Redis, its controls, the previous_response_id conversation, and the Admin UI screenshots. Needs PROVIDER_API_BASE,
# PROVIDER_API_KEY, REDIS_NAME, PG_NAME, PG_PORT, PG_PASSWORD, CONFIG and PROOF_BROWSER in the environment, and the
# placeholder deployments' AZURE_AI_API_BASE, AZURE_AI_API_KEY, CLAUDE_PLATFORM_API_KEY and CLAUDE_PLATFORM_WORKSPACE_ID,
# set to any non-secret values: nothing calls those deployments.
set -euo pipefail
tree=$1 label=$2
here=$(cd "$(dirname "$0")" && pwd)
py=$AFTER_TREE/.venv/bin/python
work=$here/${RUN_DIR:-db-legs}/$label
mkdir -p "$work"
: "${PROVIDER_API_BASE:?}" "${PROVIDER_API_KEY:?}" "${REDIS_NAME:?}" "${PG_NAME:?}" "${PG_PORT:?}" "${PG_PASSWORD:?}" "${CONFIG:?}"
LITELLM_MASTER_KEY=sk-$(openssl rand -hex 16)
DATABASE_URL="postgresql://postgres:$PG_PASSWORD@127.0.0.1:$PG_PORT/litellm_$label"
LITELLM_UI_PATH=$here/ui-$label
rm -rf "$LITELLM_UI_PATH" && cp -r "$here/ui-build/litellm/ui/litellm-dashboard/out" "$LITELLM_UI_PATH"
: "${AZURE_AI_API_BASE:?}" "${AZURE_AI_API_KEY:?}" "${CLAUDE_PLATFORM_API_KEY:?}" "${CLAUDE_PLATFORM_WORKSPACE_ID:?}"
export LITELLM_MASTER_KEY DATABASE_URL LITELLM_UI_PATH AZURE_AI_API_BASE AZURE_AI_API_KEY CLAUDE_PLATFORM_API_KEY \
	CLAUDE_PLATFORM_WORKSPACE_ID LITELLM_LOCAL_MODEL_COST_MAP=True PYTHONPATH=$tree PYTHONDONTWRITEBYTECODE=1 \
	PYTHONUNBUFFERED=1 PATH=$AFTER_TREE/.venv/bin:$PATH
port=$("$py" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
unit=haiku-db-proxy-$label-$$
admin() { printf 'Authorization: Bearer %s\n' "$LITELLM_MASTER_KEY" | curl -sS -m 30 -H @- "http://127.0.0.1:$port$1"; }
scope_pids() {
	local cgroup
	cgroup=$(systemctl --user show -p ControlGroup --value "$unit.scope" 2> /dev/null) || return 0
	[[ -n $cgroup && -r /sys/fs/cgroup$cgroup/cgroup.procs ]] && cat "/sys/fs/cgroup$cgroup/cgroup.procs"
	return 0
}
stop_proxy() {
	local pids
	pids=$(scope_pids | tr '\n' ' ')
	if [[ -n ${pids// /} ]]; then
		echo "stopping proxy pids: $pids"
		# shellcheck disable=SC2086
		kill $pids 2> /dev/null || true
		for _ in $(seq 30); do [[ -z $(scope_pids) ]] && break; sleep 1; done
	fi
	systemctl --user stop "$unit.scope" 2> /dev/null || true
}

echo "== db leg $label: tree $tree, database litellm_$label"
docker exec "$REDIS_NAME" redis-cli FLUSHALL
(cd "$tree" && exec systemd-run --user --scope -q -p MemoryMax=16G --unit="$unit" -- bash -c \
	'"$0" litellm/proxy/proxy_cli.py --config "$1" --num_workers 2 --detailed_debug --reload --use_v2_migration_resolver --host 127.0.0.1 --port "$2" 2>&1 | tee "$3" > /dev/null' \
	"$py" "$CONFIG" "$port" "$work/litellm.log") &
trap stop_proxy EXIT
ready=no
for _ in $(seq 900); do
	curl -sf -m 5 -o /dev/null "http://127.0.0.1:$port/health/liveliness" && ready=yes && break
	sleep 1
done
date -u +%FT%TZ
echo "proxy ready: $ready (unit $unit.scope, port $port)"
[[ $ready == yes ]] || exit 1

echo "-- database the proxy connected to (/health/readiness)"
curl -sS -m 30 "http://127.0.0.1:$port/health/readiness" | jq -c '{status, db, cache}'
echo "-- cost map the proxy loaded (/model/cost_map/source)"
admin /model/cost_map/source | jq -c '{source, is_env_forced, source_revision, model_count}'
echo "-- the three deployments as the proxy prices them (/model/info)"
admin /model/info | jq -c '.data[] | {model_name, search_context_cost_per_query: .model_info.search_context_cost_per_query, supports_web_search: .model_info.supports_web_search}'
echo "-- the three model groups as the UI reads them (/model_group/info)"
admin /model_group/info | jq -c '.data[] | {model_group, supports_web_search, supports_reasoning, supports_background_chat}'
echo "-- coordination Redis source (/coordination_redis/settings)"
admin /coordination_redis/settings | jq -c '{source}'
echo "-- the two worker processes: worker_pid of 40 calls to /debug/memory/summary, each its own connection"
for _ in $(seq 40); do admin /debug/memory/summary | jq -r '.worker_pid'; done | sort | uniq -c
echo "-- log lines saying the workers or reload were turned off (expect 0)"
grep -c -e 'only a single worker reloads' -e '"workers" flag is ignored' "$work/litellm.log" || true

echo "-- previous_response_id conversation (20 s between turns, so each turn's spend log row is written first), MAX_STRING_LENGTH_PROMPT_IN_DB=${MAX_STRING_LENGTH_PROMPT_IN_DB:-unset (2048)}"
PROOF_BASE="http://127.0.0.1:$port" PROOF_KEY=$LITELLM_MASTER_KEY PREVID_PAUSE=20 \
	systemd-run --user --scope -q -p MemoryMax=16G -- "$py" "$here/cases.py" previd "$work"
echo "-- spend log rows in litellm_$label after the conversation: call type, model, status, spend, prompt stored, stored response truncated"
docker exec "$PG_NAME" psql -U postgres -d "litellm_$label" -At -c \
	"select call_type, model, status, round(spend::numeric, 8), (proxy_server_request::text <> '{}'), (response::text like '%litellm_truncated%') from \"LiteLLM_SpendLogs\" order by \"startTime\""

echo "-- Admin UI screenshots"
PROOF_KEY=$LITELLM_MASTER_KEY systemd-run --user --scope -q -p MemoryMax=16G -- \
	"$here/pw-venv/bin/python" "$here/shots.py" "http://127.0.0.1:$port" "$work/shots" "$label" ||
	echo "SCREENSHOTS FAILED: exit $?"
date -u +%FT%TZ
