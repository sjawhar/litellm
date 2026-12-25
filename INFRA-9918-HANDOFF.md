# INFRA-9918 handoff (from SingleAttemptFork, 2026-12-25)

## Where things stand
- Scratch branch `legion/INFRA-9918-r10` on sjawhar/litellm:
  - `eedee4076bf466f7029bc63fa41a718f268eddb1` is the round-10 commit, the redo of the lost 171707e289.
  - One commit on top adds this file; drop it before the branch moves to PR #56.
- PR #56 (`legion/INFRA-9918`, base `stable/1.106.x`) is still at faad148cb9. Main moves it after review.
- Workspace `/work/infra9918`:
  - Sparse, blobless clone at depth 14. Sparse paths: litellm/, tests/unit/, scripts/, .github/, pyproject.toml, ruff*.toml, pyrightconfig.json, AGENTS.md.
  - Local git identity is legion-implementer[bot].
  - The merge base for the gates is `4fa8bf1ff5`, and it is in the fetched history.
- Tools:
  - ruff 0.15.3 at `/work/.tmp/ruffenv/bin/ruff`.
  - Gate comparison script `/work/.tmp/gates.sh`.
  - Mutation-branch builder `/work/.tmp/mutbranches.py`: edit its MUTATIONS dict and its reset sha.
  - Round-10 commit message: `/work/.tmp/msg10.txt`.
- Hard pod rules from Main:
  - No pytest, install, build or basedpyright in this pod; an out-of-memory kill ends every session.
  - Push early and often, with the leak check before each push. Force-push is allowed on the scratch branch only.
  - The pod can be rolled and /work deleted without warning.

## Credentials and commands
- Reads:
  ```
  agent-secrets GITHUB_READ --target sjawhar/litellm -- sh -c 'export GH_TOKEN="$GITHUB_READ"; unset GITHUB_READ; gh ...'
  ```
- Pushes use the same form with `GITHUB_WRITE` (pass `--reason "INFRA-9918: ..."`). git takes the token through a credential helper, so it never lands in the remote URL:
  ```
  git -c credential.helper= -c "credential.helper=!f() { echo username=x-access-token; echo \"password=\$GH_TOKEN\"; }; f" push -q --force origin HEAD:refs/heads/legion/INFRA-9918-r10
  ```
- Leak check before each push. Both must say "no leaks found". `PUBLIC_LEAK_CHECK_GITLEAKS` is only the binary's path.
  ```
  gitleaks git --log-opts="faad148cb9..HEAD" --config "$PRIVATE_NAMES_GITLEAKS_CONFIG" --no-banner --redact
  gitleaks git --log-opts="faad148cb9..HEAD" --no-banner --redact
  ```
- Unit CI: `gh workflow run test-unit.yml -R sjawhar/litellm --ref <branch>`.
  - No inputs, so it runs the whole sharded suite, about 25-40 min plus queueing.
  - Read failures with `gh api repos/sjawhar/litellm/actions/jobs/<id>/logs --allow-escape-sequences | grep '^FAILED'`, after stripping ANSI codes and timestamps. `gh run view --log-failed` printed nothing for me.
- Lint gates:
  - `test-linting.yml` runs only on PRs to main or `litellm_**`, and has no dispatch.
  - Run them locally: `agent-secrets GITHUB_READ ... sh /work/.tmp/gates.sh`. It runs check_type_discipline, check_test_quality and ruff-strict on the changed files, at HEAD and at the base, under `prlimit` 3 GB.
  - Count LIT only for target `litellm`. The tests/ LIT counts aren't gated.
  - A ruff-strict I001 +2 seen in the temp copy is a first-party detection artifact: running in place passes.
- Known failures, not from this work:
  - The faad148 baseline run 51686599434 and run 51686595266 (eedee40) have identical FAILED sets, 11 tests: realtime timeouts (2), openrouter gpt-image metadata (4), claude-sonnet-5.5 backup (1), bedrock get_model_info (4).
  - Both runs still had shards in progress when checked, and `ui-unit` stays queued.
  - Run 51686595266's jwt-and-keys job failed at `actions/checkout` (git exit 128), an infra flake.

## Round-10 design (what eedee40 contains)
- **Fresh SDK client per opted-in request:**
  - `BaseOpenAILLM.single_attempt_async_client` / `single_attempt_sync_client` (`litellm/llms/openai/common_utils.py` ~438-476), used by `OpenAIChatCompletion._get_openai_client` (`openai.py` ~406) and by the text bridge `_request_client` (`openai/completion/handler.py` ~22-32).
  - Azure `get_azure_openai_client` skips the cache under the opt-in, overrides `max_retries` to 0 and uses SingleAttempt* classes (`azure/common_utils.py` ~556-650).
  - Cloudflare: `_init_azure_client_for_cloudflare_ai_gateway` returns `AzureGatewayClient` (frozen dataclass, `azure/common_utils.py:55`) under the opt-in, and `_single_attempt_gateway_client` builds it (~652).
- **Supplied SDK clients refused**: `refuse_supplied_client_under_single_attempt` (`openai/common_utils.py:121`), returning OpenAIError 400.
- **Caller sessions refused**: `refuse_caller_sessions_under_single_attempt` (`http_handler.py:164`), raising BadRequestError 400. Called in both `@client` wrappers (`utils.py:1734`, `:2013`) and in `BaseOpenAILLM._get_async_http_client` / `_get_sync_http_client`.
- **Tests:**
  - `litellm_http_upstream` fixture in `tests/unit/conftest.py`: respx with aiohttp off.
  - `aclient_session` and `client_session` added to `RESET_TO_NONE_GLOBALS`.
  - New tests in test_openai.py, test_azure_common_utils.py, completion/test_handler.py, test_common_request_processing.py and test_utils.py; see the round-10 report.

## Round 11 (Sol on eedee40: CHANGES) and Main's decision
- **P1:** the raw HTTP routes still take a caller's `AsyncHTTPHandler` as `client=` and use the shared cached handlers.
  - The routes: `litellm/llms/custom_httpx/llm_http_handler.py` `async_completion` ~631-641 (Azure AI chat = Kimi) and `async_anthropic_messages_handler` ~2204-2207.
  - `AsyncHTTPHandler.client` has a public setter (`http_handler.py` ~792-795), so a resending session can be installed behind a public handler.
- **P2:** per-request SDK clients have no cleanup owner. Main's decision removes them.
- **Non-blocking:** `tests/unit/llms/openai/test_openai_common_utils.py:96-119` (`test_openai_client_reuse`) patches the SDK class with a MagicMock and swallows exceptions. Use a real client or a typed fake, and assert successful reuse.
- **Main's decision:** a PRIVATE single-attempt cache.
  - Under the opt-in, send only through single-attempt SDK clients and HTTP handlers that litellm builds and keeps in a module-private cache. Use a separate `LLMClientCache` instance (`litellm/caching/llm_caching_handler.py:12`, with TTL, size bound and evicted-client closer; set with `litellm_owned_client=True`).
  - Key on the full client configuration: everything that determines what is sent, including default headers and query.
  - No public litellm function may return or accept these objects.
  - Cover the SDK paths (OpenAI, Azure, text bridge, Cloudflare built from config) and the raw routes. Add a private counterpart of `get_async_httpx_client` / `_get_httpx_client` that builds single-attempt handlers over litellm's own transport. Under aiohttp, reuse the shared aiohttp session (`shared_session`, as `get_async_httpx_client(..., shared_session=...)` does).
  - A caller-supplied `client=` gets a 400 before any send, on every path. Caller sessions stay refused.
  - Remove the per-request construction. Report any per-request client that remains, and who closes it.
  - Without the opt-in, nothing changes.
  - Out of scope: reaching into litellm's private module state, and operator hooks that mutate objects mid-request.

### Implementation notes and open design points
1. **Public getters vs private objects.** Internal handlers call `self._get_openai_client(...)` and `self.get_azure_openai_client(...)`, and `get_azure_openai_client` has a public name. Main's rule says no public function returns the private objects. Suggested shape: under the opt-in, internal call sites ask a private function, e.g. `_single_attempt_sdk_client(config)` in a new private module, and the public getters (`get_openai_client`, `get_azure_openai_client` called from outside) raise or keep today's non-opt-in behaviour. All internal Azure call sites in `azure.py`, `azure/completion/handler.py` and `azure/chat/o_series_handler.py` go through `get_azure_openai_client`, so route the opt-in branch inside it to the private cache. It then returns the private object to its internal caller. Ask Main whether that counts as "a public function returning" it, or rename and wrap.
2. **Handler getter call sites** in `llm_http_handler.py`: 40 calls at lines 635, 915, 965, 1105, 1269, 1323, 1424, 1465, 1545, 1602, 1777, 1843, 1950, 2052, 2205, 2635, 2826, 3018, 3112, …
   - On chat, messages and responses: `async_completion` 635, `completion` 915, `make_sync_call` 965, `make_async_call_stream_helper` 1105, `async_anthropic_messages_handler` 2205, `response_api_handler` 2635, `async_response_api_handler` 2826. Each has `if client is None: get_*_httpx_client(...) else client`. Under the opt-in: supplied client → 400; else the private getter.
   - Also grep `litellm/llms` for other `get_async_httpx_client(` users on these routes, e.g. anthropic chat, azure_ai, and the responses→chat bridge.
3. **Private cache key:**
   - SDK: provider kind, sync/async, base_url, sha256(api_key), organization/project, timeout, workload identity config (idp, service account, token file), Azure api_version / azure_ad_token hash / provider id / deployment, default headers and query, http client settings (ssl config, http2, aiohttp on/off, shared_session id).
   - Handler: provider, ssl_verify, timeout, shared_session id.
4. **Lifecycle:** the private `LLMClientCache` evicts with its closer. Per-request objects should be gone. `AzureGatewayClient` stays as the config object, and its built client goes into the private cache keyed on its params.
5. **Handlers must not be reachable from public getters.** A distinct cache instance and distinct functions do that. The `.client` setter stays public on `AsyncHTTPHandler`, but the private handler instances are never handed out (out-of-scope caveat).

### Tests Main asked for
- P1, through the proxy with `_proxy_chat_sends` in `tests/unit/proxy/test_common_request_processing.py`:
  - A caller-supplied handler whose `.client` is set to a `_ResendingSession`, the class in `tests/unit/llms/openai/test_openai.py`, gets a 400 and 0 sends, for opted-in Azure AI chat and Anthropic messages.
  - A public handler from `get_async_httpx_client`, mutated the same way, isn't used: 1 send through the private one.
  - Without the opt-in, behaviour is as today.
  - Note that `_proxy_chat_sends` currently injects through `client=AsyncHTTPHandler(transport=MockTransport)`, which will now be refused under the opt-in. Opted-in tests must inject at the transport instead: the `litellm_http_upstream` fixture (respx) or a private-cache test seam. Many round 1-10 tests use `client=AsyncHTTPHandler(...)` under `single_attempt(True)` and will need moving, e.g. test_utils.py wrapper tests and test_llm_http_handler.py. Budget for that.
- Private cache:
  - Two opted-in requests with the same config reuse one client: count constructions.
  - A different default header gets a different entry.
  - Eviction closes the client.
- Structural: the opted-in path only reads from the private cache. Assert by construction; add a runtime check only if cheap.
- Fix the MagicMock reuse test.

### Revert checks
- Push one mutation per branch `legion/INFRA-9918-r10-mut-<n>`, at most 6 runs at once. Dispatch test-unit.yml, grep the FAILED lines, cancel the runs once the target result is in, then delete the branches.
- Re-prove the new fixes and any old fix whose code changes: likely all SDK-path ones, since the cache replaces the per-request builders.

### Report format Main wants
- Changes per finding with file:line.
- Tests added and removed.
- CI run ids and results, compared with the baseline's 11 known failures.
- Revert results, and any not run.
- Lint gate results.
- The scratch branch head sha and `git log --oneline -4`.

## Round-11 progress (SingleAttemptR11, stopped at request budget)
Owner answers: public getters keep today's behaviour and never return private objects; opted-in call sites call private entry points. Tests that inject `client=` while opted in move to the `litellm_http_upstream` respx fixture; private-cache test fixture lives in tests/unit/conftest.py.

### Done (in the wip commit directly on eedee40; not yet run in CI, not gated)
- New private module `litellm/llms/_single_attempt_clients.py`: lazily built `LLMClientCache` (`_clients()`), lock-guarded `single_attempt_client(class, config, build)` keyed on class + config (api_key/azure_ad_token/client_secret/azure_password hashed) + HTTP settings (aiohttp off, ipv4, http2, network_mock, ssl, cert, default headers); refuses caller sessions on every lookup. Builders: `single_attempt_async_handler` / `single_attempt_sync_handler` (private handler subclasses whose httpx client class is SingleAttempt*Client), `single_attempt_openai_client` / `single_attempt_async_openai_client`.
- `http_handler.py`: `refuse_supplied_client_under_single_attempt(client)` (BadRequestError 400, moved here from openai/common_utils); `_httpx_client_class` ClassVar on AsyncHTTPHandler/HTTPHandler.
- `openai/common_utils.py`: removed per-request `single_attempt_async_client`/`single_attempt_sync_client` and the OpenAIError refusal.
- `openai.py`: `_get_openai_client` restored to base (no opt-in branch); new private `_request_openai_client` (opt-in: refuse + `_single_attempt_sdk_client` hook) used by all internal call sites + transcriptions + main.py moderation.
- `azure/common_utils.py`: `get_azure_openai_client` back to base behaviour (no gateway/opt-in); `_build_azure_sdk_client` shared builder; private `_request_azure_client` (gateway config → `_single_attempt_gateway_client`; opt-in → refuse + `_single_attempt_azure_client`); all internal azure call sites renamed (fine_tuning `get_openai_client` left public). o-series overrides `_single_attempt_sdk_client` and skips the pre-built client under the opt-in.
- Text bridge uses the private OpenAI builders.
- `llm_http_handler.py`: `_async_httpx_client`/`_httpx_client` dispatchers; refusal + private handlers at completion, async_completion, make_sync_call, acompletion_stream_function (custom stream wrappers get the private handler), make_async_call_stream_helper, anthropic messages (sync+async), responses (sync+async). Anthropic chat handler and azure_ai anthropic handler likewise (module_level_aclient/client replaced under opt-in).
- `utils.py` `@client` wrapper: `refuse_supplied_client_under_single_attempt(kwargs.get("client"))` next to the caller-session refusal, so every path refuses client= with a 400.
- Tests: conftest flushes the private cache per test + `single_attempt_client_cache` fixture; test_openai moved to `_request_openai_client`, BadRequestError refusals, per-request test rewritten as `test_an_opted_in_request_sends_through_litellms_own_client_and_leaves_the_cached_one`; test_utils wrapper/session/responses tests moved to respx, new `test_the_wrapper_refuses_a_supplied_client_only_under_single_attempt`; test_common_request_processing `_proxy_chat_sends` → `_proxy_sends(monkeypatch, upstream, ...)` over respx (per-call host, messages route without router), new `test_an_opted_in_request_refuses_a_supplied_handler_before_any_send` and `test_an_opted_in_request_never_sends_through_a_changed_shared_handler` (Azure AI chat + Anthropic messages).

### Remaining
1. test_azure_common_utils.py round-10 tests still call `get_azure_openai_client` under opt-in / with AzureGatewayClient and expect OpenAIError: move to `_request_azure_client`, BadRequestError; rewrite "fresh client" tests to private-cache reuse.
2. completion/test_handler.py (text bridge) and test_litellm_proxy_chat_transformation.py round-10 edits: check for OpenAIError/single_attempt_sync_client use.
3. New private-cache tests (new file tests/unit/llms/test_single_attempt_clients.py): reuse with one config (count constructions), different default header (LITELLM_USER_AGENT) → different handler, eviction closes (monkeypatch cache.evicted_client_closer with EvictedClientCloser(grace_seconds=60, clock=fake)), opted-in request leaves `litellm.in_memory_llm_clients_cache` without SDK clients.
4. Fix MagicMock `test_openai_client_reuse` (test_openai_common_utils.py:80-130): real clients over respx + counting subclass patched at litellm.llms.openai.openai.OpenAI/AsyncOpenAI, no exception swallowing.
5. Final commit message (round 11), CI run, compare FAILED set with baseline 11, revert-check mutation branches (≤6 at once), gates.sh, leak checks, report.

### Continuation (SingleAttemptR11, second turn)
- Items 1-4 of "Remaining" are done and in the code commit (message /work/.tmp/msg11.txt): azure round-10 tests moved to `_request_azure_client`; new bridge tests in completion/test_handler.py; private-cache tests in tests/unit/llms/custom_httpx/test_single_attempt_clients.py (must sit in a sharded dir, assert-shard-coverage fails otherwise); MagicMock reuse test replaced; embedding-route wrapper refusal tests in test_utils.py; `_httpx_client_class` defaults to None so tests that patch httpx.AsyncClient still see the call.
- Tools: /work/.tmp/reorder.sh (squash a new top commit into the code commit, notes stay on top, leak checks), /work/.tmp/push.sh, /work/.tmp/mutbranches11.py <code-sha> (11 mutations -> local mut11-N), /work/.tmp/mutwave.sh N... (push to legion/INFRA-9918-r10-mut-N + dispatch, run under GITHUB_WRITE), /work/.tmp/fails.sh RUN (FAILED lines, run under GITHUB_READ).
- Gates (gates.sh now only diffs *.py): litellm LIT grew only LIT001 +1 (suppressed with mutable-ok since); TQ none grew; ruff-strict I001 growth is the temp-copy artifact (passes in place).
- CI: head run 51697743652 (97eb322). Wave 1 revert runs on code 2243032: mut-1 51697466718, mut-2 51697485670, mut-3 51697504607, mut-4 51697523376, mut-5 51697542022, mut-6 51697563816. Wave 2 (mut-7..11, built on f0b1f5d) not yet dispatched. Delete all mut branches after.
- Round-11 revert table (mutation -> tests expected to fail): 1 azure-ai chat route uses shared handler -> test_an_opted_in_request_never_sends_through_a_changed_shared_handler[single_attempt-acompletion]; 2 messages route uses shared handler -> same test [single_attempt-anthropic_messages]; 3 wrappers accept a supplied client -> test_the_{async,sync}_wrapper_refuses_a_supplied_handler_a_route_would_send_through[single_attempt]; 4 private cache never reuses -> azure own-client test (`is client`), test_single_attempt_clients reuse tests (file not in wave-1 base: wave-1 mut-4 built on 2243032, before the move); 5 openai entry point public -> test_an_opted_in_request_sends_through_litellms_own_client..., workload-identity single_attempt, refusal tests; 6 azure entry point public -> azure own-client/redirect/refusal tests; 7 cloudflare private client retries -> cloudflare [overloaded-single_attempt]; 8 (round-10 #8, code unchanged) cloudflare handed down as client -> cloudflare single_attempt cases get 400; 9 azure private client keeps retries -> azure own-client test (3 sends); 10 bridge uses ordinary client -> test_opted_in_text_completions_share_litellms_own_client; 11 bridge accepts supplied client -> test_the_text_bridge_refuses_a_supplied_client_only_under_single_attempt[single_attempt].
- Orchestrator /work/.tmp/orchestrate.sh (bg, logs /work/.tmp/wave2.txt and /work/.tmp/wave1-mut.txt): waits for wave 1, cancels it, dispatches wave 2 (7-11 on f0b1f5d), waits, cancels, deletes all mut branches (/work/.tmp/delmut.sh). If it died, rerun its steps by hand. Head run results land in /work/.tmp/wave1.txt (bg watcher) or via fails.sh 51697743652.
- Head run so far: endpoints shard failed only on the known realtime timeout (test_voice_transcript_blocked_by_guardrail). CI was saturated (7 runs, most shards queued) when I stopped.

### Round-11 final (SingleAttemptR11, third turn)
- Third turn (01:40Z): code commit 2dd598b (adds `_single_attempt_clients.py` to test_internal_context's in-memory exemption list, which test_every_redis_producer_declares_a_key_family needs). Head run 51703318810 (9e4ed79). Proven so far: mut-1 (51697466718), mut-3 on 2243032 which already has the embedding wrapper tests (51697504607), mut-4 on 2243032 via the azure reuse test (51697523376), mut-5 (51697542022), mut-6 (51697563816). Running: mut-2 51697485670 (2243032); mut-4 rebuilt on 7129b92 51702975316, mut-7 51702994603, mut-8 51703013100, mut-9 51703031512, mut-10 51703050855; mut-11 dispatched after mut-2 finishes. Gates on 7129b92: litellm LIT no growth, TQ none, I001 artifact only (passes in place). test_read_rc_version failed once on 97eb322, not in the faad148 baseline, not in mut runs.
- FINAL (02:58Z): head run 51703318810 (9e4ed79, code 2dd598b) FAILED set == faad148 baseline's 11 exactly. test_read_rc_version failed only once (run 51697743652, 97eb322); not in the baseline, passed in 51703318810.
- Revert table, all proven: 1 51697466718; 2 51697485670 (anthropic_messages shared-handler test 2 != 1); 3 51697504607 (2243032) and rebuilt 51706389243 (7129b92), embedding wrapper tests [503,1] != [400,0]; 4 51697523376 (2243032, azure reuse) and rebuilt 51702975316 (7129b92, cache tests + azure reuse); 5 51697542022; 6 51697563816; 7 51702994603; 8 51703013100; 9 51703031512; 10 51703050855; 11 51705671927. Mutation branches deleted at the end (confirm with ls-remote if this line is the last thing written).
- Gates on 7129b92 (same litellm/ as 2dd598b): litellm LIT no growth, TQ none grew, ruff-strict I001 +4 temp-copy artifact (passes in place).

## Round 12 (SingleAttemptR12)
- The notes file had been cut to the round-11 final lines; restored from 97eb322 + 9e4ed79 (the sparse checkout needs `git sparse-checkout add /INFRA-9918-HANDOFF.md` after a rebase, else the file leaves the work tree).
- Sol on 2dd598b: (1) private-cache builders imported under public names; (2) key used repr() for objects (Azure token provider); (3) private cache used the shared closer, which reads only the default transport, not httpx `_mounts` (proxies). Owner: fix all three, no stream adapters, shared closer behaviour unchanged.
- Code commit 68024c4 directly on 2dd598b (message /work/.tmp/msg12.txt). Done: importers bind `_single_attempt_clients` only; key: secret str hashed, exact value types by repr, everything else by id with refs held in `_keyed_objects` (WeakKeyDictionary keyed by the client; running loop included); `EvictedClientCloser(in_flight=...)` + `has_connection_in_flight_on_any_transport`; private cache gets `_evicted_client_closer()`.
- New tests in tests/unit/llms/custom_httpx/test_single_attempt_clients.py: proxied stream past eviction (local proxy on 127.0.0.1), azure same-repr providers, identity + retention, static and runtime public-name checks.
- Round-12 mutations (mut12-N built by /work/.tmp/mutbranches12.py on 68024c4, pushed to legion/INFRA-9918-r10-mut-N by /work/.tmp/mutwave12.sh): 1 identity keying reverted to repr (run 51717532354); 2 retention removed (51717553207); 3 private closer uses the default busy check (51717574111); 4 openai.py imports the builders under public names (51717594939); 5 round-11 mut-4 rerun, private cache never reuses, since single_attempt_client changed (51717616894). All targets sit in the llms-a-to-g shard; /work/.tmp/mutwatch12.sh waits for that job, prints FAILED lines and cancels the run (log /work/.tmp/mutwatch12.log). Delete all five mut branches after (delmut.sh loops 1-11, harmless).
- Head run 51717326901 on eab85ae (code 68024c4); watcher log /work/.tmp/headwatch12.log.
- Gates (gates.sh on eab85ae): litellm LIT no growth (LIT010 2309 -> 2301 vs base, rest equal); TQ none grew (156 -> 155); ruff-strict I001 +4 temp-copy artifact (_single_attempt_clients.py 2, main.py 1, utils.py 1), passes in place.
- Base issue to report: the shared closer's default busy check (_has_connection_in_flight / _transport_of) reads only the default httpx transport, so the public cache can close an evicted client mid-stream through a mounted proxy transport after the grace window.
- FINAL: head run 51717326901 (eab85ae, code 68024c4): FAILED summary lines == the faad148 baseline's 11 (realtime 2: test_voice_transcript_blocked_by_guardrail, test_vertex_realtime_text_in_text_out; openrouter gpt-image 4; claude-sonnet-5.5 bundled backup 1; bedrock get_model_info 4). core-utils hit its 20-min job timeout in test_realtime_streaming.py, same as baselines 51686599434 and 51703318810 (no summary lines there either). ui-unit still queued. All 12 tests in test_single_attempt_clients.py passed (llms-a-to-g job 159877032607).
- Revert table, all proven and cancelled: 1 51717532354 (azure same-repr [True, 1] != [False, 2]; identity test [True, False, False, True]); 2 51717553207 (identity test held_while_cached False); 3 51717574111 (proxied stream test httpx.ReadError); 4 51717594939 (both public-name tests name litellm.llms.openai.openai.single_attempt_*); 5 51717616894 (reuse tests + azure own-client test). Mut branches deleted; ls-remote shows 0.

## Round 13 (SingleAttemptR12, continued)
- Sol on 68024c4, P2: an exact httpx.Timeout was keyed by value while the builders handed the caller's own object to the cached client; a caller mutating it changed the client under an unchanged key. Owner: snapshot every mutable by-value value once, use the same snapshot for key and build; audit by-value fields and retained objects.
- Code commit f897ce3 directly on 68024c4 (message /work/.tmp/msg13.txt): `timeout_snapshot` / `settings_snapshot` / `_timeout_copy` in `_single_attempt_clients.py`; handler builders (`handler_timeout`), OpenAI builders (`sdk_timeout`), azure `_single_attempt_azure_client` (`settings`, passed as `{**litellm_params, **settings}`), gateway `_single_attempt_gateway_client` (`gateway_params`). default_headers key field is a tuple; `_by_value` no longer takes lists.
- New tests (test_single_attempt_clients.py): `test_a_caller_changing_its_timeout_after_a_request_changes_no_private_{handler[async,sync],openai_client[async,sync],azure_client,cloudflare_gateway_client}`.
- Round-13 mutations (mut13-N, /work/.tmp/mutbranches13.py on f897ce3): 1 handler builders keep the caller's timeout; 2 OpenAI builders keep it; 3 azure settings not snapshotted; 4 gateway timeout not snapshotted; 5 `_timeout_copy` returns its argument; 6 round-11 mut-7 rerun (gateway private client keeps retries; its build function changed). 1-5 with the head run, 6 after a slot frees.
- FINAL: head run 51723261351 (76b3045, code f897ce3): FAILED summary lines == the faad148 baseline's 11. core-utils timed out at 20 min with the same 15 per-test FAILED progress lines as faad148 (job 159783655717), 2dd598b (159831304089) and round 12 (159877032570). ui-unit still queued. All 6 new test cases passed (llms-a-to-g job 159896347432, 5165 passed).
- Revert table, all proven and cancelled: 1 51723280193 (handler[async,sync]); 2 51723297150 (openai_client[async,sync]); 3 51723315318 (azure_client); 4 51723337424 (cloudflare_gateway_client); 5 51723356548 (all six); 6 51724358207 (cloudflare overloaded-single_attempt [503, 3] != [503, 1]). Each timeout case failed on the stored-timeout assert [False, True] != [True, False]. Mut branches deleted; ls-remote shows 0.
- Gates on 76b3045: litellm LIT no growth (LIT010 2309 -> 2301 vs base); TQ none grew (156 -> 155); ruff-strict I001 +4 temp-copy artifact, passes in place.
