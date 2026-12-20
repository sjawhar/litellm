//! The unary retry loop and the stream retry loop end to end against a scripted host: what each
//! sleeps, draws and falls back to around the retry step they share.

use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use litellm_router_core::{
    Attempt, AttemptError, AttemptFailure, Deployment, Error, FailureKind, InMemoryRouterCache, Op,
    PreRoute, PreRouted, Randomness, Router, RouterConfig, RouterDynamicConfig, RouterEvent,
    RouterHost, RouterRequest, RoutingContext, SelectStage, Served, call::StreamOrigin,
};
use parking_lot::Mutex;
use rstest::rstest;
use serde_json::{Value, json};

/// Fails the scripted attempts of each model group in turn and keeps every sleep it was asked for.
#[derive(Default)]
struct SleepingHost {
    script: Mutex<Vec<(String, VecDeque<AttemptError>)>>,
    /// Failures the next attempts get in turn, whatever group they serve, before the script.
    next_failures: Mutex<VecDeque<AttemptError>>,
    sleeps: Mutex<Vec<Duration>>,
    cache: InMemoryRouterCache,
    /// A pick of this name is answered this way, as a pre-routing hook reroutes it.
    pre_routes: Option<(&'static str, PreRouted)>,
    /// The retry-skipped ids each pre-routing step was handed, in order.
    pre_route_skips: Mutex<Vec<Vec<String>>>,
}

impl SleepingHost {
    fn failing(group: &str, failures: Vec<AttemptError>) -> Self {
        Self {
            script: Mutex::new(vec![(group.to_owned(), failures.into())]),
            ..Self::default()
        }
    }

    /// Hands `failures` to the next attempts in turn, whatever group they serve.
    fn failing_next(failures: Vec<AttemptError>) -> Self {
        Self {
            next_failures: Mutex::new(failures.into()),
            ..Self::default()
        }
    }
}

impl RouterHost for SleepingHost {
    type Response = String;
    type Failure = ();
    type Cache = InMemoryRouterCache;

    async fn attempt(&self, attempt: &Attempt) -> Result<Served<String>, AttemptFailure<()>> {
        let next = self.next_failures.lock().pop_front().or_else(|| {
            self.script
                .lock()
                .iter_mut()
                .find(|(group, _)| *group == attempt.model_group)
                .and_then(|(_, failures)| failures.pop_front())
        });
        match next {
            Some(facts) => Err(AttemptFailure::Failed { facts, raised: () }),
            None => Ok(Served::new(attempt.deployment.id.clone(), 10)),
        }
    }

    async fn select(
        &self,
        _stage: &SelectStage,
        _ctx: &RoutingContext<'_>,
        candidates: Vec<Arc<Deployment>>,
    ) -> Result<Vec<Arc<Deployment>>, Error> {
        Ok(candidates)
    }

    async fn pre_route(&self, pre_route: &PreRoute<'_>) -> Result<Option<PreRouted>, Error> {
        self.pre_route_skips
            .lock()
            .push(pre_route.skipped_ids.to_vec());
        Ok(self
            .pre_routes
            .as_ref()
            .filter(|(name, _)| *name == pre_route.name)
            .map(|(_, routed)| routed.clone()))
    }

    async fn allow_fallback(&self, _target: &str) -> Result<bool, AttemptError> {
        Ok(true)
    }

    async fn sleep(&self, duration: Duration) {
        self.sleeps.lock().push(duration);
    }

    fn observe(&self, _event: &RouterEvent) {}

    fn cache(&self) -> &InMemoryRouterCache {
        &self.cache
    }
}

/// Answers every draw with a half and counts them.
#[derive(Default)]
struct CountedDraws(AtomicUsize);

impl Randomness for CountedDraws {
    fn next_f64(&self) -> f64 {
        self.0.fetch_add(1, Ordering::Relaxed);
        0.5
    }
}

/// Three groups of one deployment each.
fn lone_groups() -> RouterConfig {
    serde_json::from_value(json!({
        "model_list": [
            {"model_name": "solo", "litellm_params": {"model": "openai/s"}, "model_info": {"id": "s1"}},
            {"model_name": "backup", "litellm_params": {"model": "anthropic/b"}, "model_info": {"id": "b1"}},
            {"model_name": "context", "litellm_params": {"model": "anthropic/c"}, "model_info": {"id": "c1"}},
        ]
    }))
    .unwrap()
}

fn router(config: RouterConfig, dynamic: Value, draws: Arc<CountedDraws>) -> Router {
    let dynamic: RouterDynamicConfig = serde_json::from_value(dynamic).unwrap();
    Router::builder(config, dynamic)
        .randomness(draws)
        .build()
        .unwrap()
}

fn request_for(model: &str) -> RouterRequest {
    RouterRequest {
        model: model.to_owned(),
        ..RouterRequest::default()
    }
}

/// The origin of a stream `solo` served, as the host hands it back.
fn stream_from_solo() -> StreamOrigin {
    serde_json::from_value(json!({"group": "solo"})).unwrap()
}

fn server_error() -> AttemptError {
    AttemptError::new(FailureKind::InternalServer, Some(500))
}

fn unsupported_endpoint() -> AttemptError {
    let mut failure = AttemptError::new(FailureKind::Declined, Some(400));
    failure.classes = ["UnsupportedEndpointError".into(), "BadRequestError".into()].into();
    failure
}

fn document_fetch() -> AttemptError {
    let mut failure = AttemptError::new(FailureKind::Declined, Some(400));
    failure.classes = ["DocumentFetchError".into(), "BadRequestError".into()].into();
    failure.names_provider = true;
    failure
}

/// A half of the 0.75 second jitter, which every sleep of these tests takes.
const HALF_JITTER: Duration = Duration::from_millis(375);

#[tokio::test]
async fn a_lone_deployments_retry_waits_at_least_the_routers_retry_after() {
    let host = SleepingHost::failing("solo", vec![server_error()]);
    let config = RouterConfig {
        retry_after: 3.0,
        ..lone_groups()
    };
    let router = router(config, json!({"num_retries": 1}), Arc::default());
    let response = router
        .call(&host, Op::from("acompletion"), request_for("solo"))
        .await
        .unwrap();
    assert_eq!(response.attempted_retries, 1);
    assert_eq!(*host.sleeps.lock(), [Duration::from_secs(3) + HALF_JITTER]);
}

#[tokio::test]
async fn the_unary_loop_sleeps_once_more_after_its_last_failed_retry() {
    let host = SleepingHost::failing("solo", vec![server_error(), server_error()]);
    let router = router(lone_groups(), json!({"num_retries": 1}), Arc::default());
    let failed = router
        .call(&host, Op::from("acompletion"), request_for("solo"))
        .await;
    assert!(failed.is_err());
    assert_eq!(
        *host.sleeps.lock(),
        [
            Duration::from_millis(500) + HALF_JITTER,
            Duration::from_secs(1) + HALF_JITTER
        ]
    );
}

#[rstest]
#[tokio::test]
async fn a_lone_deployment_retries_a_document_it_could_not_fetch() {
    let host = SleepingHost::failing("solo", vec![document_fetch(), document_fetch()]);
    let router = router(lone_groups(), json!({"num_retries": 2}), Arc::default());
    let response = router
        .call(&host, Op::from("aocr"), request_for("solo"))
        .await
        .unwrap();
    assert_eq!(response.attempted_retries, 2);
    assert_eq!(
        *host.sleeps.lock(),
        [
            Duration::from_millis(500) + HALF_JITTER,
            Duration::from_secs(1) + HALF_JITTER
        ]
    );
}

#[rstest]
#[tokio::test]
async fn a_document_that_stays_unreachable_falls_back_with_unsupported_params_fallbacks_off() {
    let host = SleepingHost::failing("solo", vec![document_fetch()]);
    let config = RouterConfig {
        fallback_on_unsupported_params: Some(false),
        ..lone_groups()
    };
    let router = router(
        config,
        json!({"num_retries": 0, "fallbacks": [{"solo": ["backup"]}]}),
        Arc::default(),
    );
    let response = router
        .call(&host, Op::from("aocr"), request_for("solo"))
        .await
        .unwrap();
    assert_eq!(response.deployment_id, "b1");
}

#[tokio::test]
async fn a_streams_retries_end_without_a_last_sleep() {
    let host = SleepingHost::failing("solo", vec![server_error()]);
    let router = router(lone_groups(), json!({"num_retries": 1}), Arc::default());
    let origin = stream_from_solo();
    let failed = router
        .retry_stream(
            &host,
            Op::from("acompletion"),
            request_for("solo"),
            origin,
            server_error(),
        )
        .await;
    assert!(failed.is_err());
    assert_eq!(
        *host.sleeps.lock(),
        [Duration::from_millis(500) + HALF_JITTER]
    );
}

/// Nothing but a retry policy retries a wrong key on a lone deployment.
#[rstest]
#[case::a_policy_that_names_the_failure(json!({"AuthenticationErrorRetries": 1}), Some(1))]
#[case::no_policy(Value::Null, None)]
#[tokio::test]
async fn a_retry_policy_retries_a_stream_nothing_else_would(
    #[case] retry_policy: Value,
    #[case] retried: Option<u32>,
) {
    let host = SleepingHost::default();
    let config = RouterConfig {
        retry_policy: serde_json::from_value(retry_policy).unwrap(),
        ..lone_groups()
    };
    let router = router(config, json!({"num_retries": 1}), Arc::default());
    let origin = stream_from_solo();
    let outcome = router
        .retry_stream(
            &host,
            Op::from("acompletion"),
            request_for("solo"),
            origin,
            AttemptError::new(FailureKind::Authentication, Some(401)),
        )
        .await
        .map(|response| response.attempted_retries);
    assert_eq!(outcome.ok(), retried);
}

/// A hook reroutes `context` to `solo`, whose chain names itself first: the level skips the group
/// that just failed and goes on to the next target.
#[tokio::test]
async fn a_rerouted_level_skips_a_fallback_to_the_group_it_was_routed_to() {
    let host = SleepingHost {
        pre_routes: Some(("context", PreRouted::Model("solo".to_owned()))),
        ..SleepingHost::failing("solo", vec![server_error()])
    };
    let router = router(
        lone_groups(),
        json!({"num_retries": 0, "fallbacks": [{"solo": ["solo", "backup"]}]}),
        Arc::default(),
    );
    let request = RouterRequest {
        pre_routes: true,
        ..request_for("context")
    };
    let response = router
        .call(&host, Op::from("acompletion"), request)
        .await
        .map(|response| (response.deployment_id, response.attempted_fallbacks));
    assert_eq!(response.ok(), Some(("b1".to_owned(), 1)));
}

/// The pre-routing step before a retry names the deployment whose 400 the retry does not go back
/// to, after the ids the request itself asked to skip.
#[rstest]
#[case::nothing_skipped_by_the_request(&[], &["p1"])]
#[case::the_request_skips_one_already(&["p2"], &["p2", "p1"])]
#[case::the_request_skips_the_other_one(&["p1"], &["p1", "p2"])]
#[tokio::test]
async fn pre_routing_before_a_retry_names_the_deployment_that_refused(
    #[case] requested: &[&str],
    #[case] before_the_retry: &[&str],
) {
    let host = SleepingHost::failing(
        "pair",
        vec![AttemptError::new(FailureKind::BadRequest, Some(400))],
    );
    let config: RouterConfig = serde_json::from_value(json!({
        "model_list": [
            {"model_name": "pair", "litellm_params": {"model": "openai/p"}, "model_info": {"id": "p1"}},
            {"model_name": "pair", "litellm_params": {"model": "openai/p"}, "model_info": {"id": "p2"}},
        ],
        "routing_strategy": "least-busy",
        "retry_policy": {"BadRequestErrorRetries": 1},
    }))
    .unwrap();
    let request = RouterRequest {
        pre_routes: true,
        retry_skipped_ids: requested.iter().map(|id| (*id).to_owned()).collect(),
        ..request_for("pair")
    };
    let served = router(config, json!({"num_retries": 1}), Arc::default())
        .call(&host, Op::from("acompletion"), request)
        .await;
    assert!(served.is_ok());
    let skips = host.pre_route_skips.lock().clone();
    assert_eq!(
        skips,
        [
            requested
                .iter()
                .map(|id| (*id).to_owned())
                .collect::<Vec<_>>(),
            before_the_retry.iter().map(|id| (*id).to_owned()).collect(),
        ]
    );
}

/// The draws of a call on `solo` that falls back to `backup`, and of plain calls on each.
async fn draws_falling_back_and_served(failure: AttemptError, num_retries: u32) -> (usize, usize) {
    let dynamic = json!({"num_retries": num_retries, "fallbacks": [{"solo": ["backup"]}]});
    let op = || Op::from("acompletion");

    let falling_back = Arc::new(CountedDraws::default());
    let host = SleepingHost::failing("solo", vec![failure]);
    let fell_back = router(lone_groups(), dynamic.clone(), falling_back.clone())
        .call(&host, op(), request_for("solo"))
        .await
        .unwrap();
    assert_eq!(
        (fell_back.deployment_id.as_str(), host.sleeps.lock().len()),
        ("b1", 0)
    );

    let served = Arc::new(CountedDraws::default());
    let host = SleepingHost::default();
    let router = router(lone_groups(), dynamic, served.clone());
    router.call(&host, op(), request_for("solo")).await.unwrap();
    router
        .call(&host, op(), request_for("backup"))
        .await
        .unwrap();

    (
        falling_back.0.load(Ordering::Relaxed),
        served.0.load(Ordering::Relaxed),
    )
}

/// A level that gives up before any sleep draws no jitter, so the picks after it draw what they
/// would have drawn without the failure.
#[rstest]
#[case::its_budget_grants_no_retry(server_error(), 0)]
#[case::every_deployment_refused_the_endpoint(unsupported_endpoint(), 2)]
#[tokio::test]
async fn a_level_that_gives_up_without_sleeping_draws_only_what_its_picks_draw(
    #[case] failure: AttemptError,
    #[case] num_retries: u32,
) {
    let (falling_back, served) = draws_falling_back_and_served(failure, num_retries).await;
    assert_eq!(falling_back, served);
}

fn wrong_key() -> AttemptError {
    AttemptError::new(FailureKind::Authentication, Some(401))
}

fn rate_limited() -> AttemptError {
    AttemptError::new(FailureKind::RateLimit, Some(429))
}

/// Two deployments behind the proxy-wide `anthropic/*` route, a named group, a team's own wildcard
/// whose deployments share one `model_name`, another team's whose deployments have two, a team's
/// public name and a routing group over `anthropic/*`. The router-wide retry policy grants a wrong
/// key no retry and names no rate limit, so the router's `num_retries`, zero, governs one; and
/// `policies` is the `model_group_retry_policy`.
fn behind_a_wildcard(policies: Value) -> RouterConfig {
    serde_json::from_value(json!({
        "model_list": [
            {"model_name": "anthropic/*", "litellm_params": {"model": "anthropic/*"}, "model_info": {"id": "w1"}},
            {"model_name": "anthropic/*", "litellm_params": {"model": "anthropic/*"}, "model_info": {"id": "w2"}},
            {"model_name": "named", "litellm_params": {"model": "openai/n"}, "model_info": {"id": "n1"}},
            {"model_name": "named", "litellm_params": {"model": "openai/n"}, "model_info": {"id": "n2"}},
            {"model_name": "t1-w", "litellm_params": {"model": "openai/*"},
             "model_info": {"id": "tw1", "team_id": "T1", "team_public_model_name": "tw-*"}},
            {"model_name": "t1-w", "litellm_params": {"model": "openai/*"},
             "model_info": {"id": "tw2", "team_id": "T1", "team_public_model_name": "tw-*"}},
            {"model_name": "t2-a", "litellm_params": {"model": "openai/*"},
             "model_info": {"id": "tm1", "team_id": "T2", "team_public_model_name": "tm-*"}},
            {"model_name": "t2-b", "litellm_params": {"model": "openai/*"},
             "model_info": {"id": "tm2", "team_id": "T2", "team_public_model_name": "tm-*"}},
            {"model_name": "t3-pub", "litellm_params": {"model": "openai/p"},
             "model_info": {"id": "tp1", "team_id": "T3", "team_public_model_name": "pub"}},
            {"model_name": "t3-pub", "litellm_params": {"model": "openai/p"},
             "model_info": {"id": "tp2", "team_id": "T3", "team_public_model_name": "pub"}},
        ],
        "routing_groups": [
            {"group_name": "rg", "models": ["anthropic/*"], "routing_strategy": "simple-shuffle"},
        ],
        "retry_policy": {"AuthenticationErrorRetries": 0},
        "model_group_retry_policy": policies,
    }))
    .unwrap()
}

/// `my-claude` is a `model_group_alias` of a name `anthropic/*` serves.
fn aliased() -> Value {
    json!({"model_group_alias": {"my-claude": "anthropic/claude-x"}})
}

/// A `model_group_retry_policy` that gives each of `groups` one retry of a wrong key and of a rate
/// limit.
fn one_retry_for(groups: &[&str]) -> Value {
    let entry = json!({"AuthenticationErrorRetries": 1, "RateLimitErrorRetries": 1});
    Value::Object(
        groups
            .iter()
            .map(|group| ((*group).to_owned(), entry.clone()))
            .collect(),
    )
}

/// `anthropic/*`'s one retry beside `own`, the requested name's own entry.
fn beside_its_own(own: Value) -> Value {
    let mut policies = one_retry_for(&["anthropic/*"]);
    policies["anthropic/claude-x"] = own;
    policies
}

/// A wrong key on a name a wildcard route serves takes that route's `model_group_retry_policy`
/// entry when the name has none. A name the pick resolved any other way, a route whose deployments
/// have several `model_name`s and a name with an entry of its own keep the lookup by the name.
#[rstest]
#[case::a_proxy_wide_wildcard("anthropic/claude-x", None, one_retry_for(&["anthropic/*"]), Some(1))]
#[case::a_teams_wildcard("tw-x", Some("T1"), one_retry_for(&["t1-w"]), Some(1))]
#[case::the_names_own_empty_entry("anthropic/claude-x", None, beside_its_own(json!({})), None)]
#[case::the_names_own_entry_for_another_failure(
    "anthropic/claude-x",
    None,
    beside_its_own(json!({"RateLimitErrorRetries": 3})),
    None
)]
#[case::the_names_own_zero(
    "anthropic/claude-x",
    None,
    beside_its_own(json!({"AuthenticationErrorRetries": 0})),
    None
)]
#[case::a_deployment_named_by_id("w1", None, one_retry_for(&["anthropic/*"]), None)]
#[case::an_alias("my-claude", None, one_retry_for(&["anthropic/*"]), None)]
#[case::a_routing_group("rg", None, one_retry_for(&["anthropic/*"]), None)]
#[case::a_teams_public_name("pub", Some("T3"), one_retry_for(&["t3-pub"]), None)]
#[case::a_teams_wildcard_of_two_names("tm-x", Some("T2"), one_retry_for(&["t2-a", "t2-b"]), None)]
#[tokio::test]
async fn a_wrong_key_on_a_name_a_wildcard_serves_is_retried_by_the_wildcards_entry(
    #[case] model: &str,
    #[case] team: Option<&str>,
    #[case] policies: Value,
    #[case] retried: Option<u32>,
) {
    let host = SleepingHost::failing_next(vec![wrong_key()]);
    let request = RouterRequest {
        team_id: team.map(str::to_owned),
        ..request_for(model)
    };
    let outcome = router(behind_a_wildcard(policies), aliased(), Arc::default())
        .call(&host, Op::from("acompletion"), request)
        .await
        .map(|response| response.attempted_retries);
    assert_eq!(outcome.ok(), retried);
}

/// The core runs every operation's retry loop alike, so each reads the wildcard's entry.
#[rstest]
#[tokio::test]
async fn every_operation_retries_a_name_a_wildcard_serves_by_the_wildcards_entry(
    #[values("acompletion", "aanthropic_messages", "aresponses", "aembedding")] op: &str,
) {
    let host = SleepingHost::failing_next(vec![wrong_key()]);
    let config = behind_a_wildcard(one_retry_for(&["anthropic/*"]));
    let outcome = router(config, aliased(), Arc::default())
        .call(&host, Op::from(op), request_for("anthropic/claude-x"))
        .await
        .map(|response| response.attempted_retries);
    assert_eq!(outcome.ok(), Some(1));
}

/// The entry is read from the map the request reads: its own when it passed one, else the
/// router's.
#[rstest]
#[case::the_requests_own_map(json!({}), Some(one_retry_for(&["anthropic/*"])), Some(1))]
#[case::the_routers_map_beside_the_requests_own(
    one_retry_for(&["anthropic/*"]),
    Some(json!({})),
    None
)]
#[tokio::test]
async fn the_wildcards_entry_is_read_from_the_map_the_request_reads(
    #[case] routers: Value,
    #[case] requests: Option<Value>,
    #[case] retried: Option<u32>,
) {
    let host = SleepingHost::failing_next(vec![wrong_key()]);
    let request = RouterRequest {
        model_group_retry_policy: requests.map(|map| serde_json::from_value(map).unwrap()),
        ..request_for("anthropic/claude-x")
    };
    let outcome = router(behind_a_wildcard(routers), aliased(), Arc::default())
        .call(&host, Op::from("acompletion"), request)
        .await
        .map(|response| response.attempted_retries);
    assert_eq!(outcome.ok(), retried);
}

/// The entry follows the route the pick took, never the name as the caller sent it: a hook that
/// sends a name the wildcard serves to a named group reads no wildcard entry, one that sends a named
/// group's request through the wildcard does, and an alias the hook sends through the wildcard
/// stays an alias.
#[rstest]
#[case::a_wildcard_name_sent_to_a_named_group("anthropic/claude-x", "named", None)]
#[case::a_named_group_sent_through_the_wildcard("named", "anthropic/claude-x", Some(1))]
#[case::an_alias_sent_through_the_wildcard("my-claude", "anthropic/claude-x", None)]
#[tokio::test]
async fn the_wildcards_entry_follows_where_the_pre_routing_hook_sent_the_pick(
    #[case] requested: &'static str,
    #[case] routed_to: &str,
    #[case] retried: Option<u32>,
) {
    let host = SleepingHost {
        pre_routes: Some((requested, PreRouted::Model(routed_to.to_owned()))),
        ..SleepingHost::failing_next(vec![wrong_key()])
    };
    let request = RouterRequest {
        pre_routes: true,
        ..request_for(requested)
    };
    let config = behind_a_wildcard(one_retry_for(&["anthropic/*"]));
    let outcome = router(config, aliased(), Arc::default())
        .call(&host, Op::from("acompletion"), request)
        .await
        .map(|response| response.attempted_retries);
    assert_eq!(outcome.ok(), retried);
}

/// A call under credentials the caller sent runs as a deployment the router does not hold, which
/// the failure names: its wrong key keeps the lookup by the name.
#[rstest]
#[case::a_deployment_the_router_holds("w1", Some(1))]
#[case::a_deployment_of_the_callers_own_credentials("request-scoped", None)]
#[tokio::test]
async fn a_wrong_key_on_the_callers_own_credentials_keeps_the_lookup_by_the_name(
    #[case] failed_on: &str,
    #[case] retried: Option<u32>,
) {
    let failure = AttemptError {
        failed_deployment_id: Some(failed_on.to_owned()),
        ..wrong_key()
    };
    let host = SleepingHost::failing_next(vec![failure]);
    let config = behind_a_wildcard(one_retry_for(&["anthropic/*"]));
    let outcome = router(config, aliased(), Arc::default())
        .call(
            &host,
            Op::from("acompletion"),
            request_for("anthropic/claude-x"),
        )
        .await
        .map(|response| response.attempted_retries);
    assert_eq!(outcome.ok(), retried);
}

/// Each level reads the wildcard group of its own first failure: the wildcard level spends its
/// entry's retry, and its fallback to a named group keeps that group's lookup.
#[tokio::test]
async fn a_fallback_from_a_wildcard_level_to_a_named_group_does_not_inherit_the_wildcards_entry() {
    let host = SleepingHost::failing_next(vec![wrong_key(), wrong_key(), wrong_key()]);
    let dynamic = json!({
        "model_group_alias": {"my-claude": "anthropic/claude-x"},
        "fallbacks": [{"anthropic/claude-x": ["named"]}],
    });
    let config = behind_a_wildcard(one_retry_for(&["anthropic/*"]));
    let outcome = router(config, dynamic, Arc::default())
        .call(
            &host,
            Op::from("acompletion"),
            request_for("anthropic/claude-x"),
        )
        .await;
    assert_eq!(
        (outcome.is_err(), host.next_failures.lock().len()),
        (true, 0)
    );
}

/// A stream the wildcard route served, as the call that opened it returned it.
async fn stream_through_the_wildcard(router: &Router) -> StreamOrigin {
    router
        .call(
            &SleepingHost::default(),
            Op::from("acompletion"),
            request_for("anthropic/claude-x"),
        )
        .await
        .unwrap()
        .origin
}

/// A stream the wildcard route served retries a rate limit by the wildcard's entry, unless the
/// failure names a deployment the router does not hold or the name has an entry of its own.
#[rstest]
#[case::a_failure_on_its_own_deployment(one_retry_for(&["anthropic/*"]), None, Some(1))]
#[case::a_failure_on_the_callers_own_credentials(
    one_retry_for(&["anthropic/*"]),
    Some("request-scoped"),
    None
)]
#[case::the_names_own_empty_entry(beside_its_own(json!({})), None, None)]
#[tokio::test]
async fn a_streams_rate_limit_through_a_wildcard_is_retried_by_the_wildcards_entry(
    #[case] policies: Value,
    #[case] failed_on: Option<&str>,
    #[case] retried: Option<u32>,
) {
    let router = router(behind_a_wildcard(policies), aliased(), Arc::default());
    let origin = stream_through_the_wildcard(&router).await;
    let failure = AttemptError {
        failed_deployment_id: failed_on.map(str::to_owned),
        ..rate_limited()
    };
    let outcome = router
        .retry_stream(
            &SleepingHost::default(),
            Op::from("acompletion"),
            request_for("anthropic/claude-x"),
            origin,
            failure,
        )
        .await
        .map(|response| response.attempted_retries);
    assert_eq!(outcome.ok(), retried);
}

/// A stream the wildcard route served is taken over after a rate limit when the wildcard's entry
/// grants a retry, and the retry answers. A rate limit on the caller's own credentials is offered
/// no take-over: it has neither a retry nor a fallback.
#[rstest]
#[case::a_rate_limit_on_its_own_deployment(None, Some(Some(1)))]
#[case::a_rate_limit_on_the_callers_own_credentials(Some("request-scoped"), None)]
#[tokio::test]
async fn a_stream_the_wildcard_served_is_taken_over_by_the_wildcards_entry(
    #[case] failed_on: Option<&str>,
    #[case] taken_over: Option<Option<u32>>,
) {
    let config = behind_a_wildcard(one_retry_for(&["anthropic/*"]));
    let router = router(config, aliased(), Arc::default());
    let origin = stream_through_the_wildcard(&router).await;
    let failure = AttemptError {
        failed_deployment_id: failed_on.map(str::to_owned),
        ..rate_limited()
    };
    let request = request_for("anthropic/claude-x");
    let outcome = match router.take_over_stream(&request, &origin, &failure) {
        Some(take_over) => Some(
            take_over
                .run(&SleepingHost::default(), Op::from("acompletion"))
                .await
                .ok()
                .map(|response| response.attempted_retries),
        ),
        None => None,
    };
    assert_eq!(outcome, taken_over);
}

/// The origin a host hands back names the wildcard group the stream's attempt was picked from, so
/// a stream that host recovers may retry by the wildcard's entry. One that names none reads the
/// name's lookup, which grants a rate limit no retry.
#[rstest]
#[case::naming_the_wildcard_group(json!({"wildcard_group": "anthropic/*"}), (Some((1, true)), true))]
#[case::naming_none(json!({}), (Some((0, false)), false))]
fn a_stream_origin_a_host_hands_back_keeps_the_wildcard_group(
    #[case] carried: Value,
    #[case] expected: (Option<(u32, bool)>, bool),
) {
    let router = router(
        behind_a_wildcard(one_retry_for(&["anthropic/*"])),
        aliased(),
        Arc::default(),
    );
    let Value::Object(carried) = carried else {
        panic!("the carried state is an object");
    };
    let mut document = json!({"group": "anthropic/claude-x", "deployment_id": "w1"});
    document.as_object_mut().unwrap().extend(carried);
    let origin: StreamOrigin = serde_json::from_value(document).unwrap();
    let policy = router.stream_policy(
        &request_for("anthropic/claude-x"),
        &origin,
        Some(FailureKind::RateLimit),
    );
    assert_eq!((policy.retry_budget, policy.can_retry), expected);
}
