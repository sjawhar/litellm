# Core utilities

## Price catalog publishing

`litellm.utils.publish_model_cost_map` is the one way a catalog replaces `litellm.model_cost` while the process serves. Every adoption path (`adopt_model_cost_map` in `get_model_cost_map.py`, the startup retry, and the proxy's scheduled and manual reloads) goes through it. It replays the live routers and the durable `register_model` calls into the new catalog while it is staged, and then swaps it in with one assignment, so no reader prices from a bare catalog. Do not add a path that assigns `litellm.model_cost` and replays afterwards. Boot is the one exception: `litellm/__init__.py` assigns what `adopt_boot_model_cost_map` returns, before a registration can exist

Provider membership (`anthropic_models` and the other provider sets, and `models_by_provider`) changes as the release changes it: `add_known_models` learns the new catalog before the replay, as the release's adoption does, and `register_model` adds the names it registers. Nothing removes a name. So a bare model id of a row the new catalog adds can resolve to its provider a moment before that row is live, and a publish whose replay fails keeps the names `add_known_models` learned. A caller that names a model that way bills it exactly as the release bills an unmapped model

The durable `register_model` ledger holds one entry per provider scope and cost map key: repeated calls in a scope merge into its entry, later values winning, and the replay writes the entries in the order they were first registered, each under the provider its calls named. So two providers that price one bare model id keep their own rows. Two scopes that resolve to the same row are the one case a reload can bill differently from the calls: the row ends at the entry replayed last, not at the last call made

A catalog that states no `fallback_generalizations` block carries none, so the rule list `set_fallback_generalizations` installed stays in use, as it does in the release. A catalog that states rules uses its own while it serves
