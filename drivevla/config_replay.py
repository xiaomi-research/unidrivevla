"""Compatibility re-export; canonical implementation lives in ``drivevla.config.replay``."""

from drivevla.config.replay import (  # noqa: F401
    ALLOWED_EVAL_AGENT_OVERRIDES,
    EVAL_AGENT_DEFAULTS,
    LEGACY_META_KEYS,
    LEGACY_RUN_CONFIG_NAMES,
    LOCKED_AGENT_FIELDS,
    LOCKED_PROFILE_FIELDS,
    META_KEY,
    RUN_CONFIG_NAME,
    _apply_flat_overrides,
    _locked_snapshot,
    _rewrite_legacy_targets,
    config_digest,
    discover_run_config,
    load_replay_config,
    normalize_legacy_config,
    save_run_config,
)
