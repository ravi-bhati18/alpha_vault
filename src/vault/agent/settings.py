"""Agent configuration: config/agent.yaml merged with overrides saved from the dashboard."""

from __future__ import annotations

import copy
import json
import sqlite3
from pathlib import Path
from typing import Any

import yaml

from vault.config import PROJECT_ROOT

# (type, min, max, label, help). Only these paths can be changed from the dashboard.
EDITABLE: dict[str, tuple[str, float | None, float | None, str, str]] = {
    "quota.simulations_per_day": ("int", 0, 20000, "Simulations per day", "Daily simulation budget. 0 pauses new simulations."),
    "simulation.max_concurrent": ("int", 1, 10, "Simulations in flight", "Multi-simulations running at once. Lowered automatically if BRAIN says too many."),
    "simulation.batch_size": ("int", 1, 10, "Alphas per simulation batch", "BRAIN allows 2 to 10 alphas in one multi-simulation."),
    "simulation.requests_per_second": ("float", 0.2, 5, "Requests per second", "Upper limit on API requests from the agent."),
    "scope.auto_top_n": ("int", 1, 12, "Auto targets", "How many of your most-used region/delay/universe combos to work on."),
    "scope.min_field_coverage": ("float", 0, 1, "Minimum field coverage", "Skip data fields with less coverage than this."),
    "guard.test_universe_keep": ("float", 0, 1, "Sharpe kept in a testing universe", "An alpha must keep this share of its Sharpe in each testing universe you ticked on the Research tab (universes named TOP<n> use BRAIN's sub-universe formula instead). 0 = only a negative result there stops it."),
    "playbooks.max_trade": ("bool", None, None, "ASI: max trade ON (daily position-change control)", "ON is the ASI guide's baseline and what the investability check likes. OFF simulates new ASI alphas with max trade OFF; a single-change fix may still switch it ON for an alpha that fails investability or turnover. Queued simulations with the other value are cancelled."),
    "team.enabled": ("bool", None, None, "AI team (scout, form smith, coach, reader)", "Three LLM roles work next to the simulations and never hold a slot up: one rates unexplored fields, one writes new first-look forms and keeps those that find signals, one proposes single changes for alphas that came close. OFF = the agent works as before."),
    "team.max_llm_calls_per_day": ("int", 0, 2000, "AI team: LLM calls per day", "Its own number, apart from the research lane's. Free tiers allow a few hundred calls a day in total."),
    "quality.block_thin": ("bool", None, None, "Thin alphas are not finalists", "Thin = turnover above the high mark and margin below the low mark (both learned from your submitted alphas). Such an alpha gets calmer variants instead of a place among the finalists. OFF = only noted."),
    "search.flip_min_sharpe": ("float", 0, 5, "Flip the sign from this negative Sharpe", "A result at or below minus this value is simulated once more with the sign turned. 0 = never."),
    "search.flip_backlog_per_day": ("int", 0, 2000, "Old negative results flipped per day", "Strongly negative results from before this rule existed, strongest first."),
    "scope.skip_fields_i_used": ("bool", None, None, "Skip fields I already used", "Avoid fields from your own alphas so new alphas are less correlated with them."),
    "search.explore_share": ("float", 0, 1, "Exploration share", "Share of batches spent probing new fields (the rest improves promising alphas)."),
    "search.fields_per_pull": ("int", 1, 50, "Fields per dataset visit", "New fields taken from a dataset each time it is chosen."),
    "search.expand_min_score": ("float", 0, 2, "Score to expand a field", "A first-look result at or above this earns the wider template grid."),
    "search.expand_max_per_field": ("int", 0, 60, "Expansion simulations per field", "Cap on the wider grid for one field."),
    "search.refine_min_score": ("float", 0, 2, "Score to refine", "Results at or above this get repair and improvement variants."),
    "search.max_refine_rounds": ("int", 0, 5, "Refine rounds", "How many times an alpha may be improved again."),
    "search.max_variants_per_parent": ("int", 1, 40, "Variants per alpha", "Improvement attempts per alpha and round."),
    "search.novelty_bonus": ("float", 0, 3, "Novelty bonus", "Extra weight for datasets you have never used in that region."),
    "search.max_operators": ("int", 2, 40, "Max operators per alpha", "Complexity cap."),
    "codemode.enabled": ("bool", None, None, "Code mode", "Sessions in which a model writes small programs against the vault (Research > Code mode). Off: no session starts."),
    "codemode.auto_sessions_per_day": ("int", 0, 24, "Code mode: sessions the agent starts itself per day", "0 = only the sessions you start. Above 0 the agent starts sessions on your active direction, or on its focus."),
    "codemode.max_steps": ("int", 2, 40, "Code mode: steps per session", "One step is one program written by the model and run here: one LLM call."),
    "codemode.max_sims": ("int", 0, 400, "Code mode: simulations per session", "They count in the day's simulations like any other."),
    "codemode.max_llm_calls_per_day": ("int", 0, 1000, "Code mode: LLM calls per day", "Its own number, apart from the research lane's and the AI team's."),
    "codemode.wide.default": ("bool", None, None, "Code mode: a session is a wide search", "On: a command or a direction you give becomes a wide search (up to 10 datasets, 200+ fields, up to 1000 expressions, queued by belief and diversity). Off: a free session unless you choose otherwise."),
    "codemode.wide.max_datasets": ("int", 1, 30, "Wide search: datasets it may pick", "The model reads the datasets of the target and takes at most this many."),
    "codemode.wide.min_fields": ("int", 1, 2000, "Wide search: data fields it should use", "The plan is launched with fewer only when the model says why there are no more that fit."),
    "codemode.wide.max_expressions": ("int", 10, 5000, "Wide search: expressions in a plan", "Each is one simulation. They count in the day's simulations like any other."),
    "codemode.wide.max_per_field": ("int", 1, 40, "Wide search: expressions per data field", "Keeps the plan wide: a field cannot take the whole plan."),
    "codemode.wide.share_of_slots": ("float", 0.05, 1.0, "Wide search: its share of the simulations", "While other work waits in the queue a plan takes this share of the simulations; all of them when nothing else waits."),
    "codemode.wide.max_sims_per_day": ("int", 0, 20000, "Wide search: simulations per day", "All wide searches together. What is left of a plan goes on the next day."),
    "codemode.wide.ask_first": ("bool", None, None, "Wide search: show me the plan first", "On: a plan waits on the Code mode tab until you press Queue the plan."),
    "research.max_llm_calls_per_day": ("int", 0, 1000, "LLM calls per day", "Answered research calls per day over all providers. A session uses about 2-3."),
    "variety.enabled": ("bool", None, None, "My own order of research", "This installation gets its own taste for data categories, datasets and forms, and its own research angles for the LLM, from one random number drawn at the first run. Two people running the program then do not find the same alphas."),
    "variety.strength": ("float", 0, 3, "How strong that taste is", "A taste multiplies a weight by 1 / (1 + this) ... 1 + this. 0 = no taste."),
    "lanes.style_max_per_field": ("int", 1, 20, "Style lane: simulations one field can earn", "With the progressive plan a field gets one pattern, and the next one only after a result, up to this many."),
    "research.compact_prompts": ("bool", None, None, "Short prompts for the LLM", "The plan prompt is cut to what a model needs: about half the tokens. Good for free keys and small models."),
    "research.free_pacing": ("bool", None, None, "Pacing for free AI keys", "A provider that reports a rate limit rests a minute instead of 15, and calls that come close together go to different providers."),
    "research.offline_fallback": ("bool", None, None, "Keep working without an LLM", "When no provider answers, plan from the playbook and review by rules instead of waiting."),
    "research.hypotheses_per_session": ("int", 1, 12, "Hypotheses per session", "How many ideas the researcher writes for one dataset."),
    "research.expressions_per_hypothesis": ("int", 1, 10, "Expressions per hypothesis", "Implementations simulated for each idea."),
    "research.follow_ups_per_hypothesis": ("int", 0, 10, "Follow-ups per hypothesis", "Targeted fixes the reviewer may request."),
    "research.max_share_per_dataset": ("float", 0.01, 1, "Max daily share per dataset", "Cap on how much of the daily quota one dataset may take."),
    "research.max_share_per_category": ("float", 0.05, 1, "Max daily share per category", "Cap per data category (model, analyst, ...)."),
    "guard.enabled": ("bool", None, None, "Overfitting guard", "Hidden test period, luck test, parameter neighbours, yearly stability, expected out-of-sample retention."),
    "guard.min_test_sharpe": ("float", -1, 3, "Min test-period sharpe", "Sharpe on the held-out last part of the simulation that a finalist needs."),
    "guard.min_test_train_ratio": ("float", 0, 1.5, "Min test / train sharpe", "Test-period sharpe as a share of the train sharpe. In your book, alphas below 0.4 kept half as much out of sample."),
    "guard.min_deflated_sharpe_prob": ("float", 0, 0.999, "Min deflated-Sharpe probability", "Chance the sharpe is not luck, given how many expressions were tried on that dataset."),
    "guard.min_supporting_variants": ("int", 1, 6, "Implementations that must agree", "A hypothesis needs this many implementations showing the effect before one can be a finalist."),
    "guard.neighbours": ("int", 0, 4, "Neighbour simulations per finalist", "Windows scaled down / up and decay shifted. 0 turns the plateau test off."),
    "guard.neighbour_keep": ("float", 0, 1, "Sharpe neighbours must keep", "Median neighbour sharpe as a share of the finalist's sharpe."),
    "guard.min_positive_year_share": ("float", 0, 1, "Min share of positive years", "From the daily PnL of the finalist."),
    "guard.max_top_year_share": ("float", 0.2, 1, "Max profit share of one year", "Above this, one year carries the result."),
    "guard.min_expected_retention": ("float", -1, 1, "Min expected OS / IS sharpe", "Estimated from your own submitted alphas with out-of-sample results."),
    "guard.max_operators": ("int", 2, 40, "Max operators (research)", "Simpler expressions have fewer ways to fit noise."),
    "robustness.enabled": ("bool", None, None, "Robustness check", "Stress tests and a final verdict before you submit an alpha by hand. Its test simulations run before everything else in the queue."),
    "robustness.auto.enabled": ("bool", None, None, "Robustness: check finalists by itself", "Every finalist of the agent is checked without your asking, the best first. OFF = only the alpha ids you paste."),
    "robustness.auto.min_sharpe": ("float", 0, 10, "Robustness: min Sharpe for an automatic check", "Only finalists with at least this in-sample Sharpe are checked by themselves. 0 = every finalist."),
    "robustness.auto.per_day": ("int", 0, 200, "Robustness: automatic checks per day", "Each check costs up to the number of test simulations below, taken from the daily limit."),
    "robustness.auto.fill_per_day": ("int", 0, 50, "Robustness: checks on a day without finalists", "When the agent has no finalist, up to this many automatic checks a day go to the best alphas that came close: its near-finalists first, then your own unsubmitted alphas without a failed check. 0 = finalists only."),
    "robustness.max_sims": ("int", 0, 40, "Robustness: test simulations per alpha", "The posts suggest roughly 10 to 20. Tests over this number are left out, the least telling first. 0 = only the tests that need no simulation."),
    "robustness.llm.enabled": ("bool", None, None, "Robustness: LLM gives the final verdict", "The LLM reads the scorecard and may be more careful than the rules, never less. OFF = the rule verdict is final."),
    "robustness.llm.max_calls_per_day": ("int", 0, 500, "Robustness: LLM verdicts per day", "Its own number, apart from the AI team's and the research lane's."),
    "robustness.verdict.drop_failed_groups": ("int", 1, 8, "Robustness: failed groups that mean drop", "Fails in this many different groups of tests = drop. A fail in fewer = hold."),
    "robustness.limits.rank_keep": ("float", 0, 1, "Robustness: Sharpe kept by rank(alpha)", "From the Robustness Test post: 0.5."),
    "robustness.limits.sign_keep": ("float", 0, 1, "Robustness: Sharpe kept by sign(alpha)", "From the Robustness Test post: 0.4."),
    "robustness.limits.self_os_years": ("float", 1, 5, "Robustness: self out-of-sample years", "The last years of the PnL, set apart. The post says 2 to 4."),
    "robustness.limits.os_is_sharpe": ("float", 0, 1.5, "Robustness: Sharpe kept in those years", "Sharpe of the last years as a share of the Sharpe before. From the post: 0.7."),
    "robustness.limits.super_universe_keep": ("float", 0, 1, "Robustness: Sharpe kept in the wider universe", "From the post: 0.7."),
    "robustness.limits.lag1_keep": ("float", 0, 1, "Robustness: Sharpe kept with one extra day of lag", "Below this the lag curve has a cliff: the alpha depends on exact timing. A starting value of this agent, not from the posts."),
    "robustness.limits.halves_keep": ("float", 0, 1, "Robustness: second half against first half", "Sharpe of the second half of the PnL as a share of the first. A starting value of this agent."),
    "robustness.limits.max_top_year_share": ("float", 0.2, 1, "Robustness: max profit share of one year", "Above this, one year carries the result."),
    "robustness.limits.neighbour_keep": ("float", 0, 1, "Robustness: Sharpe a changed parameter keeps", "Below this a changed window, decay, neutralization or truncation warns; the median of all decides plateau or peak."),
    "robustness.limits.turnover_min": ("float", 0, 1, "Robustness: turnover from", "The Key Metrics post suggests 5% to 25%. Outside is a warning, not a failure."),
    "robustness.limits.turnover_max": ("float", 0, 2, "Robustness: turnover to", "See above."),
    "robustness.limits.corr_max": ("float", 0, 1, "Robustness: correlation that warns", "The Key Metrics post: below 0.5, ideally under 0.3. The bar that fails is your own, in config/rules.yaml."),
    "osmosis.enabled": ("bool", None, None, "Osmosis lab", "Reads your submitted alphas and suggests which get Osmosis points, and how many. It changes nothing on BRAIN by itself."),
    "osmosis.points_per_scope": ("int", 1000, 1000000, "Osmosis: points in a scope", "From the platform's Osmosis guide: exactly 100,000 points in a scope (region x delay). Change it only if the platform changes its rule."),
    "osmosis.min_alphas": ("int", 1, 200, "Osmosis: fewest alphas with points", "From the platform's guide: at least 10 alphas in a scope."),
    "osmosis.select.max_alphas": ("int", 10, 300, "Osmosis: most alphas in a mix", "The guide says more good alphas are better. The lab stops at this number. A starting value of this agent."),
    "osmosis.select.corr_max": ("float", 0.2, 1, "Osmosis: correlation that means one idea", "Two alphas whose daily PnL moves together this much count as one idea: the better one carries the points. A starting value of this agent."),
    "osmosis.select.keep_score": ("float", 0, 1, "Osmosis: lowest score kept", "Alphas scoring under this share of the best alpha of the scope are left out."),
    "osmosis.score.investable_keep_min": ("float", 0, 1, "Osmosis: investable Sharpe that must stay", "From the guide: an alpha whose Sharpe falls by about 60% or more under investability constraints is left out (0.4 = it keeps under 40%), unless it is unique or on a different dataset."),
    "osmosis.score.turnover_high": ("float", 0, 2, "Osmosis: high turnover from", "From the guide: above 20% only with a robust investable Sharpe."),
    "osmosis.weights.max_alpha_share": ("float", 0.02, 1, "Osmosis: most points on one alpha", "As a share of the scope's points. A starting value of this agent."),
    "osmosis.weights.max_category_share": ("float", 0.1, 1, "Osmosis: most points in one data category", "The guide says: avoid concentration in a dataset or category. The number is a starting value of this agent."),
    "osmosis.weights.max_dataset_share": ("float", 0.05, 1, "Osmosis: most points on one dataset", "See above."),
    "osmosis.gradual.max_move": ("float", 0.05, 1, "Osmosis: points that may move at once", "The guide says: change gradually. When a valid allocation exists, a suggestion moves at most this share of the points. 1 = no limit."),
    "osmosis.shortlist": ("int", 20, 600, "Osmosis: alphas compared with each other", "The best alphas by score get their daily PnL read (one request each, once) and are compared. More = slower first suggestion."),
    "osmosis.llm.enabled": ("bool", None, None, "Osmosis: an LLM gives the final split", "The LLM reads the table and the allocation by the rules. It cannot break the platform's rules. OFF = the allocation by the rules is the suggestion."),
    "osmosis.llm.max_calls_per_day": ("int", 0, 100, "Osmosis: LLM calls per day", "Its own number, apart from the other labs."),
    "osmosis.apply.enabled": ("bool", None, None, "Osmosis: allow the Apply to BRAIN button", "ON = a suggestion can be written to the platform after you press the button and type the confirmation. OFF = the lab can only suggest."),
    "finalize.min_score": ("float", 0, 3, "Quality bar (score)", "1.0 = sharpe and fitness at the limits BRAIN reports. Raise it to be stricter."),
    "finalize.max_self_corr": ("float", 0, 1, "Max self-correlation (local)", "Local estimate must be below this before the platform check runs."),
    "finalize.platform_check": ("bool", None, None, "Run platform check", "Ask BRAIN for the final self / production correlation verdict."),
    "llm.ideas_per_call": ("int", 1, 30, "Ideas per Claude call", "How many new templates to request each time."),
    "superalpha.min_count": ("int", 10, 999, "SuperAlpha: min alphas selected", "A selection (limit 999) must pick at least this many alphas to be simulated."),
    "superalpha.max_count": ("int", 10, 999, "SuperAlpha: max alphas selected", "...and at most this many."),
    "superalpha.max_overlap": ("float", 0.3, 1, "SuperAlpha: max overlap", "Skip a selection whose alphas overlap an earlier one this much (Jaccard)."),
    "superalpha.max_concurrent": ("int", 1, 3, "SuperAlpha: simulations at once", "BRAIN allows three; GLB runs one at a time."),
    "superalpha.max_sims_per_day": ("int", 0, 3000, "SuperAlpha: simulations per day", "Also counted in the daily budget."),
    "superalpha.combos_per_selection": ("int", 1, 6, "SuperAlpha: combos per new selection", "Combo expressions tried on each selection that qualifies."),
    "superalpha.good_score": ("float", 0.5, 10, "SuperAlpha: good score", "min(sharpe/limit, fitness/limit) at which a result is refined and checked."),
    "superalpha.checks_per_day": ("int", 0, 200, "SuperAlpha: platform checks per day", "Correlation verdicts asked for the best results."),
    "superalpha.max_llm_calls_per_day": ("int", 0, 200, "SuperAlpha: LLM calls per day", "LLM plans for new selections and combos."),
    "superalpha.use_llm": ("bool", None, None, "SuperAlpha: use the LLM", "Off = history, grammar and mutations only."),
    "explorer.enabled": ("bool", None, None, "Explorer lane", "First looks at data fields the agent never simulated: one per name family, the least-explored data category first."),
    "explorer.paid_share": ("float", 0, 1, "Explorer: share of the daily limit", "Counted simulations kept for first looks at new fields. Free simulations (fields with Alphas = 0) come on top."),
    "explorer.hit_score": ("float", 0.1, 2, "Explorer: score that counts as a signal", "A first look at or above this, in either direction, earns follow-ups, the rest of its name family and a note to research."),
    "explorer.family_tries": ("int", 1, 10, "Explorer: tries per quiet family", "Fields simulated from a group of similar fields before it is left alone. A signal opens the rest of the group."),
    "explorer.follow_negative": ("bool", None, None, "Explorer: try the opposite sign", "A strongly negative first look is simulated once more with the sign turned."),
    "explorer.scout": ("bool", None, None, "Explorer: scout sibling universes", "Free first looks in other universes of the same region, once the platform's own count has shown that free simulations are not counted. A signal there is confirmed in your universe."),
    "scheduler.enabled": ("bool", None, None, "Scheduler", "Paces counted simulations over the day, gives idle slots to free simulations and keeps every lane's queue filled."),
    "scheduler.paid_finish_by": ("float", 0.3, 1, "Scheduler: finish the daily limit by", "Share of the day by which the counted simulations should be used. Lower = earlier, with more room for free simulations afterwards."),
    "scheduler.min_free_slots": ("int", 0, 8, "Scheduler: slots kept for free simulations", "Slots that run free simulations even while counted work is waiting (only when free candidates are queued)."),
    "quota.free_unverified_per_day": ("int", 0, 20000, "Free simulations per day before proof", "Cap per universe until the platform's own count has shown that these simulations are not counted."),
    "quota.free_checked_by_me": ("bool", None, None, "I checked: free simulations are not counted", "Turn on after you compared the simulation counter on the platform before and after a run of free simulations. Lifts the daily cap above and lets the explorer scout sibling universes. Leave off when the agent verifies it by itself (it does when the platform sends its daily-limit header)."),
    "quota.free_auto_refresh": ("bool", None, None, "Refresh the free-field list by itself", "Downloads the data-field counts again in the background (one universe at a time) when the list of Alphas = 0 fields is old."),
    "analyst.enabled": ("bool", None, None, "Error analyst", "Stops expressions that cannot run (wrong field type, unknown attribute, ...) before they are simulated, and learns new rules from failures."),
    "memory.enabled": ("bool", None, None, "Idea memory", "An idea that was weak once is not simulated again with other numbers of the same size."),
    "research.revisit_backoff": ("bool", None, None, "Research: wait longer before a revisit", "Each visit to a dataset doubles the days before the next one, unless the last session held up or the explorer found something new there."),
    "research.rotate_fields": ("bool", None, None, "Research: show fields it has not seen", "Fields already tried without a signal leave the shortlist, so each session works on new ones."),
}


def deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def get_path(cfg: dict[str, Any], path: str, default: Any = None) -> Any:
    node: Any = cfg
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def set_path(cfg: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    node = cfg
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def coerce(path: str, value: Any) -> Any:
    """Validate one dashboard edit; raises ValueError with a readable message."""
    if path not in EDITABLE:
        raise ValueError(f"{path} cannot be changed from the dashboard")
    kind, lo, hi, label, _ = EDITABLE[path]
    if kind == "bool":
        if isinstance(value, bool):
            return value
        if str(value).lower() in ("true", "1", "yes", "on"):
            return True
        if str(value).lower() in ("false", "0", "no", "off"):
            return False
        raise ValueError(f"{label}: expected on or off")
    try:
        number = int(value) if kind == "int" else float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label}: expected a number") from None
    if kind == "int" and float(value) != number:
        raise ValueError(f"{label}: expected a whole number")
    if (lo is not None and number < lo) or (hi is not None and number > hi):
        raise ValueError(f"{label}: must be between {lo:g} and {hi:g}")
    return number


def load_rules(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """config/rules.yaml (owner's rules; values copied from the platform docs are marked there)."""
    path = root / "config" / "rules.yaml"
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}


def load_file(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    path = root / "config" / "agent.yaml"
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def load_overrides(conn: sqlite3.Connection | None) -> dict[str, Any]:
    if conn is None:
        return {}
    try:
        row = conn.execute("SELECT value FROM agent_state WHERE key = 'overrides'").fetchone()
    except sqlite3.OperationalError:
        return {}
    return json.loads(row[0]) if row and row[0] else {}


def load_agent_config(conn: sqlite3.Connection | None = None, root: Path = PROJECT_ROOT) -> dict[str, Any]:
    cfg = load_file(root)
    for path, value in load_overrides(conn).items():
        set_path(cfg, path, value)
    return cfg
