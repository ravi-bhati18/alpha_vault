"""Overfitting guard: what stands between "looks good in-sample" and "ready".

In-sample numbers are what the search optimises, so they are biased upward. Out-of-sample is
what counts. Every check here asks the same question from a different side: is this result
likely to survive outside the window it was found in?

1. Period consistency  The simulation's test period (last part of the window) is never shown to
                       the researcher or reviewer. A finalist must have an edge in BOTH parts.
2. Deflated Sharpe     The best of N tries looks good by luck alone. The Sharpe is compared with
                       the best Sharpe N unrelated tries with no edge would be expected to show.
3. Support             One lucky implementation among weak ones is not a finding: at least a few
                       implementations of the same hypothesis must agree.
4. Parameter plateau   Neighbours (windows scaled down and up, decay shifted) are simulated. A real
                       effect survives small changes; a fitted one sits on a peak.
5. Stability in time   From the daily PnL: most years positive, no single year carrying the result.
6. Other universes     The same alpha is simulated in the next smaller universe (sub-universe) and the
                       next wider one (super-universe). An effect that exists only in the universe it
                       was searched in was fitted to that universe.
7. Expected retention  Your own submitted alphas with out-of-sample results show which kinds of
                       alpha kept their Sharpe. A finalist is scored against that record.

The thresholds are this agent's preferences (config/agent.yaml, `guard:`), not BRAIN rules.
"""

from __future__ import annotations

import math
import re
import sqlite3
import statistics
from dataclasses import dataclass, field
from typing import Any

EULER = 0.5772156649015329
_NORMAL = statistics.NormalDist()


# -- 2. deflated Sharpe ------------------------------------------------------------------------

def expected_max_sharpe(trials: int, years: float) -> float:
    """Expected best annualised Sharpe among `trials` unrelated strategies that have no edge
    (Bailey and Lopez de Prado, 2014)."""
    if trials <= 1:
        return 0.0
    sigma = math.sqrt(1.0 / max(years, 0.5))
    return sigma * ((1 - EULER) * _NORMAL.inv_cdf(1 - 1.0 / trials) + EULER * _NORMAL.inv_cdf(1 - 1.0 / (trials * math.e)))


def deflated_sharpe_prob(sharpe: float, trials: int, years: float) -> float:
    """Probability that the true Sharpe is above what luck over `trials` tries would produce."""
    se = math.sqrt((1 + 0.5 * sharpe * sharpe) / max(years, 0.5))
    return _NORMAL.cdf((sharpe - expected_max_sharpe(trials, years)) / se)


# -- 1. period consistency ---------------------------------------------------------------------

def period_problem(train: float | None, test: float | None, min_test: float, min_ratio: float) -> str | None:
    if train is None or test is None:
        return None      # no split available (no test period in the settings): cannot judge
    if train <= 0:
        return f"no edge before the test period (train sharpe {train:.2f}): the result comes from the last part of the window only"
    if test < min_test:
        return f"test-period sharpe {test:.2f} is below {min_test:.2f}"
    if test / train < min_ratio:
        return f"test-period sharpe {test:.2f} is only {test / train:.0%} of the train sharpe {train:.2f}"
    return None


# -- 4. parameter plateau ----------------------------------------------------------------------

_WINDOW = re.compile(r"([,(]\s*)(\d+)(?=\s*[,)])")


def scale_windows(expression: str, factor: float) -> str:
    """Every integer argument of 5 or more (a lookback window) scaled by `factor`."""
    def swap(match: re.Match) -> str:
        value = int(match.group(2))
        if value < 5:
            return match.group(0)
        return f"{match.group(1)}{max(3, round(value * factor))}"
    out, quoted = [], False
    for part in re.split(r"('[^']*'|\"[^\"]*\")", expression):   # leave quoted arguments alone
        out.append(part if quoted else _WINDOW.sub(swap, part))
        quoted = not quoted
    return "".join(out)


def neighbours(expression: str, settings: dict[str, Any], count: int) -> list[tuple[str, dict[str, Any], str]]:
    """Small perturbations of an alpha: (expression, settings, label)."""
    out: list[tuple[str, dict[str, Any], str]] = []
    for factor, label in ((0.7, "windows x0.7"), (1.4, "windows x1.4")):
        changed = scale_windows(expression, factor)
        if changed != expression:
            out.append((changed, dict(settings), label))
    decay = settings.get("decay")
    if isinstance(decay, (int, float)):
        shifted = int(decay) + 4 if decay <= 8 else round(decay * 1.5)
        out.append((expression, {**settings, "decay": shifted}, f"decay {int(decay)} -> {shifted}"))
        if decay >= 6:
            out.append((expression, {**settings, "decay": int(decay // 2)}, f"decay {int(decay)} -> {int(decay // 2)}"))
    return out[:max(count, 0)]


def plateau_problem(base_sharpe: float, neighbour_sharpes: list[float], keep: float) -> str | None:
    if not neighbour_sharpes or base_sharpe <= 0:
        return None
    worst, middle = min(neighbour_sharpes), statistics.median(neighbour_sharpes)
    if worst <= 0:
        return f"a small parameter change flips the sign (neighbour sharpe {worst:.2f})"
    if middle / base_sharpe < keep:
        return f"neighbours keep only {middle / base_sharpe:.0%} of the sharpe (median {middle:.2f} vs {base_sharpe:.2f})"
    return None


# -- 6. other universes ------------------------------------------------------------------------

_PLAIN_UNIVERSE = re.compile(r"^TOP(\d+)$")


def universe_size(name: str | None) -> int | None:
    """Number of instruments, for universes named TOP<n>. Others (TOPSP500, MINVOL1M, ...) are not ordered."""
    match = _PLAIN_UNIVERSE.match(name or "")
    return int(match.group(1)) if match else None


def universe_neighbours(universe: str, available: Any) -> list[tuple[str, str]]:
    """[("sub-universe", name), ("super-universe", name)]: the next smaller and the next wider TOP<n>."""
    own = universe_size(universe)
    if own is None:
        return []
    sizes = sorted({(s, u) for u in available if (s := universe_size(u)) is not None and s != own})
    smaller, wider = [u for s, u in sizes if s < own], [u for s, u in sizes if s > own]
    return ([("sub-universe", smaller[-1])] if smaller else []) + ([("super-universe", wider[0])] if wider else [])


def universe_kind(universe: str, other: str) -> str:
    """How another universe relates to the alpha's own: smaller or wider when both are TOP<n>, otherwise a
    "test universe" (MINVOL1M, TOPSP500, ... cannot be ordered by name)."""
    own, size = universe_size(universe), universe_size(other)
    if own is None or size is None or own == size:
        return "test universe"
    return "sub-universe" if size < own else "super-universe"


def universe_problem(base_sharpe: float, universe: str, results: list[tuple[str, str, float]],
                     sub_factor: float, super_keep: float, test_keep: float | None = None) -> str | None:
    """`results` = (kind, universe, sharpe). Sub-universe: BRAIN's documented cutoff
    0.75 * sqrt(sub size / universe size) * sharpe, applied to a simulation in the sub-universe (BRAIN's own
    test pasteurises instead, so the numbers are close, not equal). Super-universe: my own preference.
    "test universe" = a testing universe I chose whose size the name does not tell: it must keep `test_keep`
    of the sharpe (my own preference too; None = such a universe is reported, never judged)."""
    own = universe_size(universe)
    if base_sharpe <= 0:
        return None
    for kind, name, sharpe in results:
        size = universe_size(name)
        if sharpe is None:
            continue
        sized = kind != "test universe" and own is not None and size is not None
        if not sized and (kind != "test universe" or test_keep is None):
            continue
        if sharpe <= 0:
            return f"no edge in the {kind} {name} (sharpe {sharpe:.2f}): it works in {universe} only"
        if not sized:
            cutoff = test_keep * base_sharpe
        else:
            cutoff = sub_factor * math.sqrt(size / own) * base_sharpe if kind == "sub-universe" else super_keep * base_sharpe
        if sharpe < cutoff:
            return f"sharpe {sharpe:.2f} in the {kind} {name} is below {cutoff:.2f} (it is {base_sharpe:.2f} in {universe})"
    return None


# -- 5. stability in time ----------------------------------------------------------------------

def yearly_pnl(returns: dict[str, float], min_days: int = 60) -> dict[str, float]:
    days: dict[str, int] = {}
    total: dict[str, float] = {}
    for day, value in returns.items():
        year = day[:4]
        days[year] = days.get(year, 0) + 1
        total[year] = total.get(year, 0.0) + value
    return {y: total[y] for y in sorted(total) if days[y] >= min_days}


def stability_problem(returns: dict[str, float], min_positive_share: float, max_top_share: float) -> tuple[str | None, dict[str, Any]]:
    years = yearly_pnl(returns)
    if len(years) < 4:
        return None, {"years": len(years)}
    positive = [v for v in years.values() if v > 0]
    share = len(positive) / len(years)
    top = max(positive) / sum(positive) if positive else 1.0
    facts = {"years": len(years), "positive_years": len(positive), "top_year_share": round(top, 2)}
    if share < min_positive_share:
        return f"only {len(positive)} of {len(years)} years are positive", facts
    if top > max_top_share:
        best = max(years, key=lambda y: years[y])
        return f"{top:.0%} of the profit comes from one year ({best})", facts
    return None, facts


# -- 6. expected out-of-sample retention ---------------------------------------------------------

def _bucket(value: float | None, edges: tuple[float, ...]) -> str | None:
    if value is None:
        return None
    for edge in edges:
        if value < edge:
            return f"<{edge:g}"
    return f">={edges[-1]:g}"


FEATURES: dict[str, tuple[float, ...]] = {
    "test/train sharpe": (0.4, 0.7, 1.0, 1.5),
    "test sharpe": (0.5, 1.0, 1.5, 2.0, 3.0),
    "fitness": (1.0, 1.5, 2.0, 3.0),
    "IS sharpe": (1.25, 1.58, 2.0, 2.5, 3.0),
    "turnover": (0.05, 0.1, 0.2, 0.4),
}


@dataclass
class Bucket:
    n: int = 0
    total: float = 0.0
    negative: int = 0


@dataclass
class RetentionBook:
    """What kept its Sharpe out of sample in your own submitted alphas.

    Built from `alphas.os_is_sharpe_ratio` (out-of-sample Sharpe divided by in-sample Sharpe, as
    BRAIN reports it). Each feature bucket holds the mean ratio, shrunk toward your overall mean
    so that a bucket with few alphas cannot swing the estimate."""

    n: int = 0
    mean: float = 0.0
    median: float = 0.0
    negative_share: float = 0.0
    buckets: dict[tuple[str, str], Bucket] = field(default_factory=dict)
    shrink: float = 20.0
    min_alphas: int = 150

    @classmethod
    def build(cls, conn: sqlite3.Connection) -> "RetentionBook":
        book = cls()
        rows = conn.execute(
            """SELECT a.alpha_id, a.os_is_sharpe_ratio, a.is_sharpe, a.is_fitness, a.is_turnover, a.region,
                      (SELECT sharpe FROM alpha_stats s WHERE s.alpha_id = a.alpha_id AND s.period = 'TRAIN' AND s.subset = 'all'),
                      (SELECT sharpe FROM alpha_stats s WHERE s.alpha_id = a.alpha_id AND s.period = 'TEST' AND s.subset = 'all')
               FROM alphas a WHERE a.os_is_sharpe_ratio IS NOT NULL AND +a.type = 'REGULAR' AND +a.is_sharpe > 0""").fetchall()
        # the unary plus keeps SQLite on the small index of alphas that have an out-of-sample result (migration 020)
        # instead of walking every REGULAR alpha
        if not rows:
            return book
        # data categories of these alphas only (looking them up by alpha id; the fields of every simulated
        # alpha are in the same table and reading them all took seconds)
        of_dataset: dict[str, set[str]] = {}
        for dataset_id, category in conn.execute("SELECT DISTINCT dataset_id, category_id FROM datasets"):
            of_dataset.setdefault(dataset_id, set()).add(category)
        categories: dict[str, set[str]] = {}
        ids = [row[0] for row in rows]
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            marks = ", ".join("?" for _ in chunk)
            for alpha_id, dataset_id in conn.execute(
                    f"SELECT DISTINCT alpha_id, dataset_id FROM alpha_datafields WHERE part = 'regular' AND alpha_id IN ({marks})",
                    chunk):
                categories.setdefault(alpha_id, set()).update(of_dataset.get(dataset_id, ()))
        ratios = []
        for alpha_id, ratio, sharpe, fitness, turnover, region, train, test in rows:
            ratio = max(-1.0, min(2.0, float(ratio)))      # a few extreme ratios must not dominate
            ratios.append(ratio)
            keys = book.keys(sharpe, fitness, turnover, train, test, region, categories.get(alpha_id, ()))
            for key in keys:
                b = book.buckets.setdefault(key, Bucket())
                b.n += 1
                b.total += ratio
                b.negative += ratio < 0
        book.n = len(ratios)
        book.mean = sum(ratios) / len(ratios)
        book.median = statistics.median(ratios)
        book.negative_share = sum(r < 0 for r in ratios) / len(ratios)
        return book

    @staticmethod
    def keys(sharpe: float | None, fitness: float | None, turnover: float | None, train: float | None,
             test: float | None, region: str | None, categories: Any) -> list[tuple[str, str]]:
        ratio = test / train if (train and train > 0 and test is not None) else None
        values = {"test/train sharpe": ratio, "test sharpe": test, "fitness": fitness, "IS sharpe": sharpe, "turnover": turnover}
        keys = [(name, b) for name, edges in FEATURES.items() if (b := _bucket(values[name], edges)) is not None]
        if region:
            keys.append(("region", region))
        keys += [("category", c) for c in sorted(categories or ()) if c]
        return keys

    @property
    def usable(self) -> bool:
        return self.n >= self.min_alphas

    def value(self, key: tuple[str, str]) -> float:
        b = self.buckets.get(key)
        if b is None:
            return self.mean
        return (b.total + self.shrink * self.mean) / (b.n + self.shrink)

    def negative(self, key: tuple[str, str]) -> float:
        b = self.buckets.get(key)
        if b is None:
            return self.negative_share
        return (b.negative + self.shrink * self.negative_share) / (b.n + self.shrink)

    def expect(self, **facts: Any) -> tuple[float, float] | None:
        """(expected OS/IS sharpe ratio, chance of a negative out-of-sample Sharpe) for an alpha
        with these facts: the average over the feature buckets it falls in."""
        if not self.usable:
            return None
        keys = self.keys(facts.get("sharpe"), facts.get("fitness"), facts.get("turnover"), facts.get("train"),
                         facts.get("test"), facts.get("region"), facts.get("categories"))
        by_feature: dict[str, list[tuple[float, float]]] = {}
        for key in keys:
            by_feature.setdefault(key[0], []).append((self.value(key), self.negative(key)))
        if not by_feature:
            return None
        ratio = statistics.fmean(statistics.fmean(v[0] for v in values) for values in by_feature.values())
        negative = statistics.fmean(statistics.fmean(v[1] for v in values) for values in by_feature.values())
        return ratio, negative

    def category_score(self, category: str) -> float | None:
        """0..1: how well this data category kept its Sharpe out of sample in your book."""
        if not self.usable or self.mean <= 0:
            return None
        return max(0.0, min(1.0, self.value(("category", category)) / (2 * self.mean)))

    def table(self, feature: str) -> list[tuple[str, int, float, float]]:
        rows = [(k[1], b.n, self.value(k), self.negative(k)) for k, b in self.buckets.items() if k[0] == feature and b.n >= 15]
        return sorted(rows, key=lambda r: -r[2])

    def lines(self, category: str | None = None, region: str | None = None) -> list[str]:
        """Plain facts for the research prompt."""
        if not self.usable:
            return []
        out = [f"From {self.n} of your submitted alphas with out-of-sample results: the out-of-sample Sharpe is on "
               f"average {self.mean:.0%} of the in-sample Sharpe, and {self.negative_share:.0%} turned negative."]
        for feature, label in (("fitness", "in-sample fitness"), ("test/train sharpe", "test-period Sharpe / train Sharpe"),
                               ("turnover", "turnover")):
            rows = self.table(feature)
            if len(rows) >= 2:
                best, worst = rows[0], rows[-1]
                out.append(f"- {label}: best bucket {best[0]} keeps {best[2]:.0%} ({best[3]:.0%} negative, n={best[1]}); "
                           f"worst {worst[0]} keeps {worst[2]:.0%} ({worst[3]:.0%} negative, n={worst[1]}).")
        cats = self.table("category")
        if cats:
            out.append("- by data category (kept share of Sharpe): " + ", ".join(f"{c} {v:.0%}" for c, _, v, _ in cats))
        for kind, name in (("category", category), ("region", region)):
            b = self.buckets.get((kind, name)) if name else None
            if b is not None and b.n >= 5:
                out.append(f"- this {kind} ({name}): {self.value((kind, name)):.0%} kept, "
                           f"{self.negative((kind, name)):.0%} negative, n={b.n}.")
        return out
