"""Your research style, learned from your own alphas.

Three things are built from the alphas in the vault (`vault style build`, also at agent start when
the vault has changed):

1. Pattern library (`style_patterns`): every single-statement expression with its data fields
   replaced by slots ({x}, {y}) is a *pattern*. Each pattern carries how often it reached the bar
   in your own simulations, on which kinds of data and in which regions, and the settings you used
   with it when it worked.
2. Field records (`field_records`): per data field and region, how often your alphas on it reached
   the bar, plus the field's name family ("stem") and kind of data.
3. A scoring model (`data/models/style_model.json`): logistic regression on your alphas that
   estimates the chance a new expression reaches the bar, from its pattern, pattern family, region,
   data category, dataset, kind of field, field family and settings. The agent simulates the queue
   best first and skips very unlikely candidates in the style lane.

Rates are computed only on the newest `alphas.recent_count` alphas (by creation date), which the
sync stores completely. Older alphas were synced only when their Sharpe was high, so including them
would make every rate look better than it is. The bar is `style.good_score` on the same scale as
the agent's score: min(sharpe / LOW_SHARPE limit, fitness / LOW_FITNESS limit), with the limits the
platform reports on your alphas.
"""

from __future__ import annotations

import json
import logging
import math
import random
import re
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

from vault.agent.playbook import guess_kind
from vault.analysis.expr import parse
from vault.config import PROJECT_ROOT
from vault.storage.db import Transaction

logger = logging.getLogger(__name__)

HELPER_FIELDS = {"close", "open", "high", "low", "vwap", "volume", "adv20", "returns", "cap", "sharesout"}
SLOT_NAMES = ("x", "y", "z")
MODEL_PATH = PROJECT_ROOT / "data" / "models" / "style_model.json"
_NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")


def stem(field_id: str) -> str:
    return re.sub(r"\d+", "#", field_id)


def family(template: str) -> str:
    """Pattern with numbers blanked: windows and constants do not make a new idea."""
    return _NUM.sub("N", template)


def templatize(code: str, slots: list[str]) -> str | None:
    """Expression -> pattern with the data fields replaced by {x}, {y}, {z} (first use first)."""
    text = " ".join((code or "").split())
    if not text or ";" in text or not slots or len(slots) > len(SLOT_NAMES):
        return None
    if "{" in text or "}" in text:
        return None
    order = sorted(slots, key=lambda f: (m.start() if (m := re.search(rf"(?<![\w.]){re.escape(f)}(?![\w(])", text)) else 10**9))
    for name, field in zip(SLOT_NAMES, order):
        text = re.sub(rf"(?<![\w.]){re.escape(field)}(?![\w(])", "{" + name + "}", text)
    text = re.sub(r"\s*([(),=+\-*/<>?:])\s*", r"\1", text)      # canonical spacing
    return text.replace(",", ", ")


def fill(template: str, fields: list[str]) -> str:
    out = template
    for name, field in zip(SLOT_NAMES, fields):
        out = out.replace("{" + name + "}", field)
    return out


def platform_limits(conn: sqlite3.Connection) -> dict[int, tuple[float, float]]:
    """Most common LOW_SHARPE / LOW_FITNESS limits per delay, as reported on your alphas."""
    out = {}
    for delay, in conn.execute("SELECT DISTINCT delay FROM alphas WHERE delay IS NOT NULL").fetchall():
        pair = []
        for name, default in (("LOW_SHARPE", 1.58), ("LOW_FITNESS", 1.0)):
            row = conn.execute("SELECT k.limit_value FROM alpha_checks k JOIN alphas a USING (alpha_id) WHERE k.name = ? "
                               "AND a.delay = ? AND k.limit_value IS NOT NULL GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 1",
                               (name, delay)).fetchone()
            pair.append(float(row[0]) if row and row[0] else default)
        out[int(delay)] = (pair[0], pair[1])
    return out


def score_of(sharpe: float | None, fitness: float | None, limits: tuple[float, float]) -> float | None:
    if sharpe is None:
        return None
    parts = [sharpe / limits[0]]
    if fitness is not None:
        parts.append(fitness / limits[1])
    return min(parts)


def decay_bucket(decay: Any) -> str:
    try:
        d = int(decay)
    except (TypeError, ValueError):
        return "?"
    return "0" if d == 0 else "1-4" if d <= 4 else "5-10" if d <= 10 else "11+"


# -- scoring model -------------------------------------------------------------------------------

def features(template: str | None, region: str, delay: Any, universe: str | None, categories: Iterable[str],
             datasets: Iterable[str], kinds: Iterable[str], fields: Iterable[str], neutralization: str | None,
             decay: Any) -> list[str]:
    fam = family(template) if template else "none"
    out = [f"fam={fam}", f"region={region}", f"delay={delay}", f"univ={region}/{universe}", f"neut={neutralization}",
           f"decay={decay_bucket(decay)}", f"fam*region={fam}|{region}", f"fam*neut={fam}|{neutralization}"]
    if template:
        out.append(f"tpl={template}")
    for c in set(categories):
        out += [f"cat={c}", f"cat*region={c}|{region}"]
    for d in set(datasets):
        out += [f"ds={d}|{region}"]
    for k in set(kinds):
        out += [f"kind={k}", f"fam*kind={fam}|{k}", f"kind*region={k}|{region}"]
    for f in set(fields):
        out += [f"fld={f}|{region}", f"stem={stem(f)}|{region}"]
    return out


class StyleModel:
    def __init__(self, weights: dict[str, float] | None = None, bias: float = 0.0, meta: dict[str, Any] | None = None):
        self.w = weights or {}
        self.b = bias
        self.meta = meta or {}

    @property
    def ready(self) -> bool:
        return bool(self.w)

    def predict(self, feats: list[str]) -> float:
        z = self.b + sum(self.w.get(f, 0.0) for f in feats)
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

    def explain(self, feats: list[str], top: int = 4) -> list[tuple[str, float]]:
        parts = sorted(((f, self.w[f]) for f in feats if f in self.w), key=lambda x: -abs(x[1]))
        return [(f, round(v, 2)) for f, v in parts[:top]]

    @classmethod
    def train(cls, rows: list[tuple[list[str], int]], epochs: int = 4, lr: float = 0.1, l2: float = 1e-4,
              seed: int = 7) -> "StyleModel":
        """Logistic regression, AdaGrad, L2 on touched weights. Features are binary indicators."""
        rng = random.Random(seed)
        base = sum(y for _, y in rows) / max(len(rows), 1)
        base = min(max(base, 1e-4), 1 - 1e-4)
        model = cls(bias=math.log(base / (1 - base)))
        g2: dict[str, float] = defaultdict(lambda: 1e-8)
        order = list(range(len(rows)))
        for _ in range(epochs):
            rng.shuffle(order)
            for i in order:
                feats, y = rows[i]
                err = model.predict(feats) - y
                for f in feats:
                    w = model.w.get(f, 0.0)
                    grad = err + l2 * w
                    g2[f] += grad * grad
                    model.w[f] = w - lr * grad / math.sqrt(g2[f])
        model.w = {f: round(v, 4) for f, v in model.w.items() if abs(v) >= 0.005}
        return model

    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"bias": self.b, "meta": self.meta, "weights": self.w}), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "StyleModel":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        return cls(data.get("weights") or {}, float(data.get("bias") or 0.0), data.get("meta") or {})


def auc(scored: list[tuple[float, int]]) -> float | None:
    pos = sum(y for _, y in scored)
    neg = len(scored) - pos
    if not pos or not neg:
        return None
    ranked = sorted(scored, key=lambda t: t[0])
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j + 1 < len(ranked) and ranked[j + 1][0] == ranked[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        rank_sum += avg * sum(y for _, y in ranked[i:j + 1])
        i = j + 1
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


# -- build -----------------------------------------------------------------------------------------

# Your style is learned from alphas you made: the agent's own simulations are left out (unless you
# submitted one), or the agent would end up learning from itself.
MINE = ("(alpha_id NOT IN (SELECT alpha_id FROM agent_candidates WHERE alpha_id IS NOT NULL) "
        "OR date_submitted IS NOT NULL)")


def _window_start(conn: sqlite3.Connection, recent: int) -> str:
    row = conn.execute(f"SELECT date_created FROM alphas WHERE type = 'REGULAR' AND date_created IS NOT NULL AND {MINE} "
                       "ORDER BY date_created DESC LIMIT 1 OFFSET ?", (max(recent - 1, 0),)).fetchone()
    return row[0] if row else ""


def build(conn: sqlite3.Connection, cfg: dict[str, Any] | None = None, echo: Callable[[str], None] = lambda _m: None,
          model_path: Path = MODEL_PATH, recent_count: int = 50000) -> dict[str, Any]:
    cfg = cfg or {}
    good_score = float(cfg.get("good_score", 1.0))
    shrink = float(cfg.get("shrink", 10.0))
    started = time.monotonic()
    limits = platform_limits(conn)
    since = _window_start(conn, recent_count)
    category = dict(conn.execute("SELECT DISTINCT dataset_id, category_id FROM datasets").fetchall())
    descriptions: dict[tuple[str, str], str] = {}
    for field_id, region, description in conn.execute(
            "SELECT DISTINCT af.field_id, af.region, d.description FROM alpha_datafields af JOIN datafields d "
            "ON d.field_id = af.field_id AND d.region = af.region AND d.delay = af.delay WHERE af.part = 'regular'"):
        descriptions.setdefault((field_id, region), description or "")
    slots: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for alpha_id, field_id, field_type, dataset_id in conn.execute(
            "SELECT alpha_id, field_id, field_type, dataset_id FROM alpha_datafields WHERE part = 'regular' "
            "AND field_type IN ('MATRIX', 'VECTOR') AND dataset_id IS NOT NULL"):
        if field_id not in HELPER_FIELDS:
            slots[alpha_id].append((field_id, field_type, dataset_id))
    echo(f"reading alphas (rates from alphas created since {since[:10] or 'the start'}) ...")

    pats: dict[str, dict[str, Any]] = {}
    fam_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    frec: dict[tuple[str, str, int], dict[str, Any]] = {}
    rows_for_model: list[tuple[str, list[str], int]] = []
    kind_cache: dict[tuple[str, str], str] = {}
    n_alphas = n_window = 0
    for (alpha_id, code, region, delay, universe, sharpe, fitness, neut, decay, created, submitted,
         n_ops) in conn.execute(
            "SELECT alpha_id, regular_code, region, delay, universe, is_sharpe, is_fitness, neutralization, decay, "
            f"date_created, date_submitted, operator_count FROM alphas WHERE type = 'REGULAR' AND regular_code IS NOT NULL "
            f"AND {MINE}"):
        n_alphas += 1
        used = slots.get(alpha_id) or []
        if not used:
            continue
        in_window = bool(created and created >= since)
        s = score_of(sharpe, fitness, limits.get(int(delay or 1), (1.58, 1.0)))
        good = int(s is not None and s >= good_score)
        fields = sorted({f for f, _, _ in used})
        kinds = []
        for field_id, _, dataset_id in used:
            key = (field_id, region)
            if key not in kind_cache:
                kind_cache[key] = guess_kind(field_id, descriptions.get(key), category.get(dataset_id))
            kinds.append(kind_cache[key])
            rec = frec.setdefault((field_id, region, int(delay or 1)), {
                "n": 0, "good": 0, "n_all": 0, "submitted": 0, "best": None, "score_sum": 0.0,
                "kind": kind_cache[key], "dataset_id": dataset_id})
            rec["n_all"] += 1
            rec["submitted"] += int(submitted is not None)
            if sharpe is not None and (rec["best"] is None or sharpe > rec["best"]):
                rec["best"] = sharpe
            if in_window and s is not None:
                rec["n"] += 1
                rec["good"] += good
                rec["score_sum"] += s
        template = templatize(code, fields) if len(fields) <= 3 else None
        if template:
            fam = family(template)
            p = pats.setdefault(template, {"family": fam, "slots": len(fields), "n": 0, "good": 0, "n_all": 0,
                                           "score_sum": 0.0, "example": None, "best": -9.0,
                                           "settings": defaultdict(Counter), "regions": Counter(), "kinds": defaultdict(lambda: [0, 0]),
                                           "ops": n_ops})
            p["n_all"] += 1
            if in_window and s is not None:
                p["n"] += 1
                p["good"] += good
                p["score_sum"] += s
                fam_stats[fam][0] += 1
                fam_stats[fam][1] += good
                for k in set(kinds):
                    p["kinds"][k][0] += 1
                    p["kinds"][k][1] += good
                if good:
                    p["regions"][region] += 1
                    p["settings"][region][(neut, decay)] += 1
            if sharpe is not None and sharpe > p["best"]:
                p["best"], p["example"] = sharpe, alpha_id
        if in_window and s is not None:
            n_window += 1
            rows_for_model.append((created, features(template, region, delay, universe,
                                                     [category.get(d) or "" for _, _, d in used], [d for _, _, d in used],
                                                     kinds, fields, neut, decay), good))

    # Slot types in slot order: which slot needs a VECTOR field.
    vector_slot = re.compile(r"vec_\w+\(\{(\w)\}")
    total_rate = (sum(g for _, g in fam_stats.values()) / max(sum(n for n, _ in fam_stats.values()), 1))
    now = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())
    with Transaction(conn):
        conn.execute("DELETE FROM style_patterns")
        conn.execute("DELETE FROM field_records")
        for template, p in pats.items():
            if p["n_all"] < 2 and p["good"] == 0:
                continue
            fam_n, fam_good = fam_stats.get(p["family"], [0, 0])
            fam_rate = (fam_good + shrink * total_rate) / (fam_n + shrink)
            hit = (p["good"] + shrink * fam_rate) / (p["n"] + shrink)
            vec = set(vector_slot.findall(template))
            types = ["VECTOR" if SLOT_NAMES[i] in vec else "MATRIX" for i in range(p["slots"])]
            settings = {r: {"neutralization": c.most_common(1)[0][0][0], "decay": c.most_common(1)[0][0][1]}
                        for r, c in p["settings"].items()}
            conn.execute(
                "INSERT INTO style_patterns(template, family, slots, slot_types, n, good, n_all, hit, family_hit, mean_score, "
                "ops, example_alpha, best_sharpe, settings_json, regions_json, kinds_json, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (template, p["family"], p["slots"], json.dumps(types), p["n"], p["good"], p["n_all"], round(hit, 4),
                 round(fam_rate, 4), round(p["score_sum"] / p["n"], 3) if p["n"] else None,
                 sum(parse(fill(template, ["fx", "fy", "fz"])).operators.values()),
                 p["example"], p["best"] if p["best"] > -9 else None, json.dumps(settings), json.dumps(dict(p["regions"])),
                 json.dumps({k: v for k, v in p["kinds"].items()}), now))
        for (field_id, region, delay), r in frec.items():
            conn.execute(
                "INSERT INTO field_records(field_id, region, delay, dataset_id, kind, stem, n, good, n_all, submitted, "
                "best_sharpe, mean_score, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (field_id, region, delay, r["dataset_id"], r["kind"], stem(field_id), r["n"], r["good"], r["n_all"],
                 r["submitted"], r["best"], round(r["score_sum"] / r["n"], 3) if r["n"] else None, now))

    # Model: train on the older 90 % of the window, report how well it ranks the newest 10 %, then
    # retrain on everything.
    rows_for_model.sort(key=lambda r: r[0])
    data = [(f, y) for _, f, y in rows_for_model]
    cut = int(len(data) * 0.9)
    quality = new_field_quality = None
    if cut > 500 and len(data) - cut > 100:
        trial = StyleModel.train(data[:cut], epochs=int(cfg.get("epochs", 3)))
        quality = auc([(trial.predict(f), y) for f, y in data[cut:]])
        # The style lane works on fields you never used: how well does it rank those?
        seen = {f for feats, _ in data[:cut] for f in feats if f.startswith("fld=")}
        unseen = [(trial.predict(f), y) for f, y in data[cut:] if not any(x in seen for x in f if x.startswith("fld="))]
        new_field_quality = auc(unseen) if len(unseen) > 100 else None
    model = StyleModel.train(data, epochs=int(cfg.get("epochs", 3))) if data else StyleModel()
    base = sum(y for _, y in data) / max(len(data), 1)
    model.meta = {"built_at": now, "rows": len(data), "base_rate": round(base, 4), "holdout_auc": quality,
                  "good_score": good_score, "window_start": since, "alphas": n_alphas,
                  "new_field_auc": new_field_quality}
    if data:
        model.save(model_path)
    summary = {"alphas": n_alphas, "window_rows": n_window, "since": since, "patterns": len(pats),
               "fields": len(frec), "base_rate": base, "holdout_auc": quality, "new_field_auc": new_field_quality,
               "seconds": round(time.monotonic() - started, 1)}
    conn.execute("INSERT INTO agent_state(key, value, updated_at) VALUES ('style_built', ?, ?) "
                 "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
                 (json.dumps({**summary, "alpha_count": n_alphas}), now))
    return summary


def stale(conn: sqlite3.Connection) -> bool:
    row = conn.execute("SELECT value FROM agent_state WHERE key = 'style_built'").fetchone()
    if not row:
        return True
    built = json.loads(row[0])
    count = conn.execute(f"SELECT COUNT(*) FROM alphas WHERE type = 'REGULAR' AND regular_code IS NOT NULL "
                         f"AND {MINE}").fetchone()[0]
    return abs(count - int(built.get("alpha_count", 0))) > max(500, 0.02 * count)


# -- use -------------------------------------------------------------------------------------------

class Style:
    """Read side for the agent: patterns, field records and the model."""

    def __init__(self, conn: sqlite3.Connection, model: StyleModel | None = None, shrink: float = 10.0):
        self.conn = conn
        self.model = model if model is not None else StyleModel.load()
        self.shrink = shrink
        self._field: dict[tuple[Any, ...], Any] = {}
        self._info: dict[tuple[str, str, int, str], tuple[str, str | None, str | None] | None] = {}

    def field_info(self, field_id: str, region: str, delay: int, universe: str) -> tuple[str, str | None, str | None] | None:
        key = (field_id, region, delay, universe)
        if key not in self._info:
            row = self.conn.execute(
                "SELECT f.type, f.dataset_id, f.description, d.category_id FROM datafields f LEFT JOIN datasets d ON "
                "d.dataset_id = f.dataset_id AND d.region = f.region AND d.delay = f.delay AND d.universe = f.universe "
                "WHERE f.field_id = ? AND f.region = ? AND f.delay = ? AND f.universe = ?", (field_id, region, delay, universe)).fetchone()
            self._info[key] = (row[0], row[1], guess_kind(field_id, row[2], row[3]), row[3]) if row else None
        return self._info[key]

    def _rates(self, region: str, delay: int) -> dict[str, Any]:
        """All field records of one region / delay, loaded once."""
        key = (region, delay, "")
        if key not in self._field:
            own, stems, datasets = {}, defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
            for field_id, dataset_id, st, n, good, submitted, best in self.conn.execute(
                    "SELECT field_id, dataset_id, stem, n, good, submitted, best_sharpe FROM field_records "
                    "WHERE region = ? AND delay = ?", (region, delay)):
                own[field_id] = (n, good, submitted, best)
                stems[st][0] += n
                stems[st][1] += good
                datasets[dataset_id][0] += n
                datasets[dataset_id][1] += good
            total = [sum(v[0] for v in datasets.values()), sum(v[1] for v in datasets.values())]
            self._field[key] = {"own": own, "stems": stems, "datasets": datasets,
                                "rate": (total[1] / total[0]) if total[0] else 0.04}
        return self._field[key]

    def base_rate(self, region: str, delay: int) -> float:
        return self._rates(region, delay)["rate"]

    def record(self, field_id: str, region: str, delay: int, dataset_id: str | None = None) -> dict[str, Any]:
        """Shrunk hit rate of a field: its own record, backed by its name family and its dataset."""
        r = self._rates(region, delay)
        ds = r["datasets"].get(dataset_id) or [0, 0]
        ds_rate = (ds[1] + self.shrink * r["rate"]) / (ds[0] + self.shrink)
        fam = r["stems"].get(stem(field_id)) or [0, 0]
        fam_rate = (fam[1] + self.shrink * ds_rate) / (fam[0] + self.shrink)
        n, good, submitted, best = r["own"].get(field_id, (0, 0, 0, None))
        return {"n": n, "good": good, "rate": (good + self.shrink * fam_rate) / (n + self.shrink), "submitted": submitted,
                "best": best, "family_n": fam[0], "dataset_rate": ds_rate}

    def field_score(self, field_id: str, region: str, delay: int, dataset_id: str | None, coverage: float | None,
                    platform_alphas: int | None, in_my_book: bool, category_kept: float | None) -> tuple[float, str]:
        """0..1: how promising a field is for a NEW, uncorrelated alpha, with the reason in words."""
        rec = self.record(field_id, region, delay, dataset_id)
        own = min(1.0, rec["rate"] / max(3 * self.base_rate(region, delay), 1e-6))
        cov = max(0.0, min(1.0, coverage or 0.0))
        # Unused on the platform is not a virtue in itself (often the field is empty or odd): neutral.
        crowd = 0.5 if not platform_alphas else 1.0 - min(1.0, math.log1p(platform_alphas) / math.log1p(5000))
        novel = 0.3 if in_my_book else 1.0
        kept = 0.5 if category_kept is None else category_kept
        score = 0.35 * own + 0.15 * cov + 0.2 * crowd + 0.15 * novel + 0.15 * kept
        you = (f"you: {rec['good']}/{rec['n']} reached the bar" if rec["n"] else
               f"you: never used; its name family {rec['family_n']} recent alphas")
        reason = (f"fit {score:.2f} ({you}; coverage {cov:.2f}; {platform_alphas or 0} platform alphas"
                  f"{'; already in your submitted book' if in_my_book else ''})")
        return score, reason

    def predict(self, expression: str, settings: dict[str, Any]) -> tuple[float | None, list[str]]:
        """Chance (0..1) that this expression reaches the bar, and the features it was judged on."""
        if not self.model.ready:
            return None, []
        region, delay, universe = settings.get("region"), int(settings.get("delay", 1)), settings.get("universe")
        fields, cats, dss, kinds = [], [], [], []
        for name in parse(expression).fields:
            info = self.field_info(name, region, delay, universe)
            if not info or info[0] not in ("MATRIX", "VECTOR") or name in HELPER_FIELDS:
                continue
            fields.append(name)
            dss.append(info[1] or "")
            kinds.append(info[2] or "other")
            cats.append(info[3] or "")
        template = templatize(expression, sorted(set(fields))) if fields else None
        feats = features(template, region, delay, universe, cats, dss, kinds, fields, settings.get("neutralization"),
                         settings.get("decay"))
        return self.model.predict(feats), feats

    def patterns(self, slots: int = 1, min_n: int = 5, limit: int = 300, max_ops: int = 16) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM style_patterns WHERE slots = ? AND n >= ? AND ops <= ? ORDER BY hit DESC, n DESC LIMIT ?",
            (slots, min_n, max_ops, limit)).fetchall()

    def lines_for(self, kinds: list[str], region: str, limit: int = 8) -> list[str]:
        """Your patterns that worked on these kinds of data, for the research prompt (private)."""
        out = []
        for row in self.conn.execute("SELECT template, n, good, hit, kinds_json, regions_json FROM style_patterns "
                                     "WHERE n >= 10 ORDER BY hit DESC LIMIT 400"):
            by_kind = json.loads(row["kinds_json"] or "{}")
            hits = [(k, v) for k, v in by_kind.items() if k in kinds and v[0] >= 5]
            if not hits:
                continue
            detail = ", ".join(f"{k}: {v[1]}/{v[0]}" for k, v in hits)
            out.append(f"- {row['template']}  (your hit rate {row['hit']:.0%} over {row['n']} recent alphas; {detail})")
            if len(out) >= limit:
                break
        return out
