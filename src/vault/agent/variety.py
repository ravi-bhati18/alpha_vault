"""Variety: every installation researches in its own order.

Many people run this program. Two of them with similar accounts would otherwise look at the same data fields
in the same order with the same forms, find the same alphas and end up correlated with each other, which is
worth nothing to either. So an installation draws one random number the first time it runs (kept in
`agent_state`, never sent anywhere) and derives stable preferences from it:

- a taste per data category, dataset, name family and form: a multiplier between 1 / (1 + strength) and
  1 + strength on the weights the lanes already use, so the evidence still decides and the taste only
  breaks the symmetry between installations;
- a place in line per data field, where the lanes used to take "the one with the highest coverage";
- two research angles per LLM session, so two installations asking about the same dataset get different
  hypotheses.

Tastes drift: every `variety.rotate_days` they are drawn afresh, so no installation avoids a kind of data
for ever. Everything here is off unless `variety.enabled` is true (config/agent.yaml).
"""

from __future__ import annotations

import hashlib
import math
import secrets
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from vault.agent.engine import Engine

STATE_KEY = "variety_seed"

# Angles a researcher can start from. General finance, nobody's private idea.
LENSES: tuple[str, ...] = (
    "under-reaction: information the market prices in slowly",
    "over-reaction: extreme moves that partly reverse",
    "risk premium: a reward for carrying a risk most investors avoid",
    "limits to arbitrage: effects that are stronger where trading is hard or costly",
    "attention: events and numbers few investors look at",
    "flows: buying or selling that is forced or does not care about the price",
    "quality: how durable the business behind the numbers is",
    "surprises: changes against what was expected, not levels",
    "disagreement: how far market participants are apart, and what follows when they converge",
    "relative value inside a peer group (industry, size or country)",
    "conditioning: one signal that only works when a second one is in a certain state",
    "persistence: how long an effect lasts and what makes it fade",
    "seasonality and calendar timing of when information arrives",
    "crowding: what happens to a signal many investors already hold",
)


class Variety:
    def __init__(self, engine: "Engine"):
        self.e = engine
        self._seed: str | None = None

    def c(self, key: str, default: Any) -> Any:
        return self.e.c(f"variety.{key}", default)

    @property
    def on(self) -> bool:
        return bool(self.c("enabled", False))

    def seed(self) -> str:
        """This installation's random number, drawn once."""
        if self._seed is None:
            found = self.e.get_state(STATE_KEY)
            if not found:
                found = secrets.token_hex(16)
                self.e.set_state(STATE_KEY, found)
            self._seed = found
        return self._seed

    def _period(self) -> int:
        days = int(self.c("rotate_days", 30) or 0)
        return self.e.now().toordinal() // days if days > 0 else 0

    def u(self, *parts: Any, drift: bool = False) -> float:
        """A number in [0, 1) that is the same every time here and different on another installation."""
        text = "|".join([self.seed(), str(self._period()) if drift else "", *map(str, parts)])
        return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") / 2.0 ** 64

    def taste(self, kind: str, name: Any) -> float:
        """Multiplier for a weight; 1.0 when variety is off."""
        if not self.on or name is None:
            return 1.0
        strength = max(float(self.c("strength", 0.6)), 0.0)
        return math.exp((2.0 * self.u("taste", kind, name, drift=True) - 1.0) * math.log1p(strength))

    def place(self, kind: str, name: Any) -> float:
        """Place in line among equals (lower comes first); 0.0 when variety is off, so the old order stays."""
        return self.u("place", kind, name) if self.on else 0.0

    def lenses(self, *parts: Any, k: int = 2) -> list[str]:
        """k research angles for one LLM session; none when variety is off."""
        if not self.on or k <= 0:
            return []
        order = sorted(LENSES, key=lambda lens: self.u("lens", lens, *parts))
        return order[:k]

    def sample(self, items: Sequence[Any], weights: Sequence[float], k: int) -> list[Any]:
        """k items without replacement, drawn with the engine's own random generator by weight."""
        left, w, out = list(items), [max(float(x), 0.0) for x in weights], []
        while left and len(out) < k:
            if not any(w):
                w = [1.0] * len(left)
            i = self.e.rng.choices(range(len(left)), weights=w, k=1)[0]
            out.append(left.pop(i))
            w.pop(i)
        return out
