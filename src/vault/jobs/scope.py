"""Instrument / region / delay / universe combinations, derived from settings_options."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, order=True)
class Combo:
    instrument_type: str
    region: str
    delay: int
    universe: str

    def params(self) -> dict[str, Any]:
        return {"instrumentType": self.instrument_type, "region": self.region,
                "delay": self.delay, "universe": self.universe}

    def columns(self) -> dict[str, Any]:
        return {"instrument_type": self.instrument_type, "region": self.region,
                "delay": self.delay, "universe": self.universe}

    def key(self) -> list[Any]:
        return [self.instrument_type, self.region, self.delay, self.universe]

    def __str__(self) -> str:
        return f"{self.instrument_type}/{self.region}/D{self.delay}/{self.universe}"


class ScopeError(RuntimeError):
    pass


def matches_only(combo: "Combo", only: str | None) -> bool:
    """`only` = REGION[:DELAY[:UNIVERSE]] (case-insensitive); None matches everything."""
    if not only:
        return True
    parts = [p.strip().upper() for p in only.replace("/", ":").split(":")]
    if parts[0] and parts[0] != combo.region.upper():
        return False
    if len(parts) > 1 and parts[1] and parts[1].lstrip("D") != str(combo.delay):
        return False
    return not (len(parts) > 2 and parts[2] and parts[2] != combo.universe.upper())


def combos(conn: sqlite3.Connection, regions: list[str] | None = None, only: str | None = None) -> list[Combo]:
    """Every valid combo from OPTIONS /simulations (universe and delay are listed per region)."""
    rows = conn.execute(
        "SELECT option, instrument_type, region, value FROM settings_options "
        "WHERE option IN ('region', 'universe', 'delay')"
    ).fetchall()
    if not rows:
        raise ScopeError("settings_options is empty; run `vault sync settings` first")
    region_list = sorted({(r["instrument_type"], r["value"]) for r in rows if r["option"] == "region"})
    by_region: dict[tuple[str, str, str], set[str]] = {}
    for r in rows:
        if r["option"] in ("universe", "delay"):
            by_region.setdefault((r["option"], r["instrument_type"], r["region"]), set()).add(r["value"])
    result = []
    for instrument, region in region_list:
        if regions and region not in regions:
            continue
        for delay in by_region.get(("delay", instrument, region), set()):
            for universe in by_region.get(("universe", instrument, region), set()):
                combo = Combo(instrument, region, int(delay), universe)
                if matches_only(combo, only):
                    result.append(combo)
    return sorted(result)
