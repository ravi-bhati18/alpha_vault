"""Read-only enforcement (hard rule 1).

Every outgoing request is checked against an explicit allowlist of (method, path) routes.
Anything not listed raises WriteBlockedError before it reaches the network. The check runs
inside GuardedSession.send, so it also covers code that bypasses BrainClient.
"""

from __future__ import annotations

import json
import re
from urllib.parse import unquote, urlsplit

import requests

_ID = r"[A-Za-z0-9_-]+"
_USER = rf"(?:self|{_ID})"

ALLOWED_ROUTES: tuple[tuple[str, str], ...] = (
    # Authentication is the only place POST / DELETE are allowed.
    ("GET", r"/authentication"),
    ("POST", r"/authentication"),
    ("DELETE", r"/authentication"),
    ("POST", r"/authentication/persona"),  # biometrics completion
    # Settings options only; POST /simulations is never allowed.
    ("OPTIONS", r"/simulations"),
    ("GET", r"/operators"),
    ("GET", r"/data-sets"),
    ("GET", rf"/data-sets/{_ID}"),
    ("GET", r"/data-fields"),
    ("GET", rf"/data-fields/{_ID}"),
    ("GET", rf"/alphas/{_ID}"),
    ("GET", rf"/alphas/{_ID}/recordsets"),
    ("GET", rf"/alphas/{_ID}/recordsets/{_ID}"),
    ("GET", rf"/alphas/{_ID}/check"),
    ("GET", rf"/alphas/{_ID}/correlations/(?:self|prod)"),
    ("GET", rf"/users/{_USER}"),
    ("GET", rf"/users/{_USER}/alphas"),
    ("GET", rf"/users/{_USER}/activities/diversity"),
    # Platform knowledge (verified 2026-11-18): Learn pages, notifications, pyramids, consultant stats.
    ("GET", r"/tutorials"),
    ("GET", rf"/tutorial-pages/{_ID}"),
    ("GET", rf"/users/{_USER}/messages"),
    ("GET", rf"/users/{_USER}/activities/(?:pyramid-multipliers|pyramid-alphas|simulations|submissions)"),
    ("GET", rf"/users/{_USER}/consultant"),
    ("GET", rf"/users/{_USER}/competitions"),
    # SuperAlpha "Run Selection": how many / which submitted alphas a selection expression picks (verified 2026-11-18).
    ("GET", r"/simulations/super-selection"),
    # Images inside Learn pages (screenshots and diagrams), e.g. /content/images/<key>/<n>/original/<file>.
    ("GET", r"/content/images/[A-Za-z0-9_=-]+/\d+/original/[A-Za-z0-9_. %()-]+"),
)

# Extra routes for the alpha agent only (owner decisions 2026-11-16 and 2026-11-18): start simulations,
# read their progress, and set the tags and description of an alpha it simulated. Submitting or
# deleting alphas stays impossible for every client, and PATCH bodies are checked (PROPERTY_KEYS).
# Owner request 2026-12-08 (Osmosis lab): a PATCH may instead carry `osmosisPoints` alone, the points of one
# submitted alpha. The lab sends it only after I pressed the apply button of a suggestion and confirmed it.
SIMULATION_ROUTES: tuple[tuple[str, str], ...] = (
    ("POST", r"/simulations"),
    ("GET", rf"/simulations/{_ID}"),
    ("PATCH", rf"/alphas/{_ID}"),
)

# The only alpha properties a PATCH may carry: tags and the descriptions (regular alpha: regular.description;
# super alpha: selection.description and combo.description).
PROPERTY_KEYS = {"tags", "regular", "selection", "combo"}
REGULAR_KEYS = {"description"}
OSMOSIS_KEY = "osmosisPoints"
OSMOSIS_MAX = 100_000       # the most points one alpha can carry (ace_lib.set_alpha_properties: 1 to 100,000)


def _compile(routes):
    return tuple((method, re.compile(rf"^{pattern}/?$")) for method, pattern in routes)


_COMPILED = _compile(ALLOWED_ROUTES)
_COMPILED_SIM = _compile(SIMULATION_ROUTES)

# Never allowed, even if a future route pattern would match by accident.
_FORBIDDEN_SEGMENTS = {"submit"}


class WriteBlockedError(RuntimeError):
    """Raised when a request would leave the read-only allowlist."""


def check_body(method: str, body: bytes | str | None) -> None:
    """A PATCH may only set tags (list of strings) and the description strings of regular / selection / combo."""
    if method.upper() != "PATCH":
        return
    try:
        data = json.loads(body.decode("utf-8") if isinstance(body, bytes) else (body or ""))
    except (ValueError, UnicodeDecodeError) as exc:
        raise WriteBlockedError("Blocked PATCH: body is not JSON") from exc
    if isinstance(data, dict) and OSMOSIS_KEY in data:
        # Osmosis points travel alone: never together with a tag, a description or anything else.
        points = data[OSMOSIS_KEY]
        if set(data) != {OSMOSIS_KEY}:
            raise WriteBlockedError("Blocked PATCH: osmosisPoints must be the only key of its request")
        if points is not None and not (type(points) is int and 1 <= points <= OSMOSIS_MAX):
            raise WriteBlockedError(f"Blocked PATCH: osmosisPoints must be a whole number from 1 to {OSMOSIS_MAX}, or null")
        return
    if not isinstance(data, dict) or not data or set(data) - PROPERTY_KEYS:
        raise WriteBlockedError(f"Blocked PATCH: only {sorted(PROPERTY_KEYS)} may be changed")
    tags = data.get("tags")
    if tags is not None and not (isinstance(tags, list) and all(isinstance(t, str) for t in tags)):
        raise WriteBlockedError("Blocked PATCH: tags must be a list of strings")
    for part in ("regular", "selection", "combo"):
        value = data.get(part)
        if value is not None and not (isinstance(value, dict) and set(value) == REGULAR_KEYS
                                      and isinstance(value.get("description"), str)):
            raise WriteBlockedError(f"Blocked PATCH: {part} may only carry a description string")


def check_request(method: str, url: str, base_url: str, allow_simulation: bool = False) -> None:
    method = method.upper()
    parts = urlsplit(url)
    base = urlsplit(base_url)
    if parts.scheme != base.scheme or parts.netloc.lower() != base.netloc.lower():
        raise WriteBlockedError(f"Blocked {method} to foreign host {parts.scheme}://{parts.netloc}")

    path = unquote(parts.path)
    if ".." in path or "//" in path or "\\" in path:
        raise WriteBlockedError(f"Blocked {method} {path}: suspicious path")
    if _FORBIDDEN_SEGMENTS & set(path.split("/")):
        raise WriteBlockedError(f"Blocked {method} {path}: forbidden endpoint")

    for allowed_method, pattern in _COMPILED + (_COMPILED_SIM if allow_simulation else ()):
        if allowed_method == method and pattern.match(path):
            return
    raise WriteBlockedError(f"Blocked {method} {path}: not in read-only allowlist")


class GuardedSession(requests.Session):
    """requests.Session that refuses non-allowlisted requests and never follows redirects."""

    def __init__(self, base_url: str, allow_simulation: bool = False):
        super().__init__()
        self.base_url = base_url
        self.allow_simulation = allow_simulation

    def send(self, request: requests.PreparedRequest, **kwargs):  # type: ignore[override]
        check_request(request.method or "", request.url or "", self.base_url, self.allow_simulation)
        check_body(request.method or "", request.body)
        kwargs["allow_redirects"] = False
        return super().send(request, **kwargs)
