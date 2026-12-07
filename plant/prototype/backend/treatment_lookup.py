"""
Treatment Lookup Orchestrator
--------------------------------
Given a disease name, returns treatment/care information:
  1. Check the local database first (treatment_db.py) — instant, offline,
     detailed, and reviewed for this project's 4 known classes.
  2. If not found locally (e.g. an unfamiliar disease name came back from
     the secondary-AI fallback path in fallback.py), fall back to a web
     search and return a lightly-structured summary + source links.

Returned shape is the same either way, so app.py and the dashboard don't
need to care which path served the result:

    {
        "source": "local_database" | "web_search" | "unavailable",
        "disease": "...",
        "severity": "none" | "moderate" | "high" | "unknown",
        "cause": "...",
        "symptoms": "...",
        "organic_treatment": [...],
        "chemical_treatment": [...],
        "prevention": [...],
        "web_sources": [ {"title": ..., "url": ...}, ... ],   # only for web_search
        "disclaimer": "..."
    }

IMPORTANT: This always returns general/informational guidance, never a
"guaranteed cure" — every response carries a disclaimer, per the project
brief's "Do not overpromise" section.
"""

from treatment_db import get_local_treatment

DISCLAIMER = (
    "General information only — not a professional diagnosis or prescription. "
    "For significant or spreading outbreaks, consult a local agricultural "
    "extension office before applying any treatment."
)


def get_treatment_info(disease_name: str):
    """
    Main entry point. Returns a treatment info dict (see module docstring).
    Never raises — always returns a usable (possibly minimal) dict, so a
    failed web lookup doesn't break the /predict response.
    """
    if disease_name == "Healthy":
        local = get_local_treatment(disease_name)
        return _format_local_result(disease_name, local)

    local = get_local_treatment(disease_name)
    if local is not None:
        return _format_local_result(disease_name, local)

    # Not in local DB — try web fallback
    web_result = _web_fallback(disease_name)
    if web_result is not None:
        return web_result

    # Nothing found anywhere — return a minimal, honest "unavailable" response
    return {
        "source": "unavailable",
        "disease": disease_name,
        "severity": "unknown",
        "cause": None,
        "symptoms": None,
        "organic_treatment": [],
        "chemical_treatment": [],
        "prevention": [],
        "web_sources": [],
        "disclaimer": (
            "No treatment information available for this condition yet. "
            "Recommend consulting a local agricultural extension service."
        ),
    }


def _format_local_result(disease_name: str, local: dict):
    return {
        "source": "local_database",
        "disease": disease_name,
        "severity": local["severity"],
        "cause": local["cause"],
        "symptoms": local["symptoms"],
        "organic_treatment": local["organic_treatment"],
        "chemical_treatment": local["chemical_treatment"],
        "prevention": local["prevention"],
        "web_sources": [],
        "disclaimer": DISCLAIMER,
    }


def _web_fallback(disease_name: str):
    """
    STUB — wire this up to a real web search API if you want live coverage
    of diseases outside the local database (e.g. results returned by the
    secondary vision-AI fallback in fallback.py for an unfamiliar condition).

    Kept as an explicit stub (rather than silently failing) so it's obvious
    in code review that this is a planned extension point, not an oversight.

    To wire up a real implementation:
      - Call a search API (e.g. Bing Web Search API, SerpAPI, or similar)
        with a query like f"{disease_name} tomato plant treatment"
      - Prefer trusted agricultural sources (.edu extension sites, USDA,
        FAO) over generic results
      - Return 2-3 short source links, NOT scraped/reproduced article text
        (both for correctness — a generic web result is not a verified
        treatment guide — and to avoid any copyright concerns)
      - Keep the same disclaimer language: "possible condition",
        "general information", never "guaranteed" or "cure"

    Returns None (falls through to the "unavailable" response) until wired up.
    """
    return None
