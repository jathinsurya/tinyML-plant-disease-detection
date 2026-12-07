"""
Fallback / Secondary Analysis — stub (Module F)
------------------------------------------------
Called only when the primary classifier's confidence is below threshold.

Right now this returns a clearly-labeled placeholder response so the
pipeline and dashboard can display the "escalated to secondary analysis"
state end-to-end. Swap in a real vision-AI API call here later — keep the
same return shape so nothing downstream (app.py, dashboard) needs to change.

IMPORTANT (per project guidelines): never present this as a guaranteed
diagnosis. Always return it as "possible condition" / "further inspection
recommended" language.
"""


def run_fallback_analysis(image_path: str, primary_guess: str):
    """
    Returns a dict describing the secondary analysis result.
    Replace the body with a real API call (e.g. a vision-AI service) when ready.
    """
    return {
        "note": "Secondary analysis (placeholder) — not a guaranteed diagnosis.",
        "possible_condition": primary_guess,
        "recommendation": "Further inspection recommended. Recapture in better lighting if possible.",
        "source": "secondary_ai_stub",
    }
