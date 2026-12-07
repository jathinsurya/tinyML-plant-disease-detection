"""
Treatment & Care Database — Module F extension
------------------------------------------------
Local, offline, instant lookup of general care information for each
disease class the model can predict. This is the FIRST source checked
(see treatment_lookup.py) — fast, works with no internet, and demo-safe.

IMPORTANT — SCOPE AND LANGUAGE:
  This is general agricultural information compiled for a student/academic
  prototype, NOT a prescription and NOT a substitute for a professional
  agronomist or extension service. Every entry is deliberately phrased as
  "commonly recommended" / "general guidance" rather than instructions to
  follow — see the project brief's "Do not overpromise" section (no
  "guaranteed", no definitive medical/agricultural authority).

  Product names given under "chemical_treatment" are examples of ACTIVE
  INGREDIENT CLASSES commonly used for that disease (e.g. "copper-based
  fungicides"), not brand endorsements or dosage instructions — actual
  product choice, dosage, and timing should follow the label and local
  agricultural extension guidance, which vary by region and regulation.

Each entry:
    cause               - what causes it (pathogen/environmental)
    symptoms            - what it looks like, for the user to visually confirm
    organic_treatment   - non-chemical / low-intervention options
    chemical_treatment  - commonly used chemical control classes (general, not dosed)
    prevention          - cultural practices to avoid recurrence
    severity            - rough urgency indicator for the dashboard UI
"""

TREATMENT_DB = {
    "Healthy": {
        "severity": "none",
        "cause": "No disease detected in this image.",
        "symptoms": "Leaf shows normal green coloration with no visible lesions, spots, or wilting.",
        "organic_treatment": [
            "No treatment needed.",
            "Continue routine monitoring — check leaves weekly for early signs of stress or disease.",
        ],
        "chemical_treatment": [],
        "prevention": [
            "Maintain consistent watering at the soil level (avoid wetting foliage, which encourages fungal growth).",
            "Ensure good air circulation between plants — avoid overcrowding.",
            "Rotate crops each season if growing in the same soil (avoid planting tomatoes in the same spot as last year).",
        ],
    },

    "Early_Blight": {
        "severity": "moderate",
        "cause": "Fungal pathogen (Alternaria solani), typically favored by warm, humid conditions and stressed plants.",
        "symptoms": "Dark brown spots with concentric 'target-ring' patterns, usually starting on older/lower leaves first; yellowing around spots.",
        "organic_treatment": [
            "Remove and destroy affected leaves promptly — do not compost them (this can spread spores).",
            "Apply neem oil or a copper-based organic fungicide spray, following label instructions for interval and rate.",
            "Improve airflow by pruning lower foliage and spacing plants further apart.",
        ],
        "chemical_treatment": [
            "Chlorothalonil-based fungicides are commonly used for early blight control.",
            "Mancozeb-based fungicides are another commonly used option.",
            "Always follow the product label for application rate, timing, and pre-harvest interval — these vary by product and region.",
        ],
        "prevention": [
            "Water at the base of the plant, early in the day, so foliage dries quickly.",
            "Mulch around the base to reduce soil splash onto lower leaves (a common infection route).",
            "Rotate with non-solanaceous crops (avoid tomato/potato/pepper in the same bed each year).",
        ],
    },

    "Late_Blight": {
        "severity": "high",
        "cause": "Oomycete pathogen (Phytophthora infestans) — spreads rapidly in cool, wet weather and can devastate a crop within days if untreated.",
        "symptoms": "Large, irregular water-soaked dark green to brown blotches, often with pale green-yellow borders; white fuzzy growth on the underside of leaves in humid conditions.",
        "organic_treatment": [
            "Remove and destroy infected plants immediately — late blight spreads fast and aggressively, unlike early blight.",
            "Copper-based organic fungicides can help slow spread if caught very early, but are less effective once established.",
            "Avoid overhead watering entirely during outbreaks.",
        ],
        "chemical_treatment": [
            "Chlorothalonil or mancozeb-based fungicides are commonly used, applied preventatively before an outbreak in high-risk weather.",
            "In severe/commercial cases, systemic fungicides are often used under agricultural extension guidance — this is beyond home/small-grower scope.",
            "Given how fast late blight spreads, prompt consultation with a local agricultural extension office is strongly advised for anything beyond a few affected plants.",
        ],
        "prevention": [
            "Avoid overhead irrigation and working with plants when foliage is wet.",
            "Space plants for good airflow; stake/cage to keep foliage off the ground.",
            "Monitor local blight forecasts if available — late blight outbreaks are often regionally tracked.",
        ],
    },

    "Leaf_Mold": {
        "severity": "moderate",
        "cause": "Fungal pathogen (Passalora fulva / Cladosporium fulvum) — thrives in high humidity (>85%) and poor ventilation, especially common in greenhouse settings.",
        "symptoms": "Pale green-yellow spots on the upper leaf surface, with a corresponding olive-green to grayish-purple fuzzy mold visible on the underside.",
        "organic_treatment": [
            "Improve ventilation immediately — this disease is strongly humidity-driven and often resolves with better airflow alone.",
            "Remove heavily affected leaves to reduce spore load.",
            "Neem oil or potassium bicarbonate sprays are commonly used as organic options.",
        ],
        "chemical_treatment": [
            "Chlorothalonil-based fungicides are commonly used if cultural control (ventilation) isn't sufficient.",
            "Copper-based fungicides are another commonly used option.",
            "Always follow the product label for application rate, timing, and pre-harvest interval.",
        ],
        "prevention": [
            "Reduce humidity around plants — increase spacing, use fans in greenhouse/indoor settings.",
            "Water at the base, not on foliage.",
            "Choose leaf-mold-resistant tomato varieties where available for future plantings.",
        ],
    },
}


def get_local_treatment(disease_name: str):
    """
    Returns the treatment info dict for a given disease name, or None if
    not found locally (caller should fall back to web lookup — see
    treatment_lookup.py).
    """
    # Normalize: dashboard/classifier use "Early Blight" (space), DB keys use "Early_Blight" (underscore)
    normalized = disease_name.strip().replace(" ", "_")
    return TREATMENT_DB.get(normalized)
