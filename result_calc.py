import math
from typing import List, Dict, Any

def calculate_final_probabilities(
    birdnet_results: List[Dict[str, Any]],
    artportalen_records: List[Dict[str, Any]],
    w1: float = 0.7,
    w2: float = 0.3,
    max_expected_count: int = 500,
) -> List[Dict[str, Any]]:
    # Convert the Artportalen list into a dictionary for fast lookup.
    # Note: the matching key should be the queried name or taxonId.
    # We expect artportalen_records to include a "matched_scientific_name" field.
    ap_counts: Dict[str, int] = {}
    for record in artportalen_records:
        # Ensure we can map record["taxonId"] back to a name,
        # or attach the queried name when calling the API.
        name = record.get("matched_scientific_name", "Unknown")
        ap_counts[name] = record.get("observationCount", 0)

    final_results = []

    for bird in birdnet_results:
        name = bird.get("scientific_name") or bird.get("common_name")

        # S_audio: original BirdNET confidence score (0.0 ~ 1.0)
        s_audio = float(bird.get("confidence", 0.0))

        # Get local observation count for this bird; default to 0 if missing.
        count = ap_counts.get(name, 0)

        # S_geo: compute geographic score (0.0 ~ 1.0)
        if count == 0:
            s_geo = 0.0
        else:
            # Use logarithmic smoothing so very large counts do not dominate excessively.
            # math.log1p(x) is equivalent to math.log(1 + x).
            score = math.log1p(count) / math.log1p(max_expected_count)
            s_geo = min(1.0, score)

        # Compute the final blended score.
        s_final = (w1 * s_audio) + (w2 * s_geo)

        final_results.append({
            "name": name,
            "s_audio": round(s_audio, 3),
            "local_count": count,
            "s_geo": round(s_geo, 3),
            "s_final": round(s_final, 3)
        })

    # Sort by final score.
    final_results.sort(key=lambda x: x["s_final"], reverse=True)

    return final_results