"""Cross-module explainability summary for the fusion engine and dashboard."""

from src.fusion.risk_engine import compute_fused_risk


def build_fusion_report(
    outputs: list[dict],
    weights: dict[str, float] | None = None,
) -> dict:
    """Run risk fusion and rank the top contributing reasons across active modules."""
    summary = compute_fused_risk(outputs=outputs, weights=weights)
    contributions = summary.get("contributions", {})

    # Rank modules from highest risk contribution to lowest
    ranked_modules = sorted(contributions.items(), key=lambda item: item[1], reverse=True)
    driver_rows = []
    for mod_name, contrib in ranked_modules:
        matching = next((m for m in outputs if m.get("module") == mod_name), {})
        reasons = matching.get("explanation", ["No explanation provided"])
        driver_rows.append(
            {
                "module": mod_name,
                "risk_score": matching.get("risk_score", 0.0),
                "confidence": matching.get("confidence", 0.0),
                "weight": summary["normalized_weights"].get(mod_name, 0.0),
                "weighted_contribution": contrib,
                "primary_reason": reasons[0] if reasons else "",
            }
        )

    summary["driver_breakdown"] = driver_rows
    return summary


if __name__ == "__main__":
    from src.fusion.normalization import get_m1_output, get_m2_output, get_m3_output, get_m4_output
    sample = [get_m1_output(), get_m2_output(), get_m3_output(), get_m4_output()]
    print("Fusion Report:", build_fusion_report(sample))
