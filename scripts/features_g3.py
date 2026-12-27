"""Separate precise discontinuities from change-of-environment suggestions."""
import numpy as np

from features_g2 import analyze


def suppress(points, spacing):
    kept = {}
    for p in sorted(points, key=lambda row: (-row["score"], row["sample"])):
        bucket = p["sample"] // spacing
        if all(abs(p["sample"] - kept[j]["sample"]) >= spacing
               for j in (bucket - 1, bucket, bucket + 1) if j in kept):
            kept[bucket] = p
    return sorted(kept.values(), key=lambda row: row["sample"])


def scan_g3(y, rate, merge_s):
    """Run both channels before suppression. Only step scores enter detection."""
    if not 8000 <= rate <= 192000 or len(y) < rate // 2 or not np.isfinite(y).all():
        raise ValueError("Expected finite audio, 8–192 kHz, at least 0.5 seconds")
    steps, hints = [], []
    for start in range(0, len(y), 15 * rate):
        end = min(len(y), start + 15 * rate)
        offset = max(0, start - 2 * rate)
        for p in analyze(y[offset:end + 2 * rate], rate, offset, len(y)):
            if not start <= p["sample"] < end:
                continue
            if p["background_change"] >= .5:
                hints.append(dict(sample=p["sample"], time_s=p["time_s"],
                                  score=p["background_change"],
                                  window_ms=p["background_window_ms"]))
            # In G2 only high-pass proposals have a positive highpass_ratio.
            # Preserve the independent step evidence even if the environment
            # score at this same sample won the old max() decision.
            if p["highpass_ratio"] <= 0:
                continue
            # Remove G2's additive 8% environment term. Keep the reliability
            # attenuation and the original scale for a controlled comparison.
            score = max(0., p["step_score"] - .08 * p["background_change"] * p["reliability"])
            if score > 0:
                steps.append(dict(p, branch="step", score=score, g2_winner=p["branch"]))
    return (suppress(steps, max(1, round(merge_s * rate))),
            suppress(hints, max(1, round(.5 * rate))))
