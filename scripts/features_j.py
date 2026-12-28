"""J preserves G4 alarms and ranks weaker boundaries using local G5 evidence."""
from bisect import bisect_left
from math import sqrt
import hashlib
from pathlib import Path


def signature():
    digest = hashlib.sha256()
    for suffix in ("g", "g2", "g3", "g4", "g5", "j"):
        digest.update(Path(__file__).with_name(f"features_{suffix}.py").read_bytes())
    return digest.hexdigest()


def nearest(points, radius):
    ordered = sorted(points, key=lambda p: p["time_s"])
    times = [p["time_s"] for p in ordered]

    def lookup(t):
        i = bisect_left(times, t)
        p = min(ordered[max(0, i-1):i+1], key=lambda x: abs(x["time_s"]-t), default=None)
        return p if p and abs(p["time_s"]-t) <= radius else None
    return lookup


def join(g4, g5):
    # G5 already contains G4 peaks. Only its residual branch adds information.
    residual = nearest([p for p in g5 if p["branch"] == "residual"], .002)
    points = []
    for p in g4:
        q = residual(p["time_s"])
        energy = q["energy_fraction"] if q else 0.
        points.append(dict(p, g4_score=p["score"], energy_fraction=energy,
                           residual_match=q is not None,
                           joint_score=sqrt(p["multiscale_isolation"] * energy)))
    return points


def combine(points, cfg):
    if cfg["signature"] != signature():
        raise ValueError("融合特征代码已变化，请重新验证 J。")
    for p in points:
        # Decision margin normalized to a common threshold of 1, not a probability.
        base = p["g4_score"] / cfg["g4_threshold"]
        extra = p["joint_score"] / cfg["joint_threshold"] if cfg["joint_threshold"] else 0.
        yield dict(p, score=max(base, extra),
                   branch="step" if base >= 1 or base >= extra else "joint")
