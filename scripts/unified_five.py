"""Five-feature Unified V2. Keep the original proposal stage and feature units."""
import numpy as np

from features_unified import RATE, prepare, score
from unified_wave import scan_candidates

FIELDS = ("multiscale_isolation", "lpc_ratio", "energy_fraction", "burst", "gain_change_db")


def extract(y, rate):
    y = prepare(y, rate)
    span = round(.004 * RATE)
    rows = []
    for p in scan_candidates(y, RATE, .1):
        i = p["sample"]
        energy = np.diff(y[i-span:i+span], n=8)**2
        row = {k: float(p[k]) for k in FIELDS if k != "energy_fraction"}
        row["energy_fraction"] = float(energy[span-8:span].sum() / (energy.sum() + 1e-12))
        rows.append(dict(time_s=float(p["time_s"]), **row))
    return rows


def detect(y, rate, model):
    if model["fields"] != list(FIELDS):
        raise ValueError("声学特征检测需要五特征模型")
    points = score(extract(y, rate), model)
    cut = model["threshold"]
    return dict(threshold=cut, candidates=points, alarms=[p for p in points if p["score"] >= cut])
