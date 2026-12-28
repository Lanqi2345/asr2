"""Paired, reproducible stress check on training sources only. No audio is written."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from detection_metrics import match_points, summarize
from run_g import ROOT, read_audio, read_split, write_json
from ui_detectors import G_SCANS, native_settings, settings_path


def cases(y, rate, rng):
    yield "original", y, [], {}
    # Use the same two source locations for each edit condition.
    a = int(rng.integers(rate, len(y) // 2))
    b = int(rng.integers(len(y) // 2 + rate // 4, len(y) - rate))
    yield "deletion", np.r_[y[:a], y[b:]], [a / rate], dict(left=a, right=b)

    def crossing(i):
        radius = round(.05 * rate)
        x = y[i-radius:i+radius]
        # Prefer matching slope signs at the two cuts.
        return np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0)) + i - radius + 1

    left, right = crossing(a), crossing(b)
    if len(left) and len(right):
        u = int(left[np.argmin(abs(y[left-1]))])
        v = int(right[np.argmin(abs(y[right]))])
        yield "zero_crossing", np.r_[y[:u], y[v:]], [u / rate], dict(left=u, right=v)

    for ms in (5, 20):
        n = round(rate * ms / 1000)
        weight = .5 - .5 * np.cos(np.linspace(0., np.pi, n))
        blend = (1 - weight) * y[a-n:a] + weight * y[b:b+n]
        # A fade is an interval. Its midpoint is the reference for ±50 ms.
        yield f"fade_{ms}ms", np.r_[y[:a-n], blend, y[b+n:]], [(a-n/2) / rate], dict(
            left=a, right=b, fade_samples=n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "results/g5_stress_v1.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists. Choose a new --output.")
    settings = {}
    for scheme in ("G4", "G5"):
        if not settings_path(scheme).is_file():
            parser.error(f"Run {scheme} validation --calibrate first.")
        threshold, merge, origin = native_settings(scheme)
        settings[scheme] = dict(threshold=threshold, merge_s=merge, origin=origin)
    records = []
    rows = read_split(ROOT / "results/splits_v1", "train")
    for row in rows:
        if row["sample_type"] not in ("normal", "natural_events"):
            continue
        sid = row["sample_id"]
        y, rate, _ = read_audio(ROOT / row["file_path"])
        pcm = np.rint(y * 32768).astype("<i2").tobytes()
        if rate != 16000 or hashlib.sha256(pcm).hexdigest() != row["pcm_sha256"]:
            raise ValueError(f"Source changed: {sid}")
        if row["sample_type"] == "normal" and len(y) >= 3 * rate:
            seed = hashlib.sha256(f"{args.seed}/{sid}".encode()).digest()[:8]
            variants = cases(y, rate, np.random.default_rng(int.from_bytes(seed, "big")))
        else:
            variants = [(row["sample_type"], y, [], {})]
        for kind, audio, truth, edit in variants:
            for scheme, cfg in settings.items():
                peaks, _ = G_SCANS[scheme](audio, rate, cfg["merge_s"])
                pred = [p["time_s"] for p in peaks if p["score"] >= cfg["threshold"]]
                records.append(dict(sample_id=sid, scheme=scheme, condition=kind, edit=edit,
                                    duration_s=len(audio)/rate, truth_times=truth, predicted_times=pred,
                                    matches=match_points(truth, pred, .05)))
        print(f"Checked {sid}", flush=True)
    if not any(r["truth_times"] for r in records):
        parser.error("No usable normal training sources.")
    report = {}
    for kind in sorted({r["condition"] for r in records}):
        report[kind] = {}
        for scheme in settings:
            group = [r for r in records if r["scheme"] == scheme and r["condition"] == kind]
            m = report[kind][scheme] = summarize(group)
            print(f"{kind} {scheme} n={len(group)} TP={m['point_tp']} FP={m['point_fp']} "
                  f"FN={m['point_fn']} F1={m['point_f1']} negative_FPR={m['negative_file_fpr']}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, dict(seed=args.seed, tolerance_s=.05, settings=settings,
                                 metrics=report, records=records))
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
