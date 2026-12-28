"""Common postprocessing and one-to-one event evaluation for all schemes."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks


def detect(times, scores, threshold, merge_s):
    # A flat plateau contributes one peak; endpoints are eligible. Threshold
    # only filters fixed peaks, keeping predictions monotone as it increases.
    padded = np.r_[-np.inf, scores, -np.inf]
    peaks = find_peaks(padded, plateau_size=1)[0] - 1
    peaks = [int(i) for i in peaks if scores[i] >= threshold]
    chosen = []
    for index in sorted(peaks, key=lambda i: (-float(scores[i]), float(times[i]))):
        if all(abs(times[index] - times[j]) >= merge_s for j in chosen):
            chosen.append(index)
    return sorted(float(times[i]) for i in chosen)


def match_points(truth, predicted, tolerance):
    if not truth or not predicted:
        return []
    distance = np.abs(np.asarray(truth)[:, None] - np.asarray(predicted)[None, :])
    # Invalid matches cost more than every possible valid-distance saving,
    # maximizing match count first and minimizing error second.
    penalty = (min(distance.shape) + 1) * (tolerance + 1)
    cost = np.where(distance <= tolerance, distance, penalty)
    ii, jj = linear_sum_assignment(cost)
    return [{"truth_s": float(truth[i]), "prediction_s": float(predicted[j]),
             "absolute_error_s": float(distance[i, j])}
            for i, j in zip(ii, jj) if distance[i, j] <= tolerance]


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize(records):
    tp = sum(len(r["matches"]) for r in records)
    fp = sum(len(r["predicted_times"]) - len(r["matches"]) for r in records)
    fn = sum(len(r["truth_times"]) - len(r["matches"]) for r in records)
    negatives = [r for r in records if not r["truth_times"]]
    errors = [m["absolute_error_s"] for r in records for m in r["matches"]]
    return {"recordings": len(records), "point_tp": tp, "point_fp": fp, "point_fn": fn,
            "point_precision": ratio(tp, tp + fp), "point_recall": ratio(tp, tp + fn),
            "point_f1": ratio(2 * tp, 2 * tp + fp + fn),
            "matched_point_mae_s": float(np.mean(errors)) if errors else None,
            "file_accuracy": ratio(sum(bool(r["truth_times"]) == bool(r["predicted_times"]) for r in records), len(records)),
            "negative_file_fpr": ratio(sum(bool(r["predicted_times"]) for r in negatives), len(negatives)),
            "false_alarms_per_negative_minute": ratio(sum(len(r["predicted_times"]) for r in negatives),
                                                     sum(r["duration_s"] for r in negatives) / 60)}


def file_scores(labels, alarms):
    tp = int(np.sum(labels & alarms))
    fp = int(np.sum(~labels & alarms))
    fn = int(np.sum(labels & ~alarms))
    tn = int(np.sum(~labels & ~alarms))
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, accuracy=(tp+tn)/len(labels),
                recall=tp/max(1, tp+fn), precision=tp/max(1, tp+fp),
                f1=2*tp/max(1, 2*tp+fp+fn), fpr=fp/max(1, fp+tn))
