"""Check the 20 demo tracks with the same decoder, weights and cuts as the UI."""
from detection_metrics import match_points
from server import decode, examples, list_examples
from ui_detectors import FUSION, UNIFIED, WBD, LABELS, RISK_CUTS, run_system


def main():
    tracks = examples()
    labels = {item["id"]: item["label"] for item in list_examples()}
    if len(tracks) != 20:
        raise ValueError(f"只找到 {len(tracks)}/20 条录音，请检查 scripts/demo_samples.json 所列路径")
    print("每项依次为录音等级、命中数/标记数和位置（秒），匹配范围 ±50 ms。")
    for key, item in tracks.items():
        y, rate, _, truth = decode(*item)
        if truth is None:
            raise ValueError(f"{key} 录音与标注不一致")
        print(labels[key], "真实位置", truth, flush=True)
        cache = {}
        for method in (UNIFIED, WBD, FUSION):
            result = run_system(method, y, rate, cache)
            chart = result["chart"]
            low, high = RISK_CUTS[method]
            score = result["score"]
            risk = ("unscored" if score is None else "low" if score < low
                    else "medium" if score < high else "high")
            if result["risk"] != risk or (chart["threshold"], chart["high"]) != (low, high):
                raise ValueError(f"{key} {method} 分级不一致")
            times = [p["t"] for p in result["points"]]
            if times != sorted(set(times)) or any(not 0 <= t < len(y)/rate for t in times):
                raise ValueError(f"{key} {method} 定位时间异常")
            if method != WBD:
                if len(chart["terms"]) != len(chart["times"]) or len(chart["terms"]) != len(chart["scores"]):
                    raise ValueError(f"{key} {method} 证据图长度不匹配")
                if not set(times).issubset(chart["times"]):
                    raise ValueError(f"{key} {method} 评分点与复听点不一致")
            hits = len(match_points(truth, times, .0500000001))
            level = {"low":"低", "medium":"中", "high":"高", "unscored":"无法评级"}[risk]
            print(f"  {LABELS[method]} {level} {hits}/{len(times)}", [round(t, 4) for t in times], flush=True)
    print("20 条录音、60 项检测核对完成。")


if __name__ == "__main__":
    main()
