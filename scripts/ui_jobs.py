"""One local inference worker. Only the Streamlit thread touches session data."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic

from ui_detectors import fingerprint, run_selected


# Serialize access to the cached torch/pyannote models across reruns and tabs.
_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="audio-inference")


class DetectionJob:
    def __init__(self, y, rate, pending, runs):
        self.schemes = tuple(pending)
        self.versions = {s: fingerprint(s) for s in pending}
        self.started = monotonic()
        self.progress = (0, "等待检测")
        self.stop = Event()
        existing = {s: runs[s] for s in ("G4", "G5") if s in runs}
        self.future = _POOL.submit(self._compute, y, rate, existing)

    def cancel(self):
        self.stop.set()
        self.future.cancel()

    def _compute(self, y, rate, existing):
        def status(scheme, message):
            self.progress = (self.schemes.index(scheme), f"{scheme} · {message}")

        results = {}
        self.progress = (0, f"正在检测 {self.schemes[0]}")
        for s, result, error in run_selected(y, rate, self.schemes, existing, status=status):
            if self.stop.is_set():
                break
            results[s] = (result, error)
            n = len(results)
            if n < len(self.schemes):
                self.progress = (n, f"正在检测 {self.schemes[n]}")
        return results

    def finish(self, runs, errors):
        try:
            results = self.future.result()
        except Exception as exc:
            errors.update({s: str(exc) or type(exc).__name__ for s in self.schemes})
            return
        for s, (result, error) in results.items():
            if self.versions[s] != fingerprint(s):
                errors[s] = "模型或参数已更改，请重新检测"
            elif result is None:
                errors[s] = error
            else:
                errors.pop(s, None)
                runs[s] = dict(result, version=self.versions[s])
