from pathlib import Path
from dataclasses import dataclass

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
MODELS = ROOT / 'models'
RESULTS = ROOT / 'results'
LABELS = DATA / 'labels' / 'dataset.json'
SCHEMA_VERSION = 'acoustic-v1'

@dataclass(frozen=True)
class DetectionConfig:
    step: float = 0.05
    scales: tuple = (0.1, 0.5, 2.0)
    weights: tuple = (1.0, 1.0, 1.0)
    threshold_a: float = 6.0
    threshold_b: float = 1.2
    threshold_c: float = 1.2
    threshold_rf: float = 0.5
    merge_seconds: float = 0.3

    def __post_init__(self):
        if self.step < 0.01 or self.merge_seconds < 0:
            raise ValueError('步长应至少为 0.01 秒，合并间隔不能为负')
        if len(self.scales) != len(self.weights) or any(s <= 0 for s in self.scales):
            raise ValueError('尺度与权重必须对应，尺度必须为正')
        if any(w < 0 for w in self.weights) or sum(self.weights) <= 0:
            raise ValueError('权重必须非负，且不能全为零')

def prepare_dirs():
    for p in [MODELS, RESULTS, DATA/'processed', DATA/'labels', DATA/'demo',
              *[DATA/'raw'/n for n in ('normal','natural_events','cross_environment','cross_device')]]:
        p.mkdir(parents=True, exist_ok=True)
