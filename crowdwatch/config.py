"""Paramètres sauvegardés avec chaque exécution. Unités : image normalisée/s."""
from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path


@dataclass(frozen=True)
class Config:
    model: str = "yolov8n.pt"
    confidence: float = 0.35
    iou: float = 0.5
    device: str = "cpu"
    image_size: int = 640
    max_width: int = 960
    analysis_fps: float = 5.0
    window_seconds: float = 4.0
    persistence_seconds: float = 0.6
    track_gap_seconds: float = 1.0
    group_gap_seconds: float = 1.0
    group_eps: float = 0.14
    group_min_samples: int = 2
    motion_weight: float = 0.0
    min_people: int = 3
    min_cohort_fraction: float = 0.6
    distance_change_threshold: float = 0.12
    radial_speed_threshold: float = 0.004
    congestion_density: float = 600.0
    congestion_speed: float = 0.025
    congestion_min_people: int = 4
    coherent_alignment: float = 0.85
    coherent_speed: float = 0.01
    abrupt_acceleration: float = 0.08
    abrupt_fraction: float = 0.6
    draw_trajectories: bool = True
    enable_optional_behaviors: bool = True

    def __post_init__(self):
        import math
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isfinite(v):
                raise ValueError(f"{f.name} doit être fini.")
        if not 3 <= self.window_seconds <= 5:
            raise ValueError("La fenêtre doit durer entre 3 et 5 secondes.")
        for name in ("confidence", "iou", "min_cohort_fraction", "coherent_alignment", "abrupt_fraction"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} doit appartenir à ]0, 1].")
        for name in ("analysis_fps", "group_eps", "congestion_density", "track_gap_seconds", "group_gap_seconds"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} doit être positif.")
        for name in ("persistence_seconds", "motion_weight", "distance_change_threshold", "radial_speed_threshold", "congestion_speed", "coherent_speed", "abrupt_acceleration"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} doit être positif ou nul.")
        for name in ("image_size", "max_width", "group_min_samples", "min_people", "congestion_min_people"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} doit être un entier positif.")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
