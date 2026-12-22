from dataclasses import dataclass, field


@dataclass
class Person:
    track_id: int | None
    bbox: tuple[float, float, float, float]
    confidence: float
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    acceleration: float = 0.0
    motion_valid: bool = False
    acceleration_valid: bool = False


@dataclass
class Snapshot:
    time: float
    people: dict[int, Person]
    features: dict = field(default_factory=dict)
