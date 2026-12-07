from dataclasses import dataclass
from math import cos, pi


def cosine_ramp(step: int, start: int, end: int) -> float:
    """Cosine ramp from 0 at step ``start`` to 1 at step ``end``."""
    if step <= start:
        return 0.0
    if step >= end:
        return 1.0
    t = float(step - start) / float(end - start)
    return 0.5 * (1.0 - cos(pi * t))


@dataclass(frozen=True)
class WeightSchedule:
    """
    Loss weight ramped from ``init`` at step ``start`` to ``target`` at step ``end`` with a cosine schedule.

    Without a ramp (end <= start) the weight is ``target``. Calling the schedule with a step returns
    (weight, ramp in [0, 1]).
    """
    target: float
    init: float = 0.0
    start: int = 0
    end: int = 0

    def __post_init__(self):
        if min(self.target, self.init) < 0.0:
            raise ValueError(f"Loss weights must be non-negative, got {self}")
        if self.end < self.start:
            raise ValueError(f"Loss warm-up must end after it starts, got {self}")

    @property
    def enabled(self) -> bool:
        return self.target > 0.0 or self.init > 0.0

    @property
    def ramped(self) -> bool:
        return self.end > self.start

    def __call__(self, step: int):
        if not self.ramped:
            return self.target, 1.0
        ramp = cosine_ramp(step, self.start, self.end)
        return self.init + (self.target - self.init) * ramp, ramp


def infer_token_grid(num_tokens: int, height: int, width: int):
    """Factor ``num_tokens`` into the (h, w) token grid whose aspect ratio is closest to height / width."""
    if num_tokens <= 0 or height <= 0 or width <= 0:
        raise ValueError(
            "Token count and depth dimensions must be positive, got "
            f"tokens={num_tokens}, height={height}, width={width}"
        )
    target_ratio = float(height) / float(width)
    candidates = []
    for grid_h in range(1, int(num_tokens ** 0.5) + 1):
        if num_tokens % grid_h != 0:
            continue
        grid_w = num_tokens // grid_h
        candidates.append((grid_h, grid_w))
        if grid_h != grid_w:
            candidates.append((grid_w, grid_h))
    if not candidates:
        raise ValueError(f"Cannot factor token count {num_tokens}")
    return min(
        candidates,
        key=lambda shape: abs(
            (float(shape[0]) / float(shape[1])) - target_ratio
        ),
    )
