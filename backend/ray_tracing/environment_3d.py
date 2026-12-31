"""Prompt 7: Configurable 3D Wireless Propagation Environment & Material Library.

Models 3D urban/indoor scenes with ground plane, roads, buildings/walls,
EM material properties, 3D Tx/Rx coordinates, distance calculations, and
ray-AABB Line-of-Sight (LoS) / obstacle intersection detection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class MaterialProperties:
    """Simplified electromagnetic material properties for mmWave/sub-THz ray tracing.

    Note: Permittivity and conductivity values are simplified academic constants
    representative of 28-140 GHz building materials, not measured site-specific data.
    """

    name: str
    relative_permittivity: float
    conductivity_s_per_m: float
    penetration_loss_db: float
    color: str


MATERIAL_LIBRARY: dict[str, MaterialProperties] = {
    "Concrete": MaterialProperties("Concrete", 5.31, 0.35, 22.0, "#7f8c8d"),
    "Glass": MaterialProperties("Glass", 6.27, 0.12, 8.0, "#5dade2"),
    "Brick": MaterialProperties("Brick", 3.75, 0.04, 16.0, "#c0392b"),
    "Metal": MaterialProperties("Metal", 1.0, 1.0e6, 45.0, "#34495e"),
    "Wood": MaterialProperties("Wood", 1.99, 0.03, 9.0, "#b9770e"),
    "Asphalt": MaterialProperties("Asphalt", 3.5, 0.01, 30.0, "#566573"),
}


def validate_point_3d(point: tuple[float, float, float] | list[float] | np.ndarray, name: str) -> np.ndarray:
    """Validate a 3D coordinate vector (x, y, z) with z >= 0."""
    arr = np.asarray(point, dtype=float)
    if arr.shape != (3,):
        raise ValueError(f"{name} must be a 3D coordinate of shape (3,), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} coordinates must be finite, got {point}.")
    if arr[2] < 0.0:
        raise ValueError(f"{name} height z must be >= 0 m above ground, got {arr[2]}.")
    return arr


@dataclass(frozen=True)
class BuildingObstacle:
    """Axis-aligned 3D building or wall obstacle resting on the ground (or base_z)."""

    name: str
    center_x: float
    center_y: float
    width_x: float
    depth_y: float
    height_z: float
    material: str = "Concrete"
    base_z: float = 0.0

    def __post_init__(self) -> None:
        if self.width_x <= 0.0 or self.depth_y <= 0.0 or self.height_z <= 0.0:
            raise ValueError(
                f"Building '{self.name}' dimensions must be > 0, got "
                f"({self.width_x}, {self.depth_y}, {self.height_z})."
            )
        if self.base_z < 0.0:
            raise ValueError(f"Building '{self.name}' base_z must be >= 0.")
        if self.material not in MATERIAL_LIBRARY:
            raise ValueError(
                f"Unknown material {self.material!r}. Expected one of {tuple(MATERIAL_LIBRARY.keys())}."
            )

    @property
    def min_bounds(self) -> np.ndarray:
        return np.array(
            [self.center_x - self.width_x / 2.0, self.center_y - self.depth_y / 2.0, self.base_z],
            dtype=float,
        )

    @property
    def max_bounds(self) -> np.ndarray:
        return np.array(
            [
                self.center_x + self.width_x / 2.0,
                self.center_y + self.depth_y / 2.0,
                self.base_z + self.height_z,
            ],
            dtype=float,
        )


@dataclass(frozen=True)
class LoSCheckResult:
    """Result of Line-of-Sight intersection testing."""

    is_los: bool
    distance_3d_m: float
    distance_2d_m: float
    blocking_obstacles: tuple[str, ...]
    first_hit_point: np.ndarray | None


def segment_intersects_aabb(
    p_start: np.ndarray,
    p_end: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
    eps: float = 1e-6,
) -> tuple[bool, float, np.ndarray | None]:
    """Slab-method 3D segment-AABB intersection test for t in (eps, 1 - eps).

    Returns (intersects, t_hit, hit_point).
    """
    direction = p_end - p_start
    t_min = eps
    t_max = 1.0 - eps

    for axis in range(3):
        d_ax = float(direction[axis])
        if abs(d_ax) < 1e-12:
            if p_start[axis] < box_min[axis] - 1e-9 or p_start[axis] > box_max[axis] + 1e-9:
                return False, 1.0, None
        else:
            inv_d = 1.0 / d_ax
            t1 = (box_min[axis] - p_start[axis]) * inv_d
            t2 = (box_max[axis] - p_start[axis]) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return False, 1.0, None

    if eps < t_min < (1.0 - eps):
        return True, float(t_min), p_start + t_min * direction
    return False, 1.0, None


@dataclass
class WirelessEnvironment3D:
    """Configurable 3D wireless environment with ground, road, buildings, Tx, and Rx."""

    bounds_x: tuple[float, float] = (0.0, 120.0)
    bounds_y: tuple[float, float] = (-40.0, 40.0)
    road_y_range: tuple[float, float] = (-8.0, 8.0)
    tx_position: tuple[float, float, float] = (10.0, 0.0, 10.0)
    rx_position: tuple[float, float, float] = (70.0, 2.0, 1.5)
    obstacles: list[BuildingObstacle] = field(default_factory=list)
    ground_material: str = "Asphalt"

    def __post_init__(self) -> None:
        if self.bounds_x[1] <= self.bounds_x[0] or self.bounds_y[1] <= self.bounds_y[0]:
            raise ValueError("Environment x and y bounds must have max > min.")
        validate_point_3d(self.tx_position, "tx_position")
        validate_point_3d(self.rx_position, "rx_position")
        if self.ground_material not in MATERIAL_LIBRARY:
            raise ValueError(f"Invalid ground_material {self.ground_material!r}.")

    @property
    def tx_vec(self) -> np.ndarray:
        return np.asarray(self.tx_position, dtype=float)

    @property
    def rx_vec(self) -> np.ndarray:
        return np.asarray(self.rx_position, dtype=float)

    def distance_3d_m(self) -> float:
        """Compute exact 3D Euclidean distance between Tx and Rx."""
        dist = float(np.linalg.norm(self.rx_vec - self.tx_vec))
        if dist <= 0.0:
            raise ValueError("Tx and Rx positions must not be identical.")
        return dist

    def distance_2d_m(self) -> float:
        """Compute horizontal 2D distance between Tx and Rx."""
        return float(math.hypot(self.rx_position[0] - self.tx_position[0], self.rx_position[1] - self.tx_position[1]))

    def check_line_of_sight(
        self,
        p_a: np.ndarray | None = None,
        p_b: np.ndarray | None = None,
    ) -> LoSCheckResult:
        """Test whether segment p_a -> p_b (default Tx -> Rx) is unobstructed."""
        start = self.tx_vec if p_a is None else validate_point_3d(p_a, "p_a")
        end = self.rx_vec if p_b is None else validate_point_3d(p_b, "p_b")
        d3 = float(np.linalg.norm(end - start))
        d2 = float(math.hypot(end[0] - start[0], end[1] - start[1]))

        blockers: list[str] = []
        best_t = 1.0
        first_hit: np.ndarray | None = None
        for obs in self.obstacles:
            hit, t_hit, pt = segment_intersects_aabb(start, end, obs.min_bounds, obs.max_bounds)
            if hit:
                blockers.append(obs.name)
                if t_hit < best_t:
                    best_t = t_hit
                    first_hit = pt

        return LoSCheckResult(
            is_los=(len(blockers) == 0),
            distance_3d_m=d3,
            distance_2d_m=d2,
            blocking_obstacles=tuple(blockers),
            first_hit_point=first_hit,
        )

    def add_building(self, building: BuildingObstacle) -> None:
        self.obstacles.append(building)

    def remove_building(self, name: str) -> bool:
        before = len(self.obstacles)
        self.obstacles = [b for b in self.obstacles if b.name != name]
        return len(self.obstacles) < before

    @classmethod
    def from_preset(cls, preset_name: str = "Urban Street Canyon") -> "WirelessEnvironment3D":
        """Create standard academic 3D propagation presets."""
        if preset_name == "Open LoS":
            return cls(
                tx_position=(10.0, 0.0, 10.0),
                rx_position=(60.0, 0.0, 1.5),
                obstacles=[],
            )
        if preset_name == "Building Obstruction":
            return cls(
                tx_position=(10.0, 0.0, 8.0),
                rx_position=(70.0, 0.0, 1.5),
                obstacles=[
                    BuildingObstacle("Central Blocker", 40.0, 0.0, 10.0, 14.0, 18.0, "Concrete"),
                    BuildingObstacle("North Reflector", 40.0, 22.0, 26.0, 10.0, 22.0, "Glass"),
                ],
            )
        if preset_name == "Multiple Reflections":
            return cls(
                tx_position=(12.0, 0.0, 6.0),
                rx_position=(68.0, 0.0, 2.0),
                obstacles=[
                    BuildingObstacle("North Facade", 40.0, 16.0, 46.0, 8.0, 20.0, "Glass"),
                    BuildingObstacle("South Facade", 40.0, -16.0, 46.0, 8.0, 20.0, "Concrete"),
                    BuildingObstacle("Mid Kiosk", 38.0, -2.0, 6.0, 6.0, 12.0, "Metal"),
                ],
            )
        # Default: "Urban Street Canyon"
        return cls(
            tx_position=(10.0, -2.0, 12.0),
            rx_position=(75.0, 3.0, 1.5),
            obstacles=[
                BuildingObstacle("Building A (North)", 30.0, 18.0, 22.0, 12.0, 24.0, "Concrete"),
                BuildingObstacle("Building B (North)", 62.0, 19.0, 24.0, 12.0, 28.0, "Glass"),
                BuildingObstacle("Building C (South)", 35.0, -18.0, 26.0, 12.0, 20.0, "Brick"),
                BuildingObstacle("Building D (South)", 72.0, -18.0, 20.0, 12.0, 22.0, "Concrete"),
            ],
        )
