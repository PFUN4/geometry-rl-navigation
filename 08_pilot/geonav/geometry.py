"""Camera geometry for the pose and visibility labels.

Habitat convention: y is up and the camera looks along its own -z axis.
Depth is the distance along the viewing axis, not along the ray.
"""
import numpy as np


def yaw_rotation(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def focal_length(size: int, hfov: float) -> float:
    return 0.5 * size / np.tan(np.radians(hfov) / 2)


def patch_points(depth: np.ndarray, hfov: float, grid: int, max_depth: float) -> np.ndarray:
    """3D points, in the camera frame, at the centre of each grid patch with valid depth."""
    size = depth.shape[0]
    f = focal_length(size, hfov)
    idx = ((np.arange(grid) + 0.5) * size / grid).astype(int)
    v, u = np.meshgrid(idx, idx, indexing="ij")
    d = depth[v, u]
    ok = (d > 0) & (d < max_depth)
    u, v, d = u[ok], v[ok], d[ok]
    centre = size / 2
    return np.stack(
        [(u + 0.5 - centre) / f * d, -(v + 0.5 - centre) / f * d, -d], axis=1
    ).astype(np.float64)


def visibility(
    goal_points_world: np.ndarray,
    camera_position: np.ndarray,
    camera_yaw: float,
    depth: np.ndarray,
    hfov: float,
    tolerance: float = 0.1,
) -> float:
    """Fraction of the goal image's patches that the current camera can see.

    A patch counts when it projects inside the image and nothing stands in front of it.
    """
    if len(goal_points_world) == 0:
        return 0.0
    size = depth.shape[0]
    f = focal_length(size, hfov)
    p = (goal_points_world - camera_position) @ yaw_rotation(camera_yaw)  # R^T applied to rows
    z = -p[:, 2]
    front = z > 1e-3
    z_safe = np.where(front, z, 1.0)
    u = np.floor(p[:, 0] / z_safe * f + size / 2).astype(int)
    v = np.floor(-p[:, 1] / z_safe * f + size / 2).astype(int)
    inside = front & (u >= 0) & (u < size) & (v >= 0) & (v < size)
    seen = np.zeros(len(p), dtype=bool)
    seen[inside] = z[inside] <= depth[v[inside], u[inside]] + np.maximum(
        tolerance, tolerance * z[inside]
    )
    return float(seen.mean())


def relative_pose(position, yaw, goal_position, goal_yaw) -> np.ndarray:
    """Goal pose in the agent frame: x right, y up, z backwards (metres), cos and sin of yaw."""
    t = yaw_rotation(yaw).T @ (np.asarray(goal_position) - np.asarray(position))
    d = goal_yaw - yaw
    return np.array([t[0], t[1], t[2], np.cos(d), np.sin(d)], dtype=np.float32)


# Desai and Lee give eight bins "of roughly equal size (slightly emphasising near depths)" but not
# the edges in the paper, so these edges, in metres, are ours.
DEPTH_EDGES = np.array([1.0, 2.0, 3.0, 4.25, 5.5, 7.0, 8.5])
DEPTH_GRID = 4


def quantize_depth(depth: np.ndarray) -> np.ndarray:
    """The depth target of Desai and Lee (WACV 2021): 4 x 4 cells, each one of 8 classes.

    Keeps the central half of the image and averages the depth in each cell. Cells without any
    valid pixel, which are holes in the scan, get class -1.
    """
    size = depth.shape[0]
    if size % (2 * DEPTH_GRID):
        raise ValueError(f"image size {size} must be a multiple of {2 * DEPTH_GRID}")
    crop = depth[size // 4 : size // 4 + size // 2, size // 4 : size // 4 + size // 2]
    k = len(crop) // DEPTH_GRID
    cells = crop.reshape(DEPTH_GRID, k, DEPTH_GRID, k)
    count = (cells > 0).sum(axis=(1, 3))
    mean = cells.sum(axis=(1, 3)) / np.maximum(count, 1)
    return np.where(count > 0, np.digitize(mean, DEPTH_EDGES), -1).astype(np.int64)


# The reachable-floor label: 8 x 8 cells of 0.5 m, 4 m wide and 4 m deep, in front of the agent.
REACH_GRID = 8
REACH_CELL = 0.5


def reach_cells(position, yaw: float) -> np.ndarray:
    """World positions of the cell centres. Row 0 is nearest and column 0 is on the left."""
    steps = (np.arange(REACH_GRID) + 0.5) * REACH_CELL
    forward, right = np.meshgrid(steps, steps - REACH_GRID * REACH_CELL / 2, indexing="ij")
    local = np.stack([right, np.zeros_like(right), -forward], axis=-1)
    return local @ yaw_rotation(yaw).T + np.asarray(position)
