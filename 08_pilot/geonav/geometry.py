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
