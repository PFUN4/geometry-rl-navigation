import numpy as np

from geonav.env import shrink_depth
from geonav.geometry import patch_points, relative_pose, visibility, yaw_rotation


def test_pose_of_a_goal_straight_ahead_and_to_the_right():
    # yaw 0 looks along -z, and +x is to the right
    np.testing.assert_allclose(
        relative_pose([0, 0, 0], 0.0, [0, 0, -2], 0.0), [0, 0, -2, 1, 0], atol=1e-6
    )
    # turned left by 90 degrees the agent looks along -x
    np.testing.assert_allclose(
        relative_pose([0, 0, 0], np.pi / 2, [-2, 0, 0], np.pi / 2), [0, 0, -2, 1, 0], atol=1e-6
    )
    np.testing.assert_allclose(
        relative_pose([1, 0, 1], np.pi / 2, [1, 0, 0], 0.0), [1, 0, 0, 0, -1], atol=1e-6
    )


def test_visibility_same_view_turned_away_and_blocked():
    depth = np.full((112, 112), 3.0)
    points = patch_points(depth, 90, 16, 10.0)
    here = np.zeros(3)
    assert visibility(points, here, 0.0, depth, 90) == 1.0
    assert visibility(points, here, np.pi, depth, 90) == 0.0
    assert visibility(points, here, 0.0, np.full((112, 112), 1.0), 90) == 0.0  # wall in between
    # Turned by 45 degrees with a far background, a little under half stays in view.
    assert 0.3 < visibility(points, here, np.pi / 4, np.full((112, 112), 100.0), 90) <= 0.5


def test_no_valid_goal_depth_means_not_visible():
    points = patch_points(np.zeros((112, 112)), 90, 16, 10.0)
    assert visibility(points, np.zeros(3), 0.0, np.ones((112, 112)), 90) == 0.0


def test_patch_points_round_trip():
    depth = np.full((112, 112), 2.0)
    p = patch_points(depth, 90, 4, 10.0)
    assert len(p) == 16 and np.allclose(p[:, 2], -2)
    assert p[0, 0] < 0 < p[0, 1]  # first patch is top left
    world = p @ yaw_rotation(0.7).T
    np.testing.assert_allclose(world @ yaw_rotation(0.7), p, atol=1e-12)


def test_shrink_depth_ignores_holes_and_clips():
    d = np.full((8, 8), 5.0)
    d[:4, :4] = 0
    d[0, 0] = 2.0
    d[4:, 4:] = 50
    out = shrink_depth(d, 2, 10.0)
    np.testing.assert_allclose(out, [[0.2, 0.5], [0.5, 1.0]])
