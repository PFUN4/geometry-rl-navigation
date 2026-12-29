import numpy as np

from geonav.geometry import (
    patch_points,
    quantize_depth,
    reach_cells,
    relative_pose,
    visibility,
    yaw_rotation,
)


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


def test_depth_classes_use_the_centre_and_mark_holes():
    d = np.full((112, 112), 0.4)  # the border is ignored
    d[28:84, 28:84] = 2.5
    d[28:42, 28:42] = 0  # top left cell: no valid pixel
    d[28:42, 42:56] = 0
    d[30, 45] = 6.0  # next cell: one valid pixel decides
    d[70:84, 70:84] = 50.0
    out = quantize_depth(d)
    assert out.shape == (4, 4)
    assert out[0, 0] == -1 and out[0, 1] == 5 and out[3, 3] == 7
    assert (out == 2).sum() == 13


def test_reach_cells_start_near_left_and_turn_with_the_agent():
    cells = reach_cells([1, 0, 2], 0.0)  # looking along -z
    np.testing.assert_allclose(cells[0, 0], [1 - 1.75, 0, 2 - 0.25])
    np.testing.assert_allclose(cells[7, 7], [1 + 1.75, 0, 2 - 3.75])
    turned = reach_cells([1, 0, 2], np.pi / 2)  # looking along -x, so left is +z
    np.testing.assert_allclose(turned[0, 0], [1 - 0.25, 0, 2 + 1.75], atol=1e-9)
