import numpy as np
import pytest

from tum_plotter import align_umeyama, associate, compute_ape


@pytest.fixture
def path():
    t = np.linspace(0, 10, 200)
    return np.column_stack([5 * np.cos(t), 3 * np.sin(t), 0.2 * np.sin(2 * t)])


def _transform(xyz, scale=1.0):
    a = np.radians(35)
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return scale * xyz @ rot.T + [1.0, -2.0, 0.5]


def test_se3_alignment_recovers_rigid_motion(path):
    gt = _transform(path)
    assert compute_ape(align_umeyama(path, gt), gt).max() < 1e-9


def test_sim3_alignment_recovers_scale(path):
    gt = _transform(path, scale=2.5)
    assert compute_ape(align_umeyama(path, gt), gt).max() > 0.1
    assert compute_ape(align_umeyama(path, gt, correct_scale=True), gt).max() < 1e-9


def test_associate_drops_poses_without_a_match(path):
    t = np.arange(200) * 0.1
    est, gt = associate(t[:20] + 0.01, path[:20], t[:10], path[:10], max_diff=0.05)
    assert len(est) == len(gt) == 10
