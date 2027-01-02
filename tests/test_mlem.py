"""MLEM reconstruction: localization and stability."""

from dataclasses import replace

import numpy as np

from muonet.detector import apply_detector, get_detector_config
from muonet.geometry import DetectorGeometry, Primitive, Scene, VoxelGrid
from muonet.recon.mlem import _measurement_error, _muon_data, mlem_reconstruct
from muonet.seeding import make_rng
from muonet.sim import simulate


def _measure(scene, det, dose, cfg_name, seed):
    rng = make_rng(seed)
    truth = simulate(scene, det, dose, rng)
    return apply_detector(truth, get_detector_config(cfg_name), rng)


def test_mlem_localizes_dense_block():
    """MLEM concentrates scattering density inside the block. It is a reference
    implementation, not tuned to beat PoCA, so we check localization, not that
    it wins."""
    grid = VoxelGrid(shape=(24, 24, 24), size_cm=(24, 24, 24))
    scene = Scene.from_primitives(
        grid, "air", [Primitive("box", "tungsten", (0, 0, 0), (8, 8, 8))]
    )
    det = DetectorGeometry(object_half_z_cm=12.0)
    meas = _measure(scene, det, 1500, "ideal", 0)
    vol = mlem_reconstruct(meas, grid, n_iterations=60)

    hz = scene.high_z_mask()
    assert vol.shape == grid.shape
    assert np.all(np.isfinite(vol))
    assert vol[hz].mean() > 1.5 * vol[~hz].mean()


def test_scatter_and_displacement_share_a_sign():
    """A muon bent to one side ends up displaced to that same side."""
    grid = VoxelGrid(shape=(24, 24, 24), size_cm=(24, 24, 24))
    scene = Scene.from_primitives(
        grid, "air", [Primitive("box", "tungsten", (0, 0, 0), (8, 8, 8))]
    )
    meas = _measure(scene, DetectorGeometry(object_half_z_cm=12.0), 1500, "ideal", 0)
    data = _muon_data(meas, grid)
    for proj in (0, 1):
        assert np.corrcoef(data[:, proj, 0], data[:, proj, 1])[0, 1] > 0.5


def test_measurement_error_matches_detector_noise():
    """With nothing to scatter off, the spread in the data is the detector's own."""
    grid = VoxelGrid(shape=(8, 8, 8), size_cm=(32, 32, 32))
    scene = Scene.from_primitives(grid, "vacuum", [])
    config = replace(get_detector_config("battery_limited"), noise_rate=0.0)
    rng = make_rng(0)
    truth = simulate(scene, DetectorGeometry(), 40_000, rng)
    meas = apply_detector(truth, config, rng).select_valid()
    var_angle, covariance, var_pos = _measurement_error(meas, grid.lower[2])
    data = _muon_data(meas, grid)
    for proj in (0, 1):
        angle, pos = data[:, proj, 0], data[:, proj, 1]
        assert np.isclose(np.mean(angle**2 / var_angle), 1.0, rtol=0.03)
        assert np.isclose(np.mean(pos**2 / var_pos), 1.0, rtol=0.03)
        assert np.isclose(np.mean(angle * pos) / np.mean(covariance), 1.0, rtol=0.05)


def test_mlem_uses_every_muon():
    grid = VoxelGrid(shape=(8, 8, 8), size_cm=(32, 32, 32))
    scene = Scene.from_primitives(grid, "air", [Primitive("box", "lead", (0, 0, 0))])
    meas = _measure(scene, DetectorGeometry(), 5000, "ideal", 0)
    everything = mlem_reconstruct(meas, grid, n_iterations=3)
    first_part = mlem_reconstruct(meas.head(4096), grid, n_iterations=3)
    assert not np.allclose(everything, first_part)


def test_mlem_stays_bounded():
    """The step clamp must keep MLEM from blowing up over many iterations."""
    grid = VoxelGrid(shape=(20, 20, 20), size_cm=(24, 24, 24))
    scene = Scene.from_primitives(
        grid, "air", [Primitive("sphere", "lead", (0, 0, 0), radius_cm=5.0)]
    )
    det = DetectorGeometry(object_half_z_cm=12.0)
    meas = _measure(scene, det, 1000, "realistic_sipm", 1)
    vol = mlem_reconstruct(meas, grid, n_iterations=40)
    assert np.all(np.isfinite(vol))
    assert vol.max() < 1e3  # bounded, not diverging


def test_mlem_empty_measurement():
    grid = VoxelGrid(shape=(16, 16, 16), size_cm=(24, 24, 24))
    scene = Scene.from_primitives(grid, "air", [])
    det = DetectorGeometry(object_half_z_cm=12.0)
    meas = _measure(scene, det, 200, "ideal", 0)
    vol = mlem_reconstruct(meas, grid, n_iterations=5)
    assert vol.shape == grid.shape
    assert np.all(np.isfinite(vol))
