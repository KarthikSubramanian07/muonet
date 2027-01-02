"""End-to-end simulator behaviour and determinism."""

import numpy as np

from muonet.geometry import DetectorGeometry, Primitive, Scene, VoxelGrid
from muonet.recon import poca_points
from muonet.seeding import make_rng
from muonet.sim import simulate


def _scene():
    grid = VoxelGrid(shape=(32, 32, 32), size_cm=(32, 32, 32))
    return Scene.from_primitives(
        grid, "air", [Primitive("box", "tungsten", (0, 0, 0), (10, 10, 10))]
    ), DetectorGeometry(object_half_z_cm=16.0)


def test_generates_exact_count():
    scene, det = _scene()
    mu = simulate(scene, det, 500, make_rng(0))
    assert len(mu) == 500
    assert mu.in_dir.shape == (500, 3)
    assert mu.top_hits.shape[0] == 500
    assert mu.top_hits.shape[2] == 2


def test_deterministic_from_seed():
    scene, det = _scene()
    a = simulate(scene, det, 300, make_rng(42))
    b = simulate(scene, det, 300, make_rng(42))
    assert np.array_equal(a.scatter_angle, b.scatter_angle)
    assert np.array_equal(a.momentum_gev, b.momentum_gev)


def test_different_seeds_differ():
    scene, det = _scene()
    a = simulate(scene, det, 300, make_rng(1))
    b = simulate(scene, det, 300, make_rng(2))
    assert not np.array_equal(a.scatter_angle, b.scatter_angle)


def test_dense_material_scatters_more():
    """Muons crossing the tungsten scatter far harder than those missing it."""
    scene, det = _scene()
    mu = simulate(scene, det, 4000, make_rng(0))
    hit_dense = mu.path_radiation_lengths > 5.0
    assert hit_dense.sum() > 50
    assert (
        mu.scatter_angle[hit_dense].mean() > 10.0 * mu.scatter_angle[~hit_dense].mean()
    )


def test_exit_face_displacement_matches_pdg():
    """At the far side of a slab the displacement is x * theta / 2 on average, and
    correlates with the angle as sqrt(3)/2 (PDG Eq. 34.22)."""
    thickness = 10.0
    grid = VoxelGrid(shape=(32, 32, 32), size_cm=(32, 32, 32))
    slab = Primitive("box", "tungsten", (0, 0, 0), (32, 32, thickness))
    scene = Scene.from_primitives(grid, "air", [slab])
    mu = simulate(scene, DetectorGeometry(), 20_000, make_rng(0))
    # Keep muons that cross the whole slab.
    cos = -mu.in_dir[:, 2]
    full = mu.path_radiation_lengths * cos > 0.97 * thickness / 0.3504
    assert full.sum() > 5000
    in_dir, out_dir, vertex = mu.in_dir[full], mu.out_dir[full], mu.vertex[full]
    path = (thickness / cos[full])[:, None]

    angle = out_dir / np.sum(out_dir * in_dir, axis=1, keepdims=True) - in_dir
    # Follow the outgoing track to the plane through the undeflected exit point.
    exit_point = vertex + 0.5 * path * in_dir
    gap = np.sum((exit_point - mu.out_point[full]) * in_dir, axis=1, keepdims=True)
    displacement = mu.out_point[full] + gap * (in_dir + angle) - exit_point

    expected = angle * path
    slope = np.sum(displacement * expected) / np.sum(expected**2)
    assert np.isclose(slope, 0.5, atol=0.02)
    correlation = np.sum(displacement * expected) / np.sqrt(
        np.sum(displacement**2) * np.sum(expected**2)
    )
    assert np.isclose(correlation, np.sqrt(3) / 2, atol=0.02)


def test_closest_approach_lands_in_the_middle_of_the_object():
    scene, det = _scene()
    mu = simulate(scene, det, 20_000, make_rng(0))
    poca, _ = poca_points(mu.in_point, mu.in_dir, mu.out_point, mu.out_dir)
    through = (mu.path_radiation_lengths > 25.0) & (mu.scatter_angle > 0.02)
    assert abs(np.median(poca[through, 2])) < 0.5  # the cube spans -5 to +5


def test_all_muons_in_acceptance():
    scene, det = _scene()
    mu = simulate(scene, det, 500, make_rng(0))
    assert np.all(det.in_acceptance(mu.top_hits[:, 0]))
    assert np.all(det.in_acceptance(mu.bottom_hits[:, -1]))


def test_outgoing_direction_is_unit():
    scene, det = _scene()
    mu = simulate(scene, det, 500, make_rng(0))
    assert np.allclose(np.linalg.norm(mu.out_dir, axis=1), 1.0, atol=1e-6)
    assert np.allclose(np.linalg.norm(mu.in_dir, axis=1), 1.0, atol=1e-6)
