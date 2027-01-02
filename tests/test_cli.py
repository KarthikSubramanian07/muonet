"""CLI smoke tests for the fast, no-training subcommands."""

import json
from pathlib import Path

import pytest

from muonet import cli, viz
from muonet.cli import build_parser, main
from muonet.data import collect_measurement


def test_parser_builds():
    parser = build_parser()
    args = parser.parse_args(["recon", "--scene", "tungsten_cube", "--method", "poca"])
    assert args.command == "recon"
    assert args.method == ["poca"]


def test_info_runs(capsys):
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert "tungsten" in out
    assert "realistic_sipm" in out


def test_recon_poca_runs(capsys):
    code = main(["recon", "--scene", "tungsten_cube", "--dosage", "128", "--method", "poca"])
    assert code == 0
    assert "PSNR" in capsys.readouterr().out


def test_recon_learned_without_checkpoint_errors():
    code = main(["recon", "--scene", "tungsten_cube", "--dosage", "128", "--method", "learned"])
    assert code == 2


def test_recon_with_config(tmp_path, capsys):
    cfg = tmp_path / "run.yaml"
    cfg.write_text("scene: lead_sphere\ndetector: ideal\ndosage: 128\nseed: 1\n")
    assert main(["recon", "--config", str(cfg), "--method", "poca"]) == 0
    out = capsys.readouterr().out
    assert "lead_sphere" in out
    assert "seed=1" in out


def test_recon_seed_flag_overrides_config(tmp_path, capsys):
    cfg = tmp_path / "run.yaml"
    cfg.write_text("dosage: 128\nseed: 1\n")
    assert main(["recon", "--config", str(cfg), "--seed", "2"]) == 0
    assert "seed=2" in capsys.readouterr().out


@pytest.mark.parametrize(
    "text",
    [
        None,
        "dosge: 50\n",
        "scene: [unclosed\n",
        "grid_shape: [200, 200, 200]\n",
        "scene: {primitives: [{shape: blob, material: lead}]}\n",
    ],
    ids=["missing file", "unknown key", "broken yaml", "huge grid", "unknown shape"],
)
def test_recon_bad_config_reports_error(tmp_path, capsys, text):
    cfg = tmp_path / "run.yaml"
    if text is not None:
        cfg.write_text(text)
    assert main(["recon", "--config", str(cfg)]) == 2
    assert capsys.readouterr().err.strip()


def test_recon_tall_grid_sees_block_near_the_top(tmp_path, monkeypatch):
    """The trackers must sit outside the grid, not inside the object."""
    cfg = tmp_path / "run.yaml"
    cfg.write_text(
        "scene: {primitives: [{shape: box, material: tungsten, "
        "center_cm: [0, 0, 34], size_cm: [10, 10, 10]}]}\n"
        "detector: ideal\ndosage: 128\ngrid_shape: [32, 32, 80]\ngrid_size_cm: [32, 32, 80]\n"
    )
    used = []

    def spy(scene, detector, *args):
        used.append(detector)
        return collect_measurement(scene, detector, *args)

    monkeypatch.setattr(cli, "collect_measurement", spy)
    assert main(["recon", "--config", str(cfg)]) == 0
    assert used[0].top_plane_z().min() > 40.0


def test_recon_png_title_for_inline_scene(tmp_path, monkeypatch):
    cfg = tmp_path / "run.yaml"
    cfg.write_text("scene: {primitives: [{shape: box, material: lead}]}\ndosage: 128\n")
    titles = []
    monkeypatch.setattr(viz, "save_comparison", lambda *a, title, **k: titles.append(title))
    assert main(["recon", "--config", str(cfg), "--png", str(tmp_path / "x.png")]) == 0
    assert titles == ["custom @ 128 muons"]


def test_export_defaults_to_the_published_scenes(tmp_path):
    """The README command must rebuild the viewer's scene list, not shrink it."""
    assert main(["export", "--dosages", "128", "--out", str(tmp_path)]) == 0
    published = Path(__file__).parent.parent / "viewer/public/volumes/manifest.json"
    names = [
        [scene["name"] for scene in json.loads(path.read_text())["scenes"]]
        for path in (tmp_path / "manifest.json", published)
    ]
    assert names[0] == names[1]


def test_export_poca_only(tmp_path):
    code = main(
        [
            "export",
            "--scenes",
            "tungsten_cube",
            "--dosages",
            "128",
            "256",
            "--out",
            str(tmp_path),
        ]
    )
    assert code == 0
    manifest = tmp_path / "manifest.json"
    assert manifest.exists()
    data = json.loads(manifest.read_text())
    assert data["methods"] == ["poca"]
    assert len(data["scenes"]) == 1
    # A ground-truth and a poca volume exist for the scene.
    assert (tmp_path / "tungsten_cube_gt.bin").exists()
    assert (tmp_path / "tungsten_cube_poca_128.bin").exists()
