from pathlib import Path

import pytest

from src.utils.config import get_diffusion_config, load_config

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "config_rel,expected_name,expected_bands",
    [
        ("configs/chikusei.yaml", "Chikusei", 128),
        ("configs/houston2018.yaml", "Houston2018", 50),
        ("configs/pavia_centre.yaml", "Pavia_Centre", 102),
    ],
)
def test_load_benchmark_configs(config_rel: str, expected_name: str, expected_bands: int) -> None:
    cfg = load_config(REPO_ROOT, config_rel)
    assert cfg["dataset"]["name"] == expected_name
    assert cfg["dataset"]["bands"] == expected_bands
    assert cfg["codec"]["bands"] == expected_bands
    assert cfg["diffusion"]["sample_steps"] == 5
    assert cfg["phase1"]["epochs"] == 300
    assert cfg["phase2"]["epochs"] == 60
    assert cfg["phase3"]["epochs"] == 30

    diff_x4 = get_diffusion_config(cfg, scale=4)
    diff_x8 = get_diffusion_config(cfg, scale=8)
    assert diff_x4["denoiser"]["res_blocks"] == 2
    assert diff_x8["denoiser"]["res_blocks"] == 3
    assert diff_x4["latent"] == cfg["codec"]["latent"]


def test_load_config_resolves_relative_root(tmp_path: Path) -> None:
    cfg_path = tmp_path / "toy.yaml"
    cfg_path.write_text(
        "dataset:\n"
        "  name: Toy\n"
        "  root: dataset/Toy\n"
        "  bands: 16\n"
        "codec:\n"
        "  latent:\n"
        "    z_channels: 8\n"
        "diffusion:\n"
        "  denoiser:\n"
        "    res_blocks: 2\n",
        encoding="utf-8",
    )
    cfg = load_config(tmp_path, cfg_path)
    assert cfg["dataset"]["root"] == str(tmp_path.resolve() / "dataset/Toy")
    assert cfg["dataset"]["splits"] == {"train": "train", "val": "val", "test": "test"}
    assert cfg["diffusion"]["latent"]["z_channels"] == 8
