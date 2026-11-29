"""Tests for the command line entry point."""

import logging

from tslearn_tour.cli import build_config, describe_path, main, parse_args
from tslearn_tour.config import REPO_ROOT


def test_cli_overrides_reach_config(tmp_path):
    cfg = build_config(
        parse_args(["--seed", "5", "--n-clusters", "4", "--figures-dir", str(tmp_path)])
    )
    assert cfg.data.seed == 5
    assert cfg.model.n_clusters == 4
    assert cfg.figures_dir == tmp_path


def test_describe_path_is_repo_relative(tmp_path):
    assert describe_path(REPO_ROOT / "figures" / "a.png") == "figures/a.png"
    assert describe_path(tmp_path) == str(tmp_path)


def test_cli_writes_reported_lines_to_output_log(caplog, tmp_path):
    caplog.set_level(logging.INFO)
    output_log = tmp_path / "logs" / "output.log"
    main(["--output-log", str(output_log), "--figures-dir", str(tmp_path / "figures")])
    text = output_log.read_text(encoding="utf-8")
    assert "  data shape: (3, 5, 1)" in text  # printed in the article
    assert "  resampled shape: (3, 10, 1)" in text  # printed in the article
    assert "  DTW distance: 1.41" in text
    assert (tmp_path / "figures" / "kshape_centroids.png").is_file()
    assert text == "".join(f"{record.getMessage()}\n" for record in caplog.records)
