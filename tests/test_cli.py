import pytest

from sem2surface import __version__
from sem2surface_cli import build_parser, main


def test_cli_exposes_version(capsys):
    parser = build_parser()
    with pytest.raises(SystemExit) as raised:
        parser.parse_args(["--version"])
    assert raised.value.code == 0
    assert capsys.readouterr().out.strip() == f"sem2surface {__version__}"


def test_cli_requires_three_images(capsys):
    with pytest.raises(SystemExit) as raised:
        main(["one.tif", "two.tif"])
    assert raised.value.code == 2
    assert "at least three" in capsys.readouterr().err


def test_cli_passes_crop_bounds_to_reconstruction(monkeypatch):
    def reconstruct(_paths, **options):
        assert options["crop_bounds"] == (10, 20, 100, 200)
        return "surface.png", None, None, None, ""

    monkeypatch.setattr("sem2surface.construct_surface", reconstruct)
    assert main(["a.tif", "b.tif", "c.tif", "--crop", "10", "20", "100", "200"]) == 0


def test_cli_passes_interpolation_options_to_reconstruction(monkeypatch):
    def reconstruct(_paths, **options):
        assert options["interpolate_missing"]
        assert options["mask_missing"]
        assert options["signal_floor"] == 10
        assert options["max_gap_area"] == 36
        assert options["flat_reference_bounds"] == (10, 20, 100, 200)
        assert options["remove_average_slope"] is False
        assert options["detector_calibration"].name == "response.json"
        return "surface.png", None, None, None, ""

    monkeypatch.setattr("sem2surface.construct_surface", reconstruct)
    assert main([
        "a.tif", "b.tif", "c.tif", "--interpolate-missing", "--mask-missing",
        "--signal-floor", "10", "--max-gap-area", "36",
        "--flat-reference", "10", "20", "100", "200", "--keep-average-slope",
        "--detector-calibration", "response.json",
    ]) == 0


def test_cli_passes_slope_orientation_and_height_sign(monkeypatch):
    def reconstruct(_paths, **options):
        assert options["orientation"] == "consistent"
        assert options["flip_height"] is True
        assert options["detector_calibration"] is None
        return "surface.png", None, None, None, ""

    monkeypatch.setattr("sem2surface.construct_surface", reconstruct)
    assert main(["a.tif", "b.tif", "c.tif", "--orientation", "consistent", "--flip-height"]) == 0
