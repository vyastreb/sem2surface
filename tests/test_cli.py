import pytest

from sem2surface_cli import build_parser, main


def test_cli_exposes_version(capsys):
    parser = build_parser()
    with pytest.raises(SystemExit) as raised:
        parser.parse_args(["--version"])
    assert raised.value.code == 0
    assert "0.2.2" in capsys.readouterr().out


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
