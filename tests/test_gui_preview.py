from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image

from sem2surface_gui import (
    SEMto3Dinterface,
    _SignalCoverage,
    _VickersDialog,
    _detector_preview,
    _prepare_preview_image,
    _shade_crop,
)


def test_prepare_preview_image_scales_16_bit_sem_data():
    pixels = np.linspace(1024, 64512, 48, dtype=np.uint16).reshape(6, 8)
    source = Image.fromarray(pixels)

    preview = _prepare_preview_image(source)

    assert preview.mode == "RGB"
    assert preview.size == source.size
    assert preview.getextrema() == ((0, 255), (0, 255), (0, 255))


def test_prepare_preview_image_keeps_standard_rgb_values():
    pixels = np.array([[[12, 34, 56], [78, 90, 123]]], dtype=np.uint8)
    source = Image.fromarray(pixels, mode="RGB")

    preview = _prepare_preview_image(source)

    np.testing.assert_array_equal(np.asarray(preview), pixels)


def test_crop_preview_shades_discarded_pixels_on_all_four_sides():
    preview = Image.new("RGB", (10, 8), (230, 160, 90))

    shaded = np.asarray(_shade_crop(preview, (4, 2, 14, 12), (20, 16)))

    kept = np.zeros((8, 10), dtype=bool)
    kept[1:6, 2:7] = True
    expected = np.empty((8, 10, 3), dtype=np.uint8)
    expected[kept] = (230, 160, 90)
    expected[~kept] = (23, 16, 9)
    np.testing.assert_array_equal(shaded, expected)


def test_reconstruction_preview_is_unshaded_with_an_active_crop(tmp_path, monkeypatch):
    source = Image.new("RGB", (20, 16), (230, 160, 90))
    path = tmp_path / "Surface_FFT.png"
    source.save(path)
    monkeypatch.setattr("sem2surface_gui.ImageTk.PhotoImage", lambda image: image)

    ui = SEMto3Dinterface.__new__(SEMto3Dinterface)
    ui.crop_bounds = (4, 2, 14, 12)
    ui.result_canvas = Mock()
    ui.result_canvas.winfo_width.return_value = 30
    ui.result_canvas.winfo_height.return_value = 26

    ui.display_reconstruction(path)

    np.testing.assert_array_equal(ui.result_canvas.image, source)


def test_coverage_selection_uses_original_coordinates_after_enlarging_crop():
    coverage = _SignalCoverage.__new__(_SignalCoverage)
    coverage.view = (10, 20, 330, 220)
    coverage.source_bounds = (230, 400, 390, 500)
    x, y = coverage._canvas_point((274, 453))

    assert (x, y) == (98, 126)
    assert coverage._image_point(SimpleNamespace(x=x, y=y)) == (274, 453)
    assert coverage._image_point(SimpleNamespace(x=400, y=0)) == (390, 400)


def test_detector_pane_fits_the_crop_without_the_surrounding_pixels(monkeypatch):
    pixels = np.full((24, 35), 65535, dtype=np.uint16)
    crop = (10, 5, 14, 8)
    active = np.arange(12, dtype=np.uint16).reshape(3, 4) + 6000
    pixels[5:8, 10:14] = active
    monkeypatch.setattr("sem2surface_gui.ImageTk.PhotoImage", lambda image: image)

    ui = SEMto3Dinterface.__new__(SEMto3Dinterface)
    ui.detector_images = [pixels]
    ui.crop_bounds = crop
    canvas = Mock()
    canvas.winfo_width.return_value = 86
    canvas.winfo_height.return_value = 86
    ui.detector_canvases = [canvas]
    ui.filename_labels = [Mock()]
    ui.filepaths = [Path("detector.tif")]
    ui.image_references = [None]

    ui.update_images()

    shown = ui.image_references[0]
    assert shown.size == (80, 60)
    expected = _detector_preview(active, (80, 80), enlarge=True)
    np.testing.assert_array_equal(shown, expected)


def test_vickers_zoom_preserves_original_detector_coordinates():
    dialog = _VickersDialog.__new__(_VickersDialog)
    dialog.bounds = (230, 400, 390, 525)
    dialog.view = (30, 20, 640, 500)

    x, y = dialog._canvas_point((274, 453))

    assert (x, y) == (206, 232)
    assert dialog._image_point(SimpleNamespace(x=x, y=y)) == (274, 453)
