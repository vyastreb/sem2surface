from unittest.mock import Mock

import numpy as np
from PIL import Image

from sem2surface_gui import SEMto3Dinterface, _prepare_preview_image, _shade_crop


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
