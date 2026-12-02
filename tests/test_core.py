import json
from io import StringIO

import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import shift

from sem2surface import (
    _find_sem_data_rows,
    _fit_flat_reference,
    _interpolate_missing_signal,
    _orient_by_slope_consistency,
    _read_detector_calibration,
    compute_image_gradients,
    construct_surface,
    convert_to_grayscale,
    fit_vickers_calibration,
    get_pixel_width,
)


def test_compute_image_gradients_uses_all_five_images():
    row, column = np.meshgrid(np.arange(8), np.arange(9), indexing="ij")
    images = [100 + index * row + (5 - index) * column for index in range(5)]
    intensity, gradient_1, gradient_2 = compute_image_gradients(images)
    assert intensity.shape == (8, 9)
    assert gradient_1.shape == (8, 9)
    assert gradient_2.shape == (8, 9)
    assert np.all(np.isfinite(gradient_1))
    assert np.all(np.isfinite(gradient_2))


def test_compute_image_gradients_requires_three_images():
    with pytest.raises(ValueError, match="At least three"):
        compute_image_gradients([np.ones((4, 4)), np.ones((4, 4))])


def test_grayscale_ignores_alpha_channel():
    image = np.array([[[10, 20, 30, 0], [30, 20, 10, 255]]])
    expected = np.dot(image[..., :3], [0.299, 0.587, 0.114])
    np.testing.assert_allclose(convert_to_grayscale(image), expected)


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        (b"PixelWidth=3.25521e-007\n", 3.25521e-7),
        ("Image Pixel Size = 325.521 nm\n".encode(), 325.521e-9),
    ],
)
def test_get_pixel_width(metadata, expected, tmp_path):
    image = tmp_path / "metadata.tif"
    image.write_bytes(b"TIFF" + metadata + b"payload")
    assert get_pixel_width(image) == pytest.approx(expected)


def test_construct_surface_validates_before_opening_log(tmp_path):
    with pytest.raises(ValueError, match="At least three"):
        construct_surface([], output_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_caller_owned_log_is_not_closed():
    # Validation fails after accepting the caller's object, which must remain usable.
    stream = StringIO()
    with pytest.raises(ValueError):
        construct_surface([], log_file=stream)
    assert not stream.closed


def test_footer_detection_handles_fei_16_bit_separator():
    rng = np.random.default_rng(3)
    image = rng.integers(28000, 48000, size=(80, 64), dtype=np.uint16)
    image.flat[:12] = 65535  # Saturated specimen pixels above the separator.
    image[64] = 64512
    image[65:] = 1024
    image[68:76:3, 5:59:7] = 64512
    image[-1] = 64512

    assert _find_sem_data_rows(image) == 64


def test_footer_detection_handles_zeiss_8_bit_band():
    rng = np.random.default_rng(5)
    image = rng.integers(90, 190, size=(120, 64), dtype=np.uint8)
    image[101] = 0
    image[102:] = 255
    image[105:117:3, 4:60:6] = 0

    assert _find_sem_data_rows(image) == 102


def test_footer_detection_leaves_footer_free_image_unchanged():
    rng = np.random.default_rng(7)
    image = rng.integers(40, 220, size=(120, 64), dtype=np.uint8)

    assert _find_sem_data_rows(image) == image.shape[0]


def test_footer_detection_ignores_isolated_bright_specimen_line():
    rng = np.random.default_rng(11)
    image = rng.integers(80, 180, size=(120, 64), dtype=np.uint8)
    image[75] = 255

    assert _find_sem_data_rows(image) == image.shape[0]


def test_shared_crop_matches_precropped_detector_files(tmp_path):
    rng = np.random.default_rng(42)
    crop_bounds = (11, 7, 49, 44)
    left, top, right, bottom = crop_bounds
    originals = []
    cropped = []
    for detector in range(3):
        image = rng.integers(10_000, 40_000, size=(72, 60), dtype=np.uint16)
        footer = 53 + detector
        image[footer] = 65_535
        image[footer + 1:] = 0
        original_path = tmp_path / f"original_{detector}.tif"
        cropped_path = tmp_path / f"cropped_{detector}.tif"
        Image.fromarray(image).save(original_path)
        Image.fromarray(image[top:bottom, left:right]).save(cropped_path)
        originals.append(original_path)
        cropped.append(cropped_path)

    log = StringIO()
    _, x, y, z, _ = construct_surface(
        originals, crop_bounds=crop_bounds, pixelsize=1e-6,
        output_dir=tmp_path / "shared", log_file=log,
    )
    _, expected_x, expected_y, expected_z, _ = construct_surface(
        cropped, pixelsize=1e-6, output_dir=tmp_path / "precropped",
    )

    assert z.shape == (right - left, bottom - top)
    np.testing.assert_array_equal(x, expected_x)
    np.testing.assert_array_equal(y, expected_y)
    np.testing.assert_array_equal(z, expected_z)
    assert "SEM data rows retained: 53" in log.getvalue()
    assert "Shared crop (left, top, right, bottom): 11, 7, 49, 44" in log.getvalue()
    with pytest.raises(ValueError, match="within the common 60 × 53 detector data"):
        construct_surface(
            originals, crop_bounds=(0, 0, 60, 54), pixelsize=1e-6,
            output_dir=tmp_path / "invalid",
        )


def test_interpolation_preserves_measured_samples_and_skips_unsupported_gaps():
    row, col = np.indices((16, 20))
    expected = np.stack([100.0 + row + 2 * col + 20 * i for i in range(3)])
    images = expected.copy()
    images[0, 4:6, 8:10] = 3
    images[1, 7, 11] = np.nan
    images[0, [0, 1, 2], [0, 1, 2]] = 0
    images[2, 8:11, 3:6] = 0
    images[:, 12, 14] = 0
    before = images.copy()

    filled, skipped = _interpolate_missing_signal(images, signal_floor=3, max_gap_area=4)

    expected_fill = np.zeros(images.shape, dtype=bool)
    expected_fill[0, 4:6, 8:10] = True
    expected_fill[1, 7, 11] = True
    np.testing.assert_array_equal(filled, expected_fill)
    np.testing.assert_allclose(images[filled], expected[filled])
    np.testing.assert_array_equal(images[~filled], before[~filled])
    np.testing.assert_array_equal(skipped, (before <= 3) & ~expected_fill)
    assert skipped.sum() == 15


def test_reconstruction_interpolates_after_crop_and_records_masks(tmp_path):
    row, col = np.indices((40, 32))
    source_paths = []
    damaged_paths = []
    for detector in range(3):
        pixels = (500 + (2 + detector) * row + (4 - detector) * col).astype(np.uint16)
        original = tmp_path / f"original_{detector}.tif"
        damaged = tmp_path / f"damaged_{detector}.tif"
        if detector == 0:
            pixels[3, 11] = 0
        Image.fromarray(pixels).save(original)
        if detector == 0:
            pixels[12:14, 12:14] = 0
            pixels[0, 0] = 0
        Image.fromarray(pixels).save(damaged)
        source_paths.append(original)
        damaged_paths.append(damaged)

    options = dict(crop_bounds=(4, 3, 28, 37), pixelsize=1e-6, gaussian_filter_enabled=True)
    _, _, _, expected, _ = construct_surface(
        source_paths, output_dir=tmp_path / "original", **options
    )
    output = tmp_path / "interpolated"
    _, _, _, interpolated, warning = construct_surface(
        damaged_paths, output_dir=output, interpolate_missing=True,
        reference_bounds=(10, 3, 14, 7), **options,
    )

    patch = np.rot90(expected, k=-1)[:4, 6:10].copy()
    patch[0, 1] = np.nan
    np.testing.assert_allclose(interpolated, expected - np.nanmedian(patch), atol=1e-10)
    assert "Unfilled detector samples" in warning
    log = (output / "log.log").read_text()
    assert "4 pixels filled, 1 left unfilled" in log
    assert "Zero-height reference (10, 3, 14, 7)" in log
    assert "using 15 measured pixels" in log
    with Image.open(output / "Interpolation_mask.png") as diagnostic:
        assert diagnostic.mode == "P"
        assert diagnostic.getpixel((12, 47)) == 1
        assert diagnostic.getpixel((11, 38)) == 2


def test_masked_reconstruction_ignores_gap_values_and_exports_the_support(tmp_path):
    row, col = np.indices((42, 48))
    paths = [tmp_path / f"detector_{i}.tif" for i in range(3)]
    options = dict(
        mask_missing=True, signal_floor=50, pixelsize=1e-6,
        reference_bounds=(6, 8, 12, 14), gaussian_filter_enabled=True, save_file_type="npz",
    )
    results = []
    for level in (0, 40):
        for i, path in enumerate(paths):
            image = (1000 + (i + 1) * row + (3 - i) * col + (row * col) % (36 + 5 * i))
            if i == 0:
                image[17:25, 16:24] = level
            Image.fromarray(image.astype(np.uint16)).save(path)
        destination = tmp_path / str(level)
        _, _, _, z, warning = construct_surface(paths, output_dir=destination, **options)
        results.append(z)
        assert warning == ""
        with np.load(destination / "Surface.npz") as file:
            np.testing.assert_array_equal(file["valid"], np.isfinite(z))
            np.testing.assert_array_equal(file["Z"], z)
        unrotated = np.rot90(z, k=-1)
        assert np.isnan(unrotated[17:25, 16:24]).all()
        assert np.isfinite(z).sum() == row.size - 64
        assert np.median(unrotated[8:14, 6:12]) == pytest.approx(0, abs=1e-10)
    np.testing.assert_array_equal(*results)


def test_flat_reference_recovers_affine_drift_from_measured_blocks():
    row, col = np.indices((50, 80))
    expected = np.stack((0.2 + row * .001 - col * .003, col * .002), axis=-1)
    slopes = expected.copy()
    slopes[:, 25:] += np.sin(row[:, 25:, None] / 3)
    measured = np.ones(row.shape, dtype=bool)
    measured[18:21, 7:10] = False

    affine, quadratic = _fit_flat_reference(slopes, measured, np.s_[5:46, 2:24], StringIO())

    np.testing.assert_allclose(affine, expected, atol=.0005)
    assert quadratic is not None


def test_slope_consistency_recovers_reflected_and_rotated_principal_slopes():
    row, col = np.indices((61, 70))
    expected_rows = .25 * np.sin(.12 * row) + .002 * col
    expected_cols = .30 * np.cos(.17 * col) + .002 * row
    rotation = .9
    cosine, sine = np.cos(rotation), np.sin(rotation)
    first = cosine * expected_rows + sine * expected_cols
    second = sine * expected_rows - cosine * expected_cols
    valid = np.ones(row.shape, dtype=bool)
    valid[19:24, 21:28] = False
    first[~valid] = second[~valid] = 100

    dy, dx, warning = _orient_by_slope_consistency(first, second, valid, StringIO())

    sign = np.sign(np.vdot(dy[valid], expected_rows[valid]))
    np.testing.assert_allclose(dy[valid] * sign, expected_rows[valid], atol=.002)
    np.testing.assert_allclose(dx[valid] * sign, expected_cols[valid], atol=.002)
    assert not warning


@pytest.mark.parametrize("custom_angle", [None, 118.0])
def test_vickers_fit_samples_original_facets_and_writes_readable_responses(tmp_path, custom_angle):
    row, col = np.indices((85, 100))
    y, x = row - 36, col - 39
    inside = (np.abs(y) < 19) & (np.abs(x) < 19)
    angle = 136.0 if custom_angle is None else custom_angle
    slope = np.tan(np.deg2rad((180 - angle) / 2))
    dy = np.where(inside & (np.abs(y) > np.abs(x)), np.sign(y) * slope, 0)
    dx = np.where(inside & (np.abs(x) > np.abs(y)), np.sign(x) * slope, 0)
    slopes = np.stack((np.ones(row.shape), dy, dx))
    expected = np.array([[21000, -7000, 8000], [15000, 6000, 2400], [19000, -2200, -9000]])
    paths = [tmp_path / f"detector_{i}.tif" for i in range(len(expected))]
    offsets = np.array([(0, 0), (2, -1), (-1, 2)])
    for path, response, offset in zip(paths, expected, offsets):
        intensities = np.einsum("i,ijk->jk", response, slopes)
        displaced = shift(intensities, offset, order=1, mode="nearest")
        Image.fromarray(np.rint(displaced).astype(np.uint16)).save(path)

    options = {} if custom_angle is None else {"face_angle_deg": custom_angle}
    profile = fit_vickers_calibration(
        paths, [(58, 55), (20, 17), (20, 55), (58, 17)], (65, 20, 84, 55), **options
    )
    filename = tmp_path / "response.json"
    filename.write_text(json.dumps(profile))
    reconstructed, _, registered = _read_detector_calibration(filename, paths[::-1])

    np.testing.assert_allclose(reconstructed, expected[::-1], atol=2)
    np.testing.assert_allclose(registered, -offsets[::-1], atol=.4)
    assert profile["fit"]["rms_fraction_of_contrast"] < .01
    assert profile["fit"]["face_angle_deg"] == angle


def test_flat_reference_levels_measured_heights_by_default(tmp_path):
    rows, columns = np.indices((38, 48))
    response = [[21000, 0, 7000], [15000, 6000, 0], [19000, -5000, 0]]
    paths = [tmp_path / f"detector_{i}.tif" for i in range(len(response))]
    calibration = tmp_path / "response.json"
    calibration.write_text(json.dumps({"detectors": {
        path.name: {"response": coefficients} for path, coefficients in zip(paths, response)
    }}))
    # The feature lies beyond the unworn reference and adds a local slope.
    slope_rows = .08 + .15 * np.exp(-((columns-34)**2 + (rows-21)**2)/16)
    slope_columns = -.06 + .2 * np.exp(-((columns-34)**2 + (rows-21)**2)/16)
    for i, (path, (flat, row_gain, column_gain)) in enumerate(zip(paths, response)):
        intensity = np.rint(flat + row_gain * slope_rows + column_gain * slope_columns)
        if i == 0:
            intensity[10, 9] = 0
        Image.fromarray(intensity.astype(np.uint16)).save(path)

    def run(name, **options):
        _, _, _, z, _ = construct_surface(
            paths, pixelsize=1e-6, detector_calibration=calibration,
            flat_reference_bounds=(3, 5, 17, 29), output_dir=tmp_path / name, **options,
        )
        return np.rot90(z, k=-1)

    def patch_slopes(z):
        area = np.s_[5:29, 3:17]
        measured = np.isfinite(z[area])
        values = z[area][measured]
        design = np.column_stack((rows[area][measured], columns[area][measured], np.ones(values.size)))
        return np.linalg.lstsq(design, values, rcond=None)[0][:2]

    leveled = run("leveled")
    inclined = run("inclined", remove_average_slope=False)
    assert np.isnan(leveled[10, 9])
    assert np.isnan(inclined[10, 9])
    np.testing.assert_allclose(patch_slopes(leveled), [0, 0], atol=1e-11)
    slopes = patch_slopes(inclined)
    np.testing.assert_allclose(slopes, [.08, -.06], atol=.004)
    removed = inclined - leveled
    np.testing.assert_allclose(np.diff(removed[:, 30], axis=0), slopes[0], atol=1e-11)
    np.testing.assert_allclose(np.diff(removed[30, :], axis=0), slopes[1], atol=1e-11)


def test_sem_preview_uses_detector_orientation_without_rotating_exported_coordinates(
    tmp_path, monkeypatch,
):
    from matplotlib.axes import Axes

    images_shown = []
    imshow = Axes.imshow

    def capture(axis, data, *args, **kwargs):
        images_shown.append((np.asarray(data), kwargs))
        return imshow(axis, data, *args, **kwargs)

    monkeypatch.setattr(Axes, "imshow", capture)
    row, col = np.indices((21, 33))
    paths = [tmp_path / f"detector_{i}.tif" for i in range(3)]
    for i, path in enumerate(paths):
        detector = 1000 + (i + 2) * row + (3 - i) * col + (row * col) % (36 + 5 * i)
        Image.fromarray(detector.astype(np.uint16)).save(path)

    _, x, y, z, _ = construct_surface(
        paths, pixelsize=1e-6, save_file_type="npz", sem_image_orientation=True, output_dir=tmp_path,
    )

    assert z.shape == x.shape == y.shape == (33, 21)
    expected = np.rot90(z, k=-1)
    assert np.ptp(expected) > 0
    for preview, options in images_shown:
        np.testing.assert_array_equal(preview, expected)
        assert options["origin"] == "upper"
    assert images_shown[0][1]["extent"] == (0, 32, 20, 0)
    with np.load(tmp_path / "Surface.npz") as exported:
        np.testing.assert_array_equal(exported["Z"], z)


def test_calibrated_reconstruction_labels_validated_gaps_and_keeps_open_gaps_blank(tmp_path):
    row, col = np.indices((72, 81))
    phase = 2 * np.pi * row / 12
    expected = 1.5 * np.cos(phase)
    slope = -3 * np.tan(np.pi / 12) * np.sin(phase)
    brightness = 1 + .08 * np.cos(2 * np.pi * col / 6)
    response = [[21000, 0, 7000], [15000, 6000, 0], [19000, -5000, 0]]
    paths = [tmp_path / f"detector_{i}.tif" for i in range(3)]
    calibration = tmp_path / "response.json"
    calibration.write_text(json.dumps({"detectors": {
        path.name: {"response": coefficients, "offset": 250}
        for path, coefficients in zip(paths, response)
    }}))
    gap = np.s_[31:39, 50:57]
    open_gap = np.s_[:5, 15:19]
    for i, (path, coefficients) in enumerate(zip(paths, response)):
        detector = np.rint(250 + brightness * (coefficients[0] + coefficients[1] * slope))
        detector = detector.astype(np.uint16)
        if i == 0:
            detector[gap] = 0
            detector[open_gap] = 0
        Image.fromarray(detector).save(path)

    output = tmp_path / "calibrated"
    _, _, _, z, _ = construct_surface(
        paths, output_dir=output, pixelsize=1e-6, save_file_type="npz",
        detector_calibration=calibration, reference_bounds=(0, 0, 10, 1),
    )

    with np.load(output / "Surface.npz") as data:
        assisted = np.rot90(data["model_assisted"], k=-1)
        valid = np.rot90(data["valid"], k=-1)
    assert assisted[gap].all()
    assert assisted.sum() == 56
    assert not valid[open_gap].any()
    np.testing.assert_array_equal(valid, np.isfinite(np.rot90(z, k=-1)))
    measured = valid & ~assisted
    np.testing.assert_allclose(
        np.rot90(z, k=-1)[measured], expected[measured] - 1.5, atol=.002,
    )
    csv_output = tmp_path / "csv"
    construct_surface(
        paths, output_dir=csv_output, pixelsize=1e-6, save_file_type="csv",
        detector_calibration=calibration, reference_bounds=(0, 0, 10, 1),
    )
    matrix = np.loadtxt(csv_output / "Surface.csv", delimiter=",")
    np.testing.assert_array_equal(matrix[:, 3].reshape(z.shape), np.rot90(assisted))
