"""Core routines for reconstructing surfaces from multi-detector SEM images."""

from __future__ import annotations

import datetime as _datetime
import json
import operator
import re
import warnings
from functools import lru_cache
from inspect import signature
from pathlib import Path
from typing import IO, Sequence

import matplotlib

# The core only writes figures. A non-interactive backend also makes the module
# safe to call from the GUI worker thread and on headless machines.
matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.path import Path as Polygon
from mpl_toolkits.axes_grid1 import make_axes_locatable
from PIL import Image, ImageDraw
from scipy.fft import dctn, idctn, irfft2, rfft2
from scipy.ndimage import binary_erosion, find_objects, gaussian_filter, label, shift, sobel
from scipy.sparse import csr_matrix, eye
from scipy.sparse.linalg import LinearOperator, cg, spsolve
from scipy.spatial import cKDTree
from skimage.registration import phase_cross_correlation
from skimage.transform import radon


__version__ = "0.3.0"
DEFAULT_PIXEL_SIZE = 1e-6
DEFAULT_SIGNAL_FLOOR = 0.0
DEFAULT_MAX_GAP_AREA = 64
DEFAULT_VICKERS_FACE_ANGLE = 136.0
_PIXEL_WIDTH_TAGS = ("PixelWidth=", "Image Pixel Size =")
CropBounds = tuple[int, int, int, int]

plt.rcParams["font.family"] = "serif"


def write_vtk(
    filename: str | Path, X: np.ndarray, Y: np.ndarray, z: np.ndarray,
    *, model_assisted: np.ndarray | None = None,
) -> None:
    """Write a surface as a VTK XML structured grid."""
    try:
        import vtk
    except ImportError as exc:  # pragma: no cover - optional package
        raise RuntimeError(
            "VTK export requires: pip install 'sem2surface[vtk]'"
        ) from exc

    X, Y, Z = np.asarray(X), np.asarray(Y), np.asarray(z)
    if not (X.shape == Y.shape == Z.shape):
        raise ValueError("X, Y, and Z must have the same dimensions")
    if X.ndim != 2:
        raise ValueError("X, Y, and Z must be two-dimensional")
    if model_assisted is not None and model_assisted.shape != Z.shape:
        raise ValueError("The model-assisted mask must match Z")

    ny, nx = X.shape
    hidden = ~np.isfinite(Z)
    points = vtk.vtkPoints()
    for j in range(ny):
        for i in range(nx):
            height = 0.0 if hidden[j, i] else float(Z[j, i])
            points.InsertNextPoint(float(X[j, i]), float(Y[j, i]), height)

    grid = vtk.vtkStructuredGrid()
    grid.SetDimensions(nx, ny, 1)
    grid.SetPoints(points)
    for point in np.flatnonzero(hidden):
        grid.BlankPoint(int(point))

    z_values = vtk.vtkDoubleArray()
    z_values.SetName("Z-Value")
    z_values.SetNumberOfComponents(1)
    z_values.SetNumberOfTuples(nx * ny)
    for j in range(ny):
        for i in range(nx):
            z_values.SetValue(j * nx + i, float(Z[j, i]))
    grid.GetPointData().SetScalars(z_values)
    if model_assisted is not None:
        provenance = vtk.vtkUnsignedCharArray()
        provenance.SetName("ModelAssisted")
        for value in model_assisted.flat:
            provenance.InsertNextValue(int(value))
        grid.GetPointData().AddArray(provenance)

    writer = vtk.vtkXMLStructuredGridWriter()
    writer.SetFileName(str(filename))
    writer.SetInputData(grid)
    if writer.Write() != 1:
        raise OSError(f"VTK failed to write {filename}")


def log(log_file: IO[str], text: str) -> None:
    """Write a message to both stdout and the reconstruction log."""
    print("*     " + text)
    log_file.write(text + "\n")
    log_file.flush()


def parabolic_surface(params: Sequence[float], X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Return a centred separable paraboloid with radii ``a`` and ``b``."""
    a, b, c = params
    x0 = 0.5 * (np.max(X) + np.min(X))
    y0 = 0.5 * (np.max(Y) + np.min(Y))
    return (X - x0) ** 2 / (2 * a) + (Y - y0) ** 2 / (2 * b) + c


def objective_function(
    params: Sequence[float], X: np.ndarray, Y: np.ndarray, Z: np.ndarray
) -> float:
    return float(np.sum((Z - parabolic_surface(params, X, Y)) ** 2))


def remove_outside_central_circle(img: np.ndarray) -> np.ndarray:
    """Return a copy with pixels outside the largest central circle set to zero."""
    modified = np.asarray(img).copy()
    rows, columns = np.ogrid[: modified.shape[0], : modified.shape[1]]
    radius = min(modified.shape) // 2
    center_row = modified.shape[0] // 2
    center_column = modified.shape[1] // 2
    outside = (rows - center_row) ** 2 + (columns - center_column) ** 2 > radius**2
    modified[outside] = 0
    return modified


def _parse_length(value: str) -> float | None:
    match = re.search(
        r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*([a-zA-Zµμ]*)",
        value,
    )
    if not match:
        return None
    magnitude = float(match.group(1))
    unit = match.group(2).lower().replace("μ", "µ")
    factors = {
        "": 1.0,
        "m": 1.0,
        "meter": 1.0,
        "meters": 1.0,
        "nm": 1e-9,
        "nanometer": 1e-9,
        "nanometers": 1e-9,
        "um": 1e-6,
        "µm": 1e-6,
        "micron": 1e-6,
        "microns": 1e-6,
        "micrometer": 1e-6,
        "micrometers": 1e-6,
        "mm": 1e-3,
        "cm": 1e-2,
    }
    factor = factors.get(unit)
    if factor is None:
        return None
    result = magnitude * factor
    return result if np.isfinite(result) and result > 0 else None


def get_pixel_width(filename: str | Path) -> float:
    """Read the physical pixel width, in metres, from SEM TIFF metadata."""
    path = Path(filename)
    content = path.read_bytes().decode("ISO-8859-1")
    for tag in _PIXEL_WIDTH_TAGS:
        start = content.find(tag)
        if start < 0:
            continue
        start += len(tag)
        ends = [
            position
            for position in (content.find("\n", start), content.find("\x00", start))
            if position >= 0
        ]
        raw_value = content[start : min(ends, default=len(content))].strip()
        value = _parse_length(raw_value)
        if value is not None:
            return value
    raise ValueError(
        f"No physical pixel width was found in {path.name}; enter it manually."
    )


def reconstruct_surface_fft(
    gradient_rows: np.ndarray, gradient_columns: np.ndarray, cutoff: float = 0.0
) -> np.ndarray:
    """Integrate two gradients using the Frankot-Chellappa FFT method.

    ``cutoff`` is a fraction of the Nyquist frequency and must be in [0, 1].
    Historical frequency normalization is retained so existing calibration
    factors remain valid, while ``fftfreq`` fixes odd-sized images.
    """
    gx = np.asarray(gradient_rows, dtype=np.float64)
    gy = np.asarray(gradient_columns, dtype=np.float64)
    if gx.shape != gy.shape or gx.ndim != 2:
        raise ValueError("Both gradients must be two-dimensional and have the same shape")
    if not 0 <= cutoff <= 1:
        raise ValueError("FFT cutoff must be between 0 and 1")

    rows, columns = gx.shape
    row_frequencies = np.fft.fftfreq(rows) * rows
    column_frequencies = np.fft.fftfreq(columns) * columns
    k_columns, k_rows = np.meshgrid(column_frequencies, row_frequencies)

    transformed_x = np.fft.fft2(gx)
    transformed_y = np.fft.fft2(gy)
    if cutoff > 0:
        cutoff_squared = (min(rows, columns) * cutoff / 2) ** 2
        high_frequency = k_rows**2 + k_columns**2 > cutoff_squared
        transformed_x[high_frequency] = 0
        transformed_y[high_frequency] = 0

    denominator = k_rows**2 + k_columns**2
    transformed_surface = np.zeros_like(transformed_x, dtype=np.complex128)
    nonzero = denominator > 0
    transformed_surface[nonzero] = (
        -1j
        * (
            k_rows[nonzero] * transformed_x[nonzero]
            + k_columns[nonzero] * transformed_y[nonzero]
        )
        / denominator[nonzero]
    )
    surface = np.fft.ifft2(transformed_surface).real
    return surface - np.mean(surface)


# Backwards-compatible spelling used by v0.1 scripts.
reconstruct_surface_FFT = reconstruct_surface_fft


def _reconstruct_masked_fft(
    gradient_rows: np.ndarray, gradient_columns: np.ndarray, valid: np.ndarray,
    *, free_edges: bool = False,
) -> np.ndarray:
    """Integrate gradients on a connected mask with FFT preconditioning."""
    rows, columns = valid.shape
    scale = min(rows, columns)
    row_factor, column_factor = rows / scale, columns / scale
    row_edges = valid & np.roll(valid, -1, axis=0)
    column_edges = valid & np.roll(valid, -1, axis=1)
    if free_edges:
        row_edges[-1] = False
        column_edges[:, -1] = False
    row_targets = np.where(
        row_edges, (gradient_rows + np.roll(gradient_rows, -1, axis=0)) * np.pi / scale, 0
    )
    column_targets = np.where(
        column_edges, (gradient_columns + np.roll(gradient_columns, -1, axis=1)) * np.pi / scale, 0
    )

    def divergence(vertical: np.ndarray, horizontal: np.ndarray) -> np.ndarray:
        grid = np.roll(vertical, 1, axis=0) - vertical
        grid += np.roll(horizontal, 1, axis=1) - horizontal
        return grid[valid]

    def embed(samples: np.ndarray) -> np.ndarray:
        grid = np.zeros(valid.shape)
        grid[valid] = samples
        return grid

    def multiply(samples: np.ndarray) -> np.ndarray:
        grid = embed(samples)
        vertical = (np.roll(grid, -1, axis=0) - grid) * (row_factor**2 * row_edges)
        horizontal = (np.roll(grid, -1, axis=1) - grid) * (column_factor**2 * column_edges)
        return divergence(vertical, horizontal) + samples.mean()

    if free_edges:
        row_freq = np.sin(np.pi * np.arange(rows) / (2 * rows)) * row_factor
        col_freq = np.sin(np.pi * np.arange(columns) / (2 * columns)) * column_factor
    else:
        row_freq = np.sin(np.pi * np.arange(rows) / rows) * row_factor
        col_freq = np.sin(np.pi * np.arange(columns // 2 + 1) / columns) * column_factor
    eigenvalues = 4 * (row_freq[:, None] ** 2 + col_freq[None, :] ** 2)
    eigenvalues[0, 0] = 1

    def precondition(samples: np.ndarray) -> np.ndarray:
        if free_edges:
            spectrum = dctn(embed(samples), norm="ortho") / eigenvalues
            return idctn(spectrum, norm="ortho")[valid]
        spectrum = rfft2(embed(samples)) / eigenvalues
        return irfft2(spectrum, s=valid.shape)[valid]

    rhs = divergence(row_factor * row_targets, column_factor * column_targets)
    shape = (rhs.size, rhs.size)
    operator = LinearOperator(shape, matvec=multiply, dtype=np.float64)
    preconditioner = LinearOperator(shape, matvec=precondition, dtype=np.float64)
    # SciPy 1.10 and 1.11 use tol, while newer versions expose rtol.
    tolerance = {"rtol" if "rtol" in signature(cg).parameters else "tol": 1e-6}
    heights, status = cg(
        operator, rhs, M=preconditioner, maxiter=500, atol=0.0, **tolerance
    )
    if status != 0:
        raise RuntimeError("Masked FFT integration did not converge. Try a tighter crop.")
    z = np.full(valid.shape, np.nan)
    z[valid] = heights - heights.mean()
    return z


def _fit_flat_reference(
    gradients: np.ndarray, measured: np.ndarray, area: tuple[slice, slice], log_file: IO[str]
) -> tuple[np.ndarray, np.ndarray | None]:
    """Estimate a smooth apparent slope from block medians on the unworn surface."""
    rows, columns = measured.shape
    y = np.linspace(-1, 1, rows)[:, None]
    x = np.linspace(-1, 1, columns)[None, :]
    y, x = np.broadcast_arrays(y, x)
    basis = np.stack((np.ones(measured.shape), x, y, x*x, x*y, y*y), axis=-1)
    patch = gradients[area]
    patch_support = measured[area]
    patch_basis = basis[area]
    block_h, block_w = max(1, patch.shape[0] // 10), max(1, patch.shape[1] // 7)
    samples, design = [], []
    for row in range(0, patch.shape[0], block_h):
        for col in range(0, patch.shape[1], block_w):
            block = np.s_[row:row+block_h, col:col+block_w]
            use = patch_support[block]
            if use.sum() * 2 < use.size:
                continue
            samples.append(np.median(patch[block][use], axis=0))
            design.append(np.mean(patch_basis[block][use], axis=0))
    if len(samples) < 3:
        raise ValueError("Select a larger flat reference with signal from every detector")
    design, samples = np.asarray(design), np.asarray(samples)
    affine, _, rank, _ = np.linalg.lstsq(design[:, :3], samples, rcond=None)
    if rank < 3:
        raise ValueError("The flat reference must have measured signal across both axes")
    quadratic, _, rank, _ = np.linalg.lstsq(design, samples, rcond=None)
    error = np.sqrt(np.mean((design[:, :3] @ affine - samples) ** 2))
    log(log_file, f"Flat reference affine slope fit RMS: {error:.6g} over {len(samples)} blocks")
    return basis[..., :3] @ affine, basis @ quadratic if rank == 6 else None


def _level_flat_reference(
    z: np.ndarray, area: tuple[slice, slice], measured: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract the inclination fitted to measured heights in the flat strip."""
    heights = z[area]
    take = measured & np.isfinite(heights)
    rows, columns = np.nonzero(take)
    values = heights[take]
    if values.size < 3:
        raise ValueError("Select a larger flat reference with usable heights")
    row_center, column_center = rows.mean(), columns.mean()
    design = np.column_stack((rows - row_center, columns - column_center))
    slopes, _, rank, _ = np.linalg.lstsq(design, values - values.mean(), rcond=None)
    if rank < 2:
        raise ValueError("The flat reference needs usable heights across both image directions")
    row_offset = np.arange(z.shape[0]) - (area[0].start + row_center)
    column_offset = np.arange(z.shape[1]) - (area[1].start + column_center)
    return z - slopes[0] * row_offset[:, None] - slopes[1] * column_offset, slopes


def _save_drift_comparison(
    filename: Path, surfaces: list[tuple[str, np.ndarray]], flat: tuple[slice, slice]
) -> None:
    figure, grid = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
    valid_values = np.concatenate([height[np.isfinite(height)] for _, height in surfaces])
    limit = max(float(np.percentile(np.abs(valid_values), 98)), 1e-10)
    colour = plt.get_cmap("RdBu_r").with_extremes(bad="#dcdcdc")
    for axis, (title, height) in zip(grid.flat, surfaces):
        plotted = axis.imshow(height, cmap=colour, vmin=-limit, vmax=limit, interpolation="none")
        observed = height[flat]
        lo, hi = np.nanpercentile(observed, [5, 95])
        axis.set_title(f"{title}\nFlat strip 5th–95th span · {hi - lo:.2f} µm", fontsize=10)
        axis.add_patch(plt.Rectangle(
            (flat[1].start - .5, flat[0].start - .5),
            flat[1].stop - flat[1].start, flat[0].stop - flat[0].start,
            fill=False, edgecolor="#e8a128", linewidth=1.2,
        ))
        axis.set_axis_off()
    for axis in list(grid.flat)[len(surfaces):]:
        axis.set_visible(False)
    figure.colorbar(plotted, ax=grid, label="Relative height (µm)", shrink=.88, extend="both")
    figure.savefig(filename, dpi=170)
    plt.close(figure)


def compute_image_gradients(
    imgs: Sequence[np.ndarray],
    *,
    valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the intensity image and two normalized principal images."""
    if len(imgs) < 3:
        raise ValueError("At least three detector images are required")
    shapes = {np.asarray(img).shape for img in imgs}
    if len(shapes) != 1:
        raise ValueError("All input images must have the same shape")
    if len(next(iter(shapes))) != 2:
        raise ValueError("Detector images must be two-dimensional")

    image_stack = np.asarray(imgs, dtype=np.float64)
    if valid is None:
        image_matrix = image_stack.reshape(image_stack.shape[0], -1)
    else:
        image_matrix = image_stack[:, valid]
        image_stack = np.where(valid, image_stack, 0)
    correlation = image_matrix @ image_matrix.T
    eigenvectors, _, _ = np.linalg.svd(correlation, full_matrices=False)

    # Eigenvector signs are arbitrary. Fix each one by its largest loading so
    # different BLAS implementations produce consistent output.
    for component in range(3):
        pivot = int(np.argmax(np.abs(eigenvectors[:, component])))
        if eigenvectors[pivot, component] < 0:
            eigenvectors[:, component] *= -1

    principal = np.tensordot(eigenvectors[:, :3].T, image_stack, axes=(1, 0))
    intensity, component_1, component_2 = principal
    if np.mean(intensity) < 0:
        intensity *= -1
        component_1 *= -1
        component_2 *= -1

    threshold = max(float(np.max(np.abs(intensity))) * 1e-12, np.finfo(float).tiny)
    signs = np.where(intensity < 0, -1.0, 1.0)
    safe_intensity = np.where(np.abs(intensity) > threshold, intensity, signs * threshold)
    return intensity, component_1 / safe_intensity, component_2 / safe_intensity


def convert_to_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert an RGB/RGBA array to floating-point grayscale."""
    array = np.asarray(img)
    if array.ndim == 2:
        return array
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError(f"Unsupported image shape: {array.shape}")
    return np.dot(array[..., :3], [0.299, 0.587, 0.114])


def _read_image(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        array = np.asarray(image)
    return np.asarray(convert_to_grayscale(array), dtype=np.float64)


def _find_sem_data_rows(image: np.ndarray) -> int:
    """Return the number of rows above a SEM annotation footer.

    FEI and Zeiss exports use different bit depths and footer layouts, but both
    place a nearly uniform bright separator near the bottom of the image.  A
    separator is accepted only when the pixels below it have a substantially
    different median intensity, which avoids treating an isolated bright line
    in the specimen as a footer.
    """
    array = np.asarray(image, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("Footer detection requires a two-dimensional image")
    rows, columns = array.shape
    if rows < 16 or columns < 16:
        return rows

    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return rows
    low, high = np.percentile(finite, (0.1, 99.9))
    intensity_span = float(high - low)
    if not np.isfinite(intensity_span) or intensity_span <= 0:
        return rows

    # The 3% tolerance includes FEI separator values (64512) when a few
    # saturated specimen pixels raise the 99.9th percentile to 65535.
    bright_threshold = high - 0.03 * intensity_span
    bright_fraction = np.mean(array >= bright_threshold, axis=1)
    first_candidate = max(1, int(np.ceil(0.5 * rows)))
    minimum_footer_rows = max(4, int(np.ceil(0.01 * rows)))
    candidate_stop = rows - minimum_footer_rows + 1

    for row in range(first_candidate, candidate_stop):
        if bright_fraction[row] < 0.98 or bright_fraction[row - 1] >= 0.5:
            continue
        preceding_rows = min(64, row)
        specimen_median = float(np.nanmedian(array[row - preceding_rows : row]))
        footer_median = float(np.nanmedian(array[row:]))
        if abs(footer_median - specimen_median) >= 0.10 * intensity_span:
            return row
    return rows


def _load_detector_data(
    paths: Sequence[Path], log_file: IO[str] | None = None
) -> list[np.ndarray]:
    """Load detector data above the earliest annotation footer."""
    images = [_read_image(path) for path in paths]
    widths = {image.shape[1] for image in images}
    if len(widths) != 1:
        raise ValueError("All detector images must have the same width")

    crop_rows = [_find_sem_data_rows(image) for image in images]
    data_rows = min(crop_rows)
    if data_rows < 2:
        raise ValueError("Automatic footer detection left too little image data")
    if log_file is not None:
        for path, image, rows in zip(paths, images, crop_rows):
            if rows < image.shape[0]:
                log(
                    log_file,
                    f"SEM annotation footer detected in {path.name}: "
                    f"removed {image.shape[0] - rows} rows",
                )
        log(log_file, f"SEM data rows retained: {data_rows}")
    return [image[:data_rows] for image in images]


def _fill_harmonic(image: np.ndarray, mask: np.ndarray) -> None:
    """Solve for missing pixels using their four neighbours and fixed measured boundaries."""
    pixels = np.flatnonzero(mask)
    if not pixels.size:
        return
    unknown_ids = np.full(image.size, -1, dtype=np.intp)
    unknown_ids[pixels] = np.arange(pixels.size)
    width = image.shape[1]
    neighbours = pixels[:, None] + np.array([-width, -1, 1, width])
    adjacent = unknown_ids[neighbours]
    unknown_neighbours = adjacent >= 0
    rows, sides = np.nonzero(unknown_neighbours)
    adjacency = csr_matrix(
        (np.ones(rows.size), (rows, adjacent[rows, sides])),
        shape=(pixels.size, pixels.size),
    )
    boundary = np.where(unknown_neighbours, 0.0, image.ravel()[neighbours]).sum(axis=1)
    image.flat[pixels] = spsolve(4 * eye(pixels.size, format="csr") - adjacency, boundary)


def _missing_signal(images: np.ndarray, signal_floor: float) -> np.ndarray:
    return ~np.isfinite(images) | (images <= signal_floor)


def _read_detector_calibration(
    filename: Path, paths: Sequence[Path],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        if len({path.name for path in paths}) != len(paths):
            raise ValueError("Detector filenames must be distinct for a calibration lookup")
        calibration = json.loads(filename.read_text(encoding="utf-8"))["detectors"]
        rows = [calibration[path.name] for path in paths]
        response = np.asarray([row["response"] for row in rows], dtype=float)
        offsets = np.asarray([row.get("offset", 0) for row in rows], dtype=float)
        registration = np.asarray([row.get("shift_rc", (0, 0)) for row in rows], dtype=float)
    except (TypeError, KeyError, ValueError, OSError) as exc:
        raise ValueError(f"Unable to read detector calibration {filename.name}: {exc}") from exc
    if (
        response.shape != (len(paths), 3) or offsets.shape != (len(paths),)
        or registration.shape != (len(paths), 2)
        or not all(np.isfinite(values).all() for values in (response, offsets, registration))
        or np.any(response[:, 0] <= 0) or np.linalg.matrix_rank(response) != 3
    ):
        raise ValueError("Calibration needs finite offsets, shifts and independent detector responses")
    return response, offsets, registration


def _register_detector(
    image: np.ndarray, shift_rc: np.ndarray, signal_floor: float,
) -> np.ndarray:
    if not shift_rc.any():
        return image
    usable = ~_missing_signal(image, signal_floor)
    weight = shift(usable.astype(float), shift_rc, order=1, mode="constant")
    registered = shift(np.where(usable, image, 0), shift_rc, order=1, mode="constant")
    return np.where(weight >= 1 - 1e-8, registered, np.nan)


def _vickers_registration(
    images: np.ndarray, corners: np.ndarray, signal_floor: float,
) -> np.ndarray:
    rows, columns = images.shape[1:]
    margin = max(4, int(np.ptp(corners, axis=0).max() / 4))
    left, top = np.maximum(0, np.floor(corners.min(axis=0)).astype(int) - margin)
    right, bottom = np.minimum(
        (columns, rows), np.ceil(corners.max(axis=0)).astype(int) + margin + 1
    )
    window = np.outer(np.hanning(bottom - top), np.hanning(right - left))
    features = []
    for image in images[:, top:bottom, left:right]:
        usable = ~_missing_signal(image, signal_floor)
        if not usable.any():
            raise ValueError("The imprint needs usable signal in every detector")
        # Edge magnitude is less sensitive to complementary detector shading
        # than a correlation of the raw intensities.
        softened = gaussian_filter(np.where(usable, image, np.median(image[usable])), .8)
        edges = np.hypot(sobel(softened, axis=0), sobel(softened, axis=1))
        shared = binary_erosion(usable, iterations=2)
        weight = window * shared
        if not weight.any():
            raise ValueError("The imprint needs usable signal in every detector")
        feature = (edges - np.average(edges, weights=weight)) * weight
        if np.linalg.norm(feature) <= np.finfo(float).eps:
            raise ValueError("No matching edges are visible around the imprint in a detector")
        features.append(feature)

    reference, *others = features
    registration = np.zeros((len(features), 2))
    for index, feature in enumerate(others, start=1):
        offset, _, _ = phase_cross_correlation(
            reference, feature, upsample_factor=10, normalization=None
        )
        aligned = shift(feature, offset, order=1, mode="constant")
        denominator = np.linalg.norm(reference) * np.linalg.norm(aligned)
        score = np.sum(reference * aligned) / denominator if denominator else 0
        if not np.all(np.isfinite(offset)) or np.max(np.abs(offset)) > margin / 2 or score < .2:
            raise ValueError(f"Could not align detector {index + 1} reliably around the imprint")
        registration[index] = offset
    return registration


def _detector_saturation(path: Path) -> float:
    with Image.open(path) as image:
        if image.mode in ("1", "L", "LA", "P", "RGB", "RGBA"):
            return 255.0
        if image.mode.startswith("I;16"):
            return 65535.0
    return np.inf


def fit_vickers_calibration(
    img_names: Sequence[str | Path],
    corners_xy: Sequence[Sequence[float]],
    flat_bounds: CropBounds,
    *,
    signal_floor: float = DEFAULT_SIGNAL_FLOOR,
    face_angle_deg: float = DEFAULT_VICKERS_FACE_ANGLE,
) -> dict:
    """Fit a response profile from four Vickers corners and a flat patch.

    Coordinates are in the first detector's original image, in column, row
    order. The flat rectangle uses exclusive right and bottom bounds.
    `face_angle_deg` is the included angle between opposite faces.
    """
    paths = [Path(name).expanduser() for name in img_names]
    if not 3 <= len(paths) <= 5 or len({path.name for path in paths}) != len(paths):
        raise ValueError("Select three to five detector images with distinct filenames")
    if not np.isfinite(signal_floor):
        raise ValueError("Signal floor must be finite")
    if not 0 < face_angle_deg < 180:
        raise ValueError("The opposite-face angle must be between 0 and 180 degrees")
    facet_slope = np.tan(np.deg2rad((180 - face_angle_deg) / 2))
    images = np.stack(_load_detector_data(paths))
    rows, columns = images.shape[1:]
    corners = np.asarray(corners_xy, dtype=float)
    if (
        corners.shape != (4, 2) or not np.isfinite(corners).all()
        or np.any(corners < 0) or np.any(corners >= (columns, rows))
    ):
        raise ValueError("Mark four corners inside the original detector image")
    middle = corners.mean(axis=0)
    centred = corners - middle
    corners = corners[np.argsort(np.arctan2(centred[:, 1], centred[:, 0]))]
    edges = np.roll(corners, -1, axis=0) - corners
    turns = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
    if np.any(turns <= 0):
        raise ValueError("The four points must form a convex imprint")
    first, second = corners[2] - corners[0], corners[3] - corners[1]
    fraction, _ = np.linalg.solve(np.column_stack((first, -second)), corners[1] - corners[0])
    tip = corners[0] + fraction * first
    try:
        left, top, right, bottom = map(operator.index, flat_bounds)
    except (TypeError, ValueError) as exc:
        raise ValueError("Flat patch bounds must be four integers") from exc
    if not (0 <= left < right <= columns and 0 <= top < bottom <= rows):
        raise ValueError("Select a flat patch inside the original detector image")

    registration = _vickers_registration(images, corners, signal_floor)
    for index, (path, offset) in enumerate(zip(paths, registration)):
        image = images[index]
        image[image >= _detector_saturation(path)] = np.nan
        images[index] = _register_detector(image, offset, signal_floor)

    def patch_pixels(box: CropBounds) -> tuple[np.ndarray, np.ndarray]:
        x0, y0, x1, y1 = box
        yy, xx = np.mgrid[y0:y1, x0:x1]
        return images[:, y0:y1, x0:x1], np.column_stack((xx.ravel(), yy.ravel()))

    def sample(values: np.ndarray, name: str) -> np.ndarray:
        measured = (~_missing_signal(values, signal_floor)).all(axis=0)
        if measured.sum() < max(9, values.shape[1] / 2):
            raise ValueError(f"{name} has too few unclipped pixels measured in every detector")
        return np.median(values[:, measured], axis=1)

    low = np.floor(corners.min(axis=0)).astype(int)
    high = np.floor(corners.max(axis=0)).astype(int) + 1
    imprint, coords = patch_pixels((*low, *high))
    flat, flat_coords = patch_pixels((left, top, right, bottom))
    if Polygon(corners).contains_points(flat_coords, radius=1).any():
        raise ValueError("Select a flat patch outside the imprint")
    samples = [sample(flat.reshape(len(paths), -1), "The flat patch")]
    design = [[1., 0., 0.]]
    for i, edge in enumerate(edges):
        vertices = np.array([tip, corners[i], corners[(i + 1) % 4]])
        centroid = vertices.mean(axis=0)
        interior = centroid + .68 * (vertices - centroid)
        inside = Polygon(interior).contains_points(coords)
        samples.append(sample(imprint.reshape(len(paths), -1)[:, inside], f"Facet {i + 1}"))
        # Express the outward edge normal in row, column order.
        slope = facet_slope * np.array([-edge[0], edge[1]]) / np.linalg.norm(edge)
        design.append([1., *slope])

    design, samples = np.asarray(design), np.asarray(samples)
    response = np.linalg.lstsq(design, samples, rcond=None)[0].T
    if np.any(response[:, 0] <= 0) or np.linalg.matrix_rank(response) < 3:
        raise ValueError("The sampled faces do not provide independent detector responses")
    condition = float(np.linalg.cond(response / response[:, :1]))
    if condition > 100:
        raise ValueError("The detector responses are too similar to distinguish both slope directions")
    residual = np.sqrt(np.mean((design @ response.T - samples) ** 2, axis=0))
    flat_response = response[:, 0]
    relative_rms = np.linalg.norm(residual / flat_response) / np.linalg.norm(
        np.ptp(samples, axis=0) / flat_response
    )
    return {
        "description": "Detector response fitted from a Vickers imprint and a flat patch",
        "detectors": {
            path.name: {"response": row.tolist(), "shift_rc": offset.tolist()}
            for path, row, offset in zip(paths, response, registration)
        },
        "fit": {
            "corners_xy": corners.tolist(),
            "flat_bounds": [left, top, right, bottom],
            "face_angle_deg": float(face_angle_deg),
            "response_condition": condition,
            "rms_fraction_of_contrast": float(relative_rms),
            "intensity_rms": {path.name: float(error) for path, error in zip(paths, residual)},
        },
    }


def _directional_gap(
    height: np.ndarray, gap: np.ndarray, direction: np.ndarray, targets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compare harmonic continuation with a two-detector slope constraint."""
    pixels = np.flatnonzero(gap)
    width = gap.shape[1]
    neighbours = pixels[:, None] + np.array([-width, -1, 1, width])
    index = np.full(gap.size, -1, dtype=int)
    index[pixels] = np.arange(pixels.size)
    nearby = index[neighbours]
    internal = nearby >= 0
    rows, sides = np.nonzero(internal)
    boundary = np.where(internal, 0, height.ravel()[neighbours])
    size = (pixels.size, pixels.size)
    laplace = 4 * eye(pixels.size, format="csr") - csr_matrix(
        (np.ones(rows.size), (rows, nearby[rows, sides])), shape=size,
    )
    dy, dx = direction[gap].T
    weights = np.column_stack((-dy, -dx, dx, dy)) / 2
    derivative = csr_matrix((weights[rows, sides], (rows, nearby[rows, sides])), shape=size)
    boundary_sum = boundary.sum(axis=1)
    rhs = targets[gap] - np.sum(weights * boundary, axis=1)
    harmonic = spsolve(laplace, boundary_sum)
    assisted = spsolve(
        laplace.T @ laplace + derivative.T @ derivative,
        laplace.T @ boundary_sum + derivative.T @ rhs,
    )
    return harmonic, assisted


def _assist_detector_gaps(
    height: np.ndarray, signals: np.ndarray, measured: np.ndarray,
    response: np.ndarray, trend: np.ndarray, pixel_um: float, log_file: IO[str],
) -> np.ndarray:
    """Fill enclosed gaps only when comparable intact patches support the estimate."""
    assisted = np.zeros(height.shape, dtype=bool)
    base = height.copy()
    intact = measured.all(axis=0) & np.isfinite(base)
    counts = measured.sum(axis=0)
    gaps, _ = label(~np.isfinite(height))
    rows, columns = height.shape
    integral = np.pad(intact.cumsum(0, dtype=np.int64).cumsum(1), ((1, 0), (1, 0)))

    @lru_cache(maxsize=12)
    def intact_windows(h: int, w: int) -> tuple[np.ndarray, cKDTree]:
        y = np.arange(0, rows - h + 1, max(3, h // 3))
        x = np.arange(0, columns - w + 1, max(3, w // 3))
        box_sum = (
            integral[np.ix_(y+h, x+w)] - integral[np.ix_(y, x+w)]
            - integral[np.ix_(y+h, x)] + integral[np.ix_(y, x)]
        )
        yy, xx = np.where(box_sum == h * w)
        candidates = np.column_stack((y[yy], x[xx]))
        return candidates, cKDTree(candidates)

    pair_fields = {}
    checked = accepted = 0
    for number, (ys, xs) in enumerate(find_objects(gaps), start=1):
        if not (ys.start and xs.start and ys.stop < rows and xs.stop < columns):
            continue
        area = np.s_[ys.start-1:ys.stop+1, xs.start-1:xs.stop+1]
        gap = gaps[area] == number
        if gap.sum() < 2 or np.any(counts[area][gap] != 2):
            continue
        pair = tuple(np.flatnonzero(measured[(slice(None), *area)][:, gap].all(axis=1)))
        if len(pair) != 2 or not (np.isfinite(base[area]) | gap).all():
            continue
        if pair not in pair_fields:
            i, j = pair
            a, b = signals[i], signals[j]
            direction = b[..., None] * response[i, 1:] - a[..., None] * response[j, 1:]
            norm = np.linalg.norm(direction, axis=-1)
            unit = np.divide(
                direction, norm[..., None], out=np.zeros_like(direction), where=norm[..., None] > 0,
            )
            target = np.divide(
                a * response[j, 0] - b * response[i, 0], norm,
                out=np.zeros_like(norm), where=norm > 0,
            )
            pair_fields[pair] = unit, (target - np.sum(unit * trend, axis=-1)) * pixel_um
        unit, target = pair_fields[pair]
        if not np.isfinite(target[area][gap]).all() or not np.any(unit[area][gap], axis=-1).all():
            continue

        h, w = gap.shape
        origins, tree = intact_windows(h, w)
        if not origins.size:
            continue
        _, order = tree.query((ys.start, xs.start), k=min(64, len(origins)))
        candidates = []
        pair_indices = list(pair)
        target_median = np.median(signals[(slice(None), *area)][pair_indices][:, gap], axis=1)
        for k in np.atleast_1d(order):
            cy, cx = origins[k]
            if any(abs(cy-py) < h and abs(cx-px) < w for py, px in candidates):
                continue
            part = np.s_[cy:cy+h, cx:cx+w]
            surviving = signals[(slice(None), *part)][pair_indices][:, gap]
            if np.all((surviving.min(axis=1) <= target_median)
                      & (target_median <= surviving.max(axis=1))):
                candidates.append((cy, cx))
            if len(candidates) == 2:
                break
        if len(candidates) != 2:
            continue

        checked += 1
        for cy, cx in candidates:
            part = np.s_[cy:cy+h, cx:cx+w]
            expected = base[part][gap]
            baseline, prediction = _directional_gap(base[part], gap, unit[part], target[part])
            if np.linalg.norm(prediction - expected) >= np.linalg.norm(baseline - expected):
                break
        else:
            _, prediction = _directional_gap(base[area], gap, unit[area], target[area])
            if np.isfinite(prediction).all():
                height[area][gap] = prediction
                assisted[area] |= gap
                accepted += 1
    log(
        log_file, f"Calibrated gap checks: {accepted} of {checked} tested gaps passed. "
                  f"{np.count_nonzero(assisted)} model-assisted pixels.",
    )
    return assisted


def _connected_signal(
    usable: np.ndarray, reference_slice: tuple[slice, slice] | None,
    reference_valid: np.ndarray | None,
) -> np.ndarray:
    regions, count = label(usable)
    if not count:
        raise ValueError("No pixels have usable signal in all detectors inside the crop")
    sizes = np.bincount(regions.ravel())
    sizes[0] = 0
    if reference_slice is not None:
        references = np.unique(regions[reference_slice][reference_valid])
        references = references[references > 0]
        if not references.size:
            raise ValueError("The height reference needs usable signal in the reconstruction")
        selected = references[np.argmax(sizes[references])]
    else:
        selected = np.argmax(sizes)
    if sizes[selected] < 3:
        raise ValueError("The crop needs a connected region of at least three usable pixels")
    return regions == selected


def _interpolatable_pixels(missing: np.ndarray, max_gap_area: int) -> np.ndarray:
    """Find the detector samples that can be interpolated within this crop."""
    missing_in_all = np.all(missing, axis=0)
    filled = np.zeros_like(missing)
    for missing_detector, filled_detector in zip(missing, filled):
        if not missing_detector.any():
            continue
        labels, _ = label(missing_detector, structure=np.ones((3, 3), dtype=bool))
        eligible = np.bincount(labels.ravel()) <= max_gap_area
        eligible[0] = False
        eligible[labels[[0, -1], :]] = False
        eligible[labels[:, [0, -1]]] = False
        eligible[labels[missing_in_all]] = False
        filled_detector[:] = eligible[labels]
    return filled


def _interpolate_missing_signal(
    images: np.ndarray, signal_floor: float, max_gap_area: int
) -> tuple[np.ndarray, np.ndarray]:
    """Fill small interior components in-place and return filled and unfilled masks."""
    missing = _missing_signal(images, signal_floor)
    filled = _interpolatable_pixels(missing, max_gap_area)
    for image, filled_detector in zip(images, filled):
        _fill_harmonic(image, filled_detector)
    return filled, missing & ~filled


def _save_interpolation_mask(
    path: Path, filled: np.ndarray, unfilled: np.ndarray
) -> None:
    detectors, height, width = filled.shape
    panel_width = max(width, 82)
    palette = [238, 238, 238, 0, 115, 107, 192, 65, 24, 35, 35, 35, 255, 255, 255]
    image = Image.new("P", (max(285, detectors * (panel_width + 4) + 4), height + 42), 4)
    image.putpalette(palette)
    draw = ImageDraw.Draw(image)
    legend = ((4, "Valid signal", 0), (95, "Interpolated", 1), (185, "Left unfilled", 2))
    for x, name, colour in legend:
        draw.rectangle((x, 6, x + 9, 15), fill=colour, outline=3)
        draw.text((x + 14, 5), name, fill=3)
    for index, (was_filled, was_unfilled) in enumerate(zip(filled, unfilled), start=1):
        x = (index - 1) * (panel_width + 4) + 4
        draw.text((x, 23), f"Detector {index}", fill=3)
        mask = Image.fromarray(was_filled.astype(np.uint8) + 2 * was_unfilled.astype(np.uint8))
        mask.putpalette(palette)
        image.paste(mask, (x, 38))
    image.save(path)


def _plot_image_decomposition(
    imgs: np.ndarray,
    intensity: np.ndarray,
    gradient_1: np.ndarray,
    gradient_2: np.ndarray,
    filename: Path,
) -> None:
    columns = max(len(imgs), 3)
    fig, axes = plt.subplots(2, columns, figsize=(4 * columns, 8), squeeze=False)
    for axis in axes.flat:
        axis.set_axis_off()
    for index, image in enumerate(imgs):
        axes[0, index].imshow(image, cmap="gray")
        axes[0, index].set_title(f"Detector image {index + 1}")
    components = (
        (intensity, "Principal intensity image"),
        (gradient_1, "Normalized principal image 2"),
        (gradient_2, "Normalized principal image 3"),
    )
    for index, (image, title) in enumerate(components):
        axes[1, index].imshow(image)
        axes[1, index].set_title(title)
    fig.tight_layout()
    fig.savefig(filename, dpi=300)
    plt.close(fig)


def _plot_radon_rms(
    angles: np.ndarray,
    rms: np.ndarray,
    theta_1: float,
    theta_2: float,
    filename: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(6, 4))
    maximum = float(np.max(rms))
    normalized = rms / maximum if maximum > 0 else np.zeros_like(rms)
    axis.plot(angles, normalized, "k-", label="Radon RMS")
    axis.scatter(angles, normalized, c="green", marker="o", s=20, zorder=10)
    axis.set_ylim(None, 1.0)
    for angle, height, label in ((theta_1, 0.5, "1"), (theta_2, 0.1, "2")):
        axis.axvline(x=angle, color="k", linestyle="--")
        axis.text(angle + 2, height, f"theta_{label} = {angle:.2f} deg", color="k")
    axis.set_xlim(0, 180)
    axis.set_xlabel("Angle (degrees)")
    axis.set_ylabel("Normalized Radon RMS value")
    axis.set_title("Radon transform RMS vs angle")
    axis.grid(True, linestyle="--", alpha=0.7)
    axis.legend()
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)


def _find_principal_angle(
    gradient: np.ndarray, log_file: IO[str], valid: np.ndarray | None = None
) -> tuple[float, np.ndarray, np.ndarray]:
    dissection = 10
    angle_start = 0.0
    angle_end = 180.0
    all_angles: list[float] = []
    all_rms: list[float] = []
    circular_gradient = remove_outside_central_circle(gradient)
    if valid is not None:
        footprint = remove_outside_central_circle(np.ones(gradient.shape))
        observed = footprint * valid
        if not observed.any():
            raise ValueError("No usable detector signal in the centre of the crop")
        circular_gradient = observed * (gradient - np.mean(gradient[observed > 0]))

    for iteration in range(5):
        log(
            log_file,
            f"   / Radon search: iteration {iteration} "
            f"angle_start = {angle_start} angle_end = {angle_end}",
        )
        theta = np.linspace(angle_start, angle_end, dissection, endpoint=False)
        transformed = radon(circular_gradient, theta=theta, circle=True)
        if valid is None:
            rms = np.sum((transformed - np.mean(transformed, axis=0)) ** 2, axis=0)
        else:
            full = radon(footprint, theta=theta, circle=True)
            measured = radon(observed, theta=theta, circle=True)
            weight = np.divide(measured, full, out=np.zeros_like(full), where=full > 1e-8)
            profile = np.divide(
                transformed, weight, out=np.zeros_like(transformed), where=weight > 1e-8
            )
            # Squared coverage suppresses estimates from poorly observed rays.
            weight **= 2
            mean = np.average(profile, axis=0, weights=weight)
            rms = np.average((profile - mean) ** 2, axis=0, weights=weight)
        all_angles.extend(theta.tolist())
        all_rms.extend(rms.tolist())
        theta_1 = float(theta[np.argmin(rms)])
        # Preserve the v0.1 refinement trajectory: the published calibration
        # examples and their scaling factors were obtained with this narrowing
        # rule. Changing it would silently require recalibration.
        previous_end = angle_end
        angle_start = theta_1 - 2 * (previous_end - angle_start) / dissection
        angle_end = theta_1 + 2 * (previous_end - angle_start) / dissection

    theta_1 %= 180.0
    angles = np.mod(np.asarray(all_angles), 180.0)
    values = np.asarray(all_rms)
    order = np.argsort(angles)
    return theta_1, angles[order], values[order]


def _orient_by_slope_consistency(
    first: np.ndarray, second: np.ndarray, support: np.ndarray | None, log_file: IO[str],
) -> tuple[np.ndarray, np.ndarray, str]:
    """Choose the orthogonal mapping that minimizes slope curl on the image interior."""
    valid = np.ones(first.shape, dtype=bool) if support is None else support
    interior = binary_erosion(valid, iterations=2)
    if interior.sum() < 9:
        raise ValueError("Slope consistency needs a larger connected area with detector signal")

    weight = gaussian_filter(valid.astype(float), 1)
    gradients = []
    for component in (first, second):
        mean = np.mean(component[valid])
        blurred = gaussian_filter(np.where(valid, component - mean, 0), 1)
        smoothed = np.divide(blurred, weight, out=np.zeros_like(blurred), where=weight > 0)
        gradients.extend(part[interior] for part in np.gradient(smoothed))
    first_row, first_col, second_row, second_col = gradients
    energy = sum(np.dot(part, part) for part in gradients)
    if energy <= np.finfo(float).eps:
        raise ValueError("Detector contrast is too low to estimate slope directions")

    # For rows = c*first - d*s*second and columns = s*first + d*c*second,
    # curl is linear in (c, s). d tests the two possible handednesses.
    fits = []
    for handedness in (1, -1):
        terms = np.stack(
            (first_col - handedness * second_row, -first_row - handedness * second_col)
        )
        values, vectors = np.linalg.eigh(terms @ terms.T)
        fits.append((values, vectors[:, 0], handedness))
    fits.sort(key=lambda fit: fit[0][0])
    (values, direction, handedness), (other, _, _) = fits
    direction *= np.sign(direction[np.argmax(np.abs(direction))])
    cosine, sine = direction
    best_curl, alternate_curl = np.sqrt(np.maximum(0, [values[0], other[0]]) / energy)
    log(
        log_file, f"Slope consistency angle: {np.rad2deg(np.arctan2(sine, cosine)):.2f} degrees. "
                  f"Handedness: {handedness:+d}. Relative curl: {best_curl:.3f} "
                  f"(other handedness: {alternate_curl:.3f}).",
    )
    warning = ""
    if best_curl >= .9 * min(alternate_curl, np.sqrt(max(0, values[1]) / energy)):
        warning = (
            "The detector slopes do not clearly distinguish a single orientation. "
            "Try a crop with features sloping in both image directions."
        )
    return (
        cosine * first - handedness * sine * second,
        sine * first + handedness * cosine * second,
        warning,
    )


def _remove_curvature(
    z: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    mode: str,
    manual_rx: float | None,
    manual_ry: float | None,
    log_file: IO[str],
    valid: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    if mode == "manual":
        if manual_rx is None or manual_ry is None or manual_rx == 0 or manual_ry == 0:
            raise ValueError("Manual curvature correction requires nonzero Rx and Ry")
        rx_um = manual_rx * 1e6
        ry_um = manual_ry * 1e6
        base = parabolic_surface((rx_um, ry_um, 0.0), X, Y)
        residual = z - base
        shift = float(np.mean(residual if valid is None else residual[valid]))
        result = z - parabolic_surface((rx_um, ry_um, shift), X, Y)
        log(
            log_file,
            f"Curvature manually removed: Rx = {manual_rx:.2e} m, "
            f"Ry = {manual_ry:.2e} m, optimal dz = {shift:.2f} um",
        )
        return result, ""
    if mode != "automatic":
        raise ValueError("Curvature mode must be 'automatic' or 'manual'")

    try:
        center_x = 0.5 * (np.max(X) + np.min(X))
        center_y = 0.5 * (np.max(Y) + np.min(Y))
        scale_x = max(0.5 * (np.max(X) - np.min(X)), 1.0)
        scale_y = max(0.5 * (np.max(Y) - np.min(Y)), 1.0)
        x_squared = ((X - center_x) / scale_x) ** 2
        y_squared = ((Y - center_y) / scale_y) ** 2
        design = np.column_stack(
            (x_squared.ravel(), y_squared.ravel(), np.ones(z.size))
        )
        observed = z.ravel()
        if valid is not None:
            design = design[valid.ravel()]
            observed = observed[valid.ravel()]
        coefficients, _, rank, _ = np.linalg.lstsq(design, observed, rcond=None)
        if rank < 3 or not np.all(np.isfinite(coefficients)):
            raise RuntimeError("the paraboloid fit is rank-deficient")
        coefficient_x = coefficients[0] / scale_x**2
        coefficient_y = coefficients[1] / scale_y**2
        if coefficient_x == 0 or coefficient_y == 0:
            raise RuntimeError("the fitted curvature is zero")
        rx_fit = 1.0 / (2.0 * coefficient_x)
        ry_fit = 1.0 / (2.0 * coefficient_y)
        dz_fit = float(coefficients[2])
        fitted_surface = (
            coefficients[0] * x_squared
            + coefficients[1] * y_squared
            + coefficients[2]
        )
        result = z - fitted_surface
        if rx_fit * ry_fit < 0:
            message = (
                "The automatic curvature fit has opposite signs along X and Y. "
                "Compare the surface with curvature removal off."
            )
            log(log_file, f"WARNING: {message} Rx = {rx_fit:.2f} um, Ry = {ry_fit:.2f} um")
        else:
            message = ""
            log(
                log_file,
                f"Curvature removed: Rx = {rx_fit:.2f} um, Ry = {ry_fit:.2f} um, "
                f"dz = {dz_fit:.2f} um",
            )
            if rx_fit > 0 and ry_fit > 0:
                result *= -1
                log(log_file, "The reconstructed surface was flipped.")
        return result, message
    except (RuntimeError, ValueError, FloatingPointError) as exc:
        log(log_file, f"Curvature removal skipped because fitting failed: {exc}")
        return z, f"Warning: curvature removal failed: {exc}"


def construct_surface(
    img_names: Sequence[str | Path],
    *,
    plot_images_decomposition: bool = False,
    gaussian_filter_enabled: bool = False,
    sigma: float = 1.0,
    remove_curvature: bool = False,
    curvature_mode: str = "automatic",
    manual_rx: float | None = None,
    manual_ry: float | None = None,
    cutoff_frequency: float = 0.0,
    save_file_type: str = "",
    time_stamp: bool = False,
    pixelsize: float | None = None,
    z_scaling_factor_per_pixel: float = 1.0,
    output_dir: str | Path = ".",
    log_file: IO[str] | None = None,
    crop_bounds: CropBounds | None = None,
    interpolate_missing: bool = False,
    signal_floor: float = DEFAULT_SIGNAL_FLOOR,
    max_gap_area: int = DEFAULT_MAX_GAP_AREA,
    reference_bounds: CropBounds | None = None,
    mask_missing: bool = False,
    flat_reference_bounds: CropBounds | None = None,
    remove_average_slope: bool = True,
    detector_calibration: str | Path | None = None,
    orientation: str = "radon",
    flip_height: bool = False,
    sem_image_orientation: bool = False,
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, str]:
    """Reconstruct a surface from three or more detector images.

    Pixel size and curvature radii are expressed in metres. Returned X, Y and Z
    arrays are expressed in micrometres. Optional crop bounds are zero-based
    (left, top, right, bottom) pixel coordinates in the common detector data
    above the footer. The right and bottom bounds are exclusive.
    Interpolation is opt-in. Non-finite samples and intensities at or below
    `signal_floor` are eligible in interior gaps of at most `max_gap_area` pixels.
    Optional `reference_bounds` use the same coordinates as the crop. The
    median height of fully measured pixels in that patch is set to zero.
    With `mask_missing`, unresolved pixels are excluded from reconstruction
    and exported with NaN heights.
    `flat_reference_bounds` defines a flat region for correcting spatial slope
    drift. By default, `remove_average_slope` also levels the final surface
    against the measured heights in that region.
    A `detector_calibration` JSON file enables calibrated slope constraints
    and checks model-assisted gap estimates against intact patches.
    Without a profile, `orientation="consistent"` minimizes slope curl and
    uses free edges. `flip_height` resolves its global sign ambiguity.
    `sem_image_orientation` draws the PNG previews with detector columns
    increasing rightward and rows increasing downward.
    """
    paths = [Path(name).expanduser() for name in img_names]
    if len(paths) < 3:
        raise ValueError("At least three detector images are required")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Input image(s) not found: " + ", ".join(missing))
    if sigma < 0:
        raise ValueError("Gaussian sigma cannot be negative")
    if not 0 <= cutoff_frequency <= 1:
        raise ValueError("FFT cutoff must be between 0 and 1")
    if pixelsize is None:
        pixelsize = get_pixel_width(paths[0])
    if not np.isfinite(pixelsize) or pixelsize <= 0:
        raise ValueError("Pixel size must be a positive number in metres")
    if not np.isfinite(z_scaling_factor_per_pixel):
        raise ValueError("Z scaling factor must be finite")
    if orientation not in ("radon", "consistent"):
        raise ValueError("Orientation must be 'radon' or 'consistent'")
    if detector_calibration is not None and orientation == "consistent":
        raise ValueError("Choose slope consistency or a detector calibration")
    if flip_height and orientation != "consistent":
        raise ValueError("Height sign can be reversed with slope consistency")
    free_edges = (
        flat_reference_bounds is not None or detector_calibration is not None or orientation == "consistent"
    )
    mask_missing = mask_missing or free_edges
    if (interpolate_missing or mask_missing or reference_bounds is not None) and not np.isfinite(signal_floor):
        raise ValueError("Signal floor must be finite")
    if cutoff_frequency and free_edges:
        raise ValueError("Set FFT cutoff to 0% for flat reference, detector calibration or slope consistency")
    if interpolate_missing:
        try:
            max_gap_area = operator.index(max_gap_area)
        except TypeError as exc:
            raise ValueError("Maximum gap area must be a positive integer") from exc
        if max_gap_area < 1:
            raise ValueError("Maximum gap area must be a positive integer")

    output_directory = Path(output_dir).expanduser()
    output_directory.mkdir(parents=True, exist_ok=True)
    timestamp = (
        "_" + _datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        if time_stamp
        else ""
    )
    owns_log = log_file is None
    if log_file is None:
        log_file = (output_directory / f"log{timestamp}.log").open("a", encoding="utf-8")
    try:
        return _construct_surface(
            paths,
            plot_images_decomposition=plot_images_decomposition,
            gaussian_filter_enabled=gaussian_filter_enabled,
            sigma=sigma,
            remove_curvature=remove_curvature,
            curvature_mode=curvature_mode,
            manual_rx=manual_rx,
            manual_ry=manual_ry,
            cutoff_frequency=cutoff_frequency,
            save_file_type=save_file_type,
            time_stamp=timestamp,
            pixelsize=float(pixelsize),
            z_scaling_factor_per_pixel=float(z_scaling_factor_per_pixel),
            output_directory=output_directory,
            log_file=log_file,
            crop_bounds=crop_bounds,
            interpolate_missing=interpolate_missing,
            signal_floor=signal_floor,
            max_gap_area=max_gap_area,
            reference_bounds=reference_bounds,
            mask_missing=mask_missing,
            flat_reference_bounds=flat_reference_bounds,
            remove_average_slope=remove_average_slope,
            detector_calibration=(
                Path(detector_calibration).expanduser() if detector_calibration is not None else None
            ),
            orientation=orientation,
            flip_height=flip_height,
            sem_image_orientation=sem_image_orientation,
        )
    finally:
        if owns_log:
            log_file.close()


def _construct_surface(
    paths: Sequence[Path],
    *,
    plot_images_decomposition: bool,
    gaussian_filter_enabled: bool,
    sigma: float,
    remove_curvature: bool,
    curvature_mode: str,
    manual_rx: float | None,
    manual_ry: float | None,
    cutoff_frequency: float,
    save_file_type: str,
    time_stamp: str,
    pixelsize: float,
    z_scaling_factor_per_pixel: float,
    output_directory: Path,
    log_file: IO[str],
    crop_bounds: CropBounds | None,
    interpolate_missing: bool,
    signal_floor: float,
    max_gap_area: int,
    reference_bounds: CropBounds | None,
    mask_missing: bool,
    flat_reference_bounds: CropBounds | None,
    remove_average_slope: bool,
    detector_calibration: Path | None,
    orientation: str,
    flip_height: bool,
    sem_image_orientation: bool,
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, str]:
    log(log_file, f"All output is saved in {output_directory.resolve()}")
    log(log_file, "Parameters:")
    log(log_file, f"   / Detector images = {len(paths)}")
    log(log_file, f"   / Plot intermediate images = {plot_images_decomposition}")
    log(log_file, f"   / Gaussian filter = {gaussian_filter_enabled}")
    log(log_file, f"   / Gaussian sigma = {sigma}")
    log(log_file, f"   / Remove curvature = {remove_curvature}")
    log(log_file, f"   / FFT cutoff frequency = {cutoff_frequency}")
    log(log_file, f"   / Output file type = {save_file_type or 'do not save'}")
    log(log_file, f"   / Pixel size = {pixelsize} m")
    log(log_file, f"   / Z scaling factor per pixel = {z_scaling_factor_per_pixel} 1/m")
    log(log_file, f"Images folder: {paths[0].resolve().parent}")
    log(log_file, "Image names:")
    for path in paths:
        log(log_file, f"    / {path.name}")

    images = _load_detector_data(paths, log_file)
    if detector_calibration is not None:
        response, offsets, registration = _read_detector_calibration(detector_calibration, paths)
        images = [
            _register_detector(image, shift_rc, signal_floor)
            for image, shift_rc in zip(images, registration)
        ]
        log(log_file, f"Calibrated detector response: {detector_calibration}")
    rows, columns = images[0].shape
    left, top, right, bottom = 0, 0, columns, rows
    if crop_bounds is not None:
        try:
            left, top, right, bottom = map(operator.index, crop_bounds)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Crop bounds must be four integers (left, top, right, bottom)"
            ) from exc
        if not (
            0 <= left <= right - 2 and right <= columns
            and 0 <= top <= bottom - 2 and bottom <= rows
        ):
            raise ValueError(
                f"Crop must retain at least 2 × 2 pixels within the common "
                f"{columns} × {rows} detector data after footer removal"
            )
        images = [image[top:bottom, left:right] for image in images]
        log(
            log_file,
            f"Shared crop (left, top, right, bottom): {left}, {top}, {right}, {bottom} "
            f"(right and bottom exclusive; {right - left} × {bottom - top} pixels)",
        )
    image_stack = np.stack(images)

    def reference_area(bounds: CropBounds | None, name: str) -> tuple[slice, slice] | None:
        if bounds is None:
            return None
        try:
            ref_left, ref_top, ref_right, ref_bottom = map(operator.index, bounds)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} bounds must be four integers") from exc
        if not (left <= ref_left < ref_right <= right and top <= ref_top < ref_bottom <= bottom):
            raise ValueError(f"{name} must be inside the reconstruction crop")
        return np.s_[ref_top - top:ref_bottom - top, ref_left - left:ref_right - left]

    reference_slice = reference_area(reference_bounds, "Height reference")
    flat_slice = reference_area(flat_reference_bounds, "Flat reference")
    reference_valid = None
    if flat_slice is not None or detector_calibration is not None or reference_slice is not None:
        raw_measured = ~_missing_signal(image_stack, signal_floor)
    if detector_calibration is not None:
        input_signals = image_stack - offsets[:, None, None]
        raw_measured &= input_signals > 0
        image_stack[~raw_measured] = np.nan
    if reference_slice is not None:
        reference_valid = raw_measured[(slice(None), *reference_slice)].all(axis=0)
        if not reference_valid.any():
            raise ValueError("The height reference needs pixels measured by every detector")
    messages = []
    unfilled = None
    if interpolate_missing:
        log(log_file, f"Signal floor: {signal_floor:g}. Maximum gap area: {max_gap_area} pixels")
        filled, unfilled = _interpolate_missing_signal(image_stack, signal_floor, max_gap_area)
        for path, filled_detector, unfilled_detector in zip(paths, filled, unfilled):
            log(
                log_file,
                f"Interpolation in {path.name}: {np.count_nonzero(filled_detector)} pixels filled, "
                f"{np.count_nonzero(unfilled_detector)} left unfilled",
            )
        mask_path = output_directory / f"Interpolation_mask{time_stamp}.png"
        _save_interpolation_mask(mask_path, filled, unfilled)
        log(log_file, f"Interpolation mask saved to {mask_path}")
        remaining = np.count_nonzero(unfilled)
        if remaining and not mask_missing:
            messages.append(
                f"Unfilled detector samples may affect the reconstruction "
                f"({remaining} samples). See {mask_path.name}."
            )
    support = None
    if mask_missing:
        if unfilled is None:
            unfilled = _missing_signal(image_stack, signal_floor)
        usable = ~unfilled.any(axis=0)
        if detector_calibration is not None:
            inverse_response = np.linalg.pinv(response)
            brightness = np.einsum(
                "d,drc->rc", inverse_response[0], image_stack - offsets[:, None, None]
            )
            usable &= np.isfinite(brightness) & (brightness > 0)
        if not usable.all():
            if cutoff_frequency:
                raise ValueError("Set FFT cutoff to 0% for reconstruction with masked gaps")
            support = _connected_signal(usable, reference_slice, reference_valid)
            log(
                log_file,
                f"Masked reconstruction retains {np.count_nonzero(support)} of {support.size} "
                f"pixels in one connected region ({support.mean():.1%}).",
            )
            if reference_slice is not None:
                reference_valid &= support[reference_slice]
            image_stack[:, ~support] = 0
    if interpolate_missing or mask_missing:
        np.nan_to_num(image_stack, copy=False, posinf=0.0, neginf=0.0)
    else:
        np.nan_to_num(image_stack, copy=False)

    if gaussian_filter_enabled and sigma > 0:
        image_stack = gaussian_filter(image_stack, sigma=(0, sigma, sigma))
        if support is not None:
            weight = gaussian_filter(support.astype(float), sigma=sigma)
            image_stack[:, support] /= weight[support]
        log(log_file, f"Gaussian filter with sigma = {sigma} applied to all images.")

    pixel_um = pixelsize * 1e6
    scale_um = 1e6 * z_scaling_factor_per_pixel * pixelsize
    if detector_calibration is None:
        intensity, gradient_1, gradient_2 = compute_image_gradients(image_stack, valid=support)
        if plot_images_decomposition:
            filename = output_directory / f"Images_decomposition{time_stamp}.png"
            _plot_image_decomposition(image_stack, intensity, gradient_1, gradient_2, filename)
            log(log_file, f"Images decomposition saved to {filename}")

        if orientation == "consistent":
            gradient_rows, gradient_columns, warning = _orient_by_slope_consistency(
                gradient_1, gradient_2, support, log_file
            )
            if warning:
                messages.append(warning)
            # Preserve the historical scale on square images. Convert to
            # per-axis FFT units on rectangles after fitting in pixel units.
            rows, columns = gradient_rows.shape
            scale = (-1 if flip_height else 1) / np.sqrt(rows * columns)
            gradient_rows *= rows * scale
            gradient_columns *= columns * scale
            if flip_height:
                log(log_file, "Height sign reversed.")
        else:
            theta_1, angles, rms = _find_principal_angle(gradient_1, log_file, valid=support)
            theta_2 = (theta_1 + 90.0) % 180.0
            log(log_file, f"theta1 = {theta_1}")
            log(log_file, f"theta2 = {theta_2}")
            if plot_images_decomposition:
                filename = output_directory / f"RadonTransformRMS{time_stamp}.pdf"
                _plot_radon_rms(angles, rms, theta_1, theta_2, filename)
                log(log_file, f"Radon transform RMS saved to {filename}")
            radians_1, radians_2 = np.deg2rad((theta_1, theta_2))
            gradient_rows = np.cos(radians_1) * gradient_1 + np.cos(radians_2) * gradient_2
            gradient_columns = np.sin(radians_1) * gradient_1 + np.sin(radians_2) * gradient_2
        for gradient in (gradient_rows, gradient_columns):
            gradient -= np.mean(gradient if support is None else gradient[support])
    else:
        components = np.einsum(
            "ad,drc->arc", inverse_response, image_stack - offsets[:, None, None]
        )
        brightness, row_response, col_response = components
        usable_brightness = brightness > 0
        fft_units = np.asarray(image_stack.shape[1:]) / (2 * np.pi)
        gradient_rows = np.divide(
            row_response, brightness, out=np.zeros_like(brightness), where=usable_brightness
        ) * fft_units[0]
        gradient_columns = np.divide(
            col_response, brightness, out=np.zeros_like(brightness), where=usable_brightness
        ) * fft_units[1]
        scale_um = pixel_um
        log(log_file, "Detector calibration supplies the slope directions and physical Z scale.")

    flat_trend = None
    if flat_slice is not None:
        observed = raw_measured.all(axis=0)
        if support is not None:
            observed &= support
        else:
            support = np.ones(gradient_rows.shape, dtype=bool)
        gradients = np.stack((gradient_rows, gradient_columns), axis=-1)
        flat_trend, quadratic = _fit_flat_reference(gradients, observed, flat_slice, log_file)
        flat_measured = observed[flat_slice]
        # Correct the spatial variation independently of the constant tilt.
        flat_trend -= flat_trend[flat_slice][flat_measured].mean(axis=0)
        log(log_file, f"Flat reference bounds: {flat_reference_bounds}")
        if reference_slice is None:
            reference_slice = flat_slice
            reference_valid = flat_measured

        def compared(field: np.ndarray, *, free_edges: bool = False) -> np.ndarray:
            result = _reconstruct_masked_fft(
                field[..., 0], field[..., 1], support, free_edges=free_edges
            ) * scale_um
            return result - np.median(result[reference_slice][reference_valid])

        drift_comparison = [
            ("Raw slopes, periodic edges", compared(gradients)),
            ("Affine correction, periodic edges", compared(gradients - flat_trend)),
            ("Affine correction, free edges", compared(gradients - flat_trend, free_edges=True)),
        ]
        if quadratic is not None:
            quadratic -= quadratic[flat_slice][flat_measured].mean(axis=0)
            alternative = compared(gradients - quadratic, free_edges=True)
            title = "Quadratic correction, free edges"
            if remove_average_slope:
                alternative, _ = _level_flat_reference(alternative, flat_slice, flat_measured)
                alternative -= np.median(alternative[reference_slice][reference_valid])
                title = "Quadratic correction, leveled"
            drift_comparison.append(
                (title, alternative)
            )
        gradient_rows = gradient_rows - flat_trend[..., 0]
        gradient_columns = gradient_columns - flat_trend[..., 1]

    if plot_images_decomposition:
        figure = plt.figure(figsize=(15, 8))
        grid = gridspec.GridSpec(2, 2, height_ratios=[1, 0.05])
        for index, (gradient, title) in enumerate(
            ((gradient_rows, "Gradient along rows"), (gradient_columns, "Gradient along columns"))
        ):
            axis = figure.add_subplot(grid[0, index])
            color_axis = figure.add_subplot(grid[1, index])
            shown = axis.imshow(gradient)
            figure.colorbar(shown, cax=color_axis, orientation="horizontal")
            axis.set_title(title)
        figure.tight_layout()
        filename = output_directory / f"Gradients{time_stamp}.png"
        figure.savefig(filename, dpi=300)
        plt.close(figure)
        log(log_file, f"Gradient images saved to {filename}")

    if flat_slice is not None:
        z = drift_comparison[2][1].copy()
    elif detector_calibration is not None or orientation == "consistent":
        domain = support if support is not None else np.ones(gradient_rows.shape, dtype=bool)
        z = _reconstruct_masked_fft(gradient_rows, gradient_columns, domain, free_edges=True) * scale_um
    elif support is None:
        z = reconstruct_surface_fft(gradient_rows, gradient_columns, cutoff_frequency) * scale_um
    else:
        z = _reconstruct_masked_fft(gradient_rows, gradient_columns, support) * scale_um

    assisted = None
    if detector_calibration is not None:
        trend = flat_trend / fft_units if flat_trend is not None else np.zeros((*z.shape, 2))
        assisted = _assist_detector_gaps(
            z, input_signals, raw_measured, response, trend, pixel_um, log_file
        )

    rows, columns = z.shape
    pre_x, pre_y = np.meshgrid(
        np.arange(columns) * pixelsize * 1e6,
        np.arange(rows) * pixelsize * 1e6,
    )
    if remove_curvature and curvature_mode == "automatic" and (
        flat_slice is not None or detector_calibration is not None or orientation == "consistent"
    ):
        log(log_file, "Automatic curvature removal skipped for this reconstruction mode.")
    elif remove_curvature:
        z, curvature_warning = _remove_curvature(
            z, pre_x, pre_y, curvature_mode, manual_rx, manual_ry, log_file, valid=support
        )
        if curvature_warning:
            messages.append(curvature_warning)

    if flat_slice is not None and remove_average_slope:
        z, (row_slope, column_slope) = _level_flat_reference(z, flat_slice, flat_measured)
        log(
            log_file, f"Removed average slope from flat reference. "
                      f"Row: {row_slope:.6g}, column: {column_slope:.6g} µm/pixel.",
        )

    if reference_slice is not None:
        reference_height = float(np.median(z[reference_slice][reference_valid]))
        z -= reference_height
        log(
            log_file,
            f"Zero-height reference {reference_bounds or flat_reference_bounds}. "
            f"Subtracted {reference_height:.6g} µm "
            f"using {np.count_nonzero(reference_valid)} measured pixels.",
        )

    if flat_slice is not None:
        caption = "Final surface, leveled" if remove_average_slope else "Final surface, free edges"
        drift_comparison[2] = (caption, z)
        filename = output_directory / f"Surface_Drift_comparison{time_stamp}.png"
        _save_drift_comparison(filename, drift_comparison, flat_slice)
        log(log_file, f"Flat reference comparison saved to {filename}")

    sem_view = z
    sem_assisted = assisted
    z = np.rot90(z)
    if assisted is not None:
        assisted = np.rot90(assisted)
    partial = not np.isfinite(z).all()
    x = np.arange(z.shape[1]) * pixelsize * 1e6
    y = np.arange(z.shape[0]) * pixelsize * 1e6
    X, Y = np.meshgrid(x, y)

    figure, axis = plt.subplots(figsize=(8, 10))
    if sem_image_orientation:
        view, view_assisted = sem_view, sem_assisted
        extent = (0, (columns - 1) * pixel_um, (rows - 1) * pixel_um, 0)
        axis.set_xlabel("x (micrometres)")
        axis.set_ylabel("y (micrometres)")
    else:
        view, view_assisted = z, assisted
        extent = (x[-1], 0, 0, y[-1])
        axis.set_xlabel("y (micrometres)")
        axis.set_ylabel("x (micrometres)")
    shown = axis.imshow(
        view, extent=extent, origin="upper", interpolation="none",
        cmap=plt.get_cmap().with_extremes(bad="#dcdcdc") if partial else None,
    )
    title = "Partial reconstruction (grey = no estimate)" if partial else "Reconstructed surface"
    if view_assisted is not None and view_assisted.any():
        axis.imshow(
            np.ma.masked_where(~view_assisted, view_assisted.astype(float)), extent=extent, origin="upper",
            cmap=ListedColormap(["#f08829"]), alpha=0.55, interpolation="none",
        )
        title += "\nOrange = model-assisted"
    axis.set_title(title)
    divider = make_axes_locatable(axis)
    color_axis = divider.append_axes("top", size="5%", pad=0.5)
    colorbar = figure.colorbar(shown, cax=color_axis, orientation="horizontal")
    colorbar.set_label("z (micrometres)")
    color_axis.xaxis.set_ticks_position("top")
    color_axis.xaxis.set_label_position("top")
    figure.tight_layout()
    surface_image = output_directory / f"Surface_FFT{time_stamp}.png"
    figure.savefig(surface_image, dpi=300, bbox_inches="tight")
    plt.close(figure)
    log(log_file, f"FFT-reconstructed surface saved to {surface_image}")

    figure, axis = plt.subplots(figsize=(8, 8 * view.shape[0] / view.shape[1]))
    axis.imshow(view, origin="upper", cmap=plt.get_cmap("gray").with_extremes(bad="#dcdcdc"))
    axis.set_axis_off()
    axis.set_aspect("auto")
    figure.subplots_adjust(left=0, right=1, top=1, bottom=0)
    grayscale_image = output_directory / f"Surface_BW_FFT{time_stamp}.png"
    figure.savefig(grayscale_image, dpi=300)
    plt.close(figure)

    output_type = save_file_type.strip().upper()
    if output_type == "CSV":
        filename = output_directory / f"Surface{time_stamp}.csv"
        with filename.open("w", encoding="utf-8", newline="") as stream:
            model_column = ",model_assisted" if assisted is not None else ""
            stream.write(f"# x (um), y (um), z (um){model_column}\n")
            for row in range(z.shape[0]):
                for column in range(z.shape[1]):
                    model_flag = f",{int(assisted[row, column])}" if assisted is not None else ""
                    stream.write(
                        f"{X[row, column]:.6f},{Y[row, column]:.6f},"
                        f"{z[row, column]:.6f}{model_flag}\n"
                    )
        log(log_file, f"Surface saved to {filename}")
    elif output_type == "NPZ":
        filename = output_directory / f"Surface{time_stamp}.npz"
        masks = {"valid": np.isfinite(z)} if partial or assisted is not None else {}
        if assisted is not None:
            masks["model_assisted"] = assisted
        np.savez(filename, X=X, Y=Y, Z=z, **masks)
        log(log_file, f"Surface saved to {filename}")
    elif output_type == "VTK":
        filename = output_directory / f"Surface{time_stamp}.vts"
        write_vtk(filename, X, Y, z, model_assisted=assisted)
        log(log_file, f"Surface saved to {filename}")
    elif output_type not in ("", "DO NOT SAVE", "NONE"):
        raise ValueError("Output type must be CSV, NPZ, VTK, or empty")
    else:
        log(log_file, "Surface data were not saved")

    log(log_file, f"RMS of the surface = {np.nanstd(z) if partial else np.std(z)}")
    log(
        log_file,
        "Successfully finished at " + _datetime.datetime.now().isoformat(timespec="seconds"),
    )
    return str(surface_image), X, Y, z, "\n".join(messages)


def constructSurface(
    imgNames: Sequence[str | Path],
    Plot_images_decomposition: bool = False,
    GaussFilter: bool = False,
    sigma: float = 1.0,
    ReconstructionMode: str = "FFT",
    RemoveCurvature: bool = False,
    curvature_mode: str = "automatic",
    manual_rx: float | None = None,
    manual_ry: float | None = None,
    cutoff_frequency: float = 0.0,
    save_file_type: str = "",
    time_stamp: bool = False,
    pixelsize: float | None = None,
    ZscalingFactorPerPixel: float = 1.0,
    Z_ref: float | None = None,
    Z_current: float | None = None,
    logFile: IO[str] | None = None,
    output_dir: str | Path = ".",
):
    """Compatibility wrapper for the v0.1 camelCase API."""
    if ReconstructionMode != "FFT":
        raise ValueError("Direct integration was removed; only FFT reconstruction is supported")
    if Z_ref is not None or Z_current is not None:
        warnings.warn(
            "Z_ref and Z_current are deprecated and ignored; use the calibrated scaling factor only",
            DeprecationWarning,
            stacklevel=2,
        )
    return construct_surface(
        imgNames,
        plot_images_decomposition=Plot_images_decomposition,
        gaussian_filter_enabled=GaussFilter,
        sigma=sigma,
        remove_curvature=RemoveCurvature,
        curvature_mode=curvature_mode,
        manual_rx=manual_rx,
        manual_ry=manual_ry,
        cutoff_frequency=cutoff_frequency,
        save_file_type=save_file_type,
        time_stamp=time_stamp,
        pixelsize=pixelsize,
        z_scaling_factor_per_pixel=ZscalingFactorPerPixel,
        output_dir=output_dir,
        log_file=logFile,
    )
