# sem2surface ![sem2surface logo](https://raw.githubusercontent.com/vyastreb/sem2surface/master/src/logo.png)

[![PyPI version](https://img.shields.io/pypi/v/sem2surface.svg)](https://pypi.org/project/sem2surface/)
[![License: BSD 3-Clause](https://img.shields.io/pypi/l/sem2surface.svg)](https://github.com/vyastreb/sem2surface/blob/master/LICENSE)

`sem2surface` reconstructs a three-dimensional surface from three to five
SEM/BSE detector images using FFT-based slope integration. It can estimate
slope directions from principal images using Radon orientation or slope
consistency, or recover slopes directly from a calibrated detector response.

<!-- PyPI cannot resolve repository-relative images. Keep this absolute URL. -->
![3D surface reconstruction from multi-detector SEM images](https://raw.githubusercontent.com/vyastreb/sem2surface/master/img/explication.jpg)

Qualitative reconstructions can use an arbitrary vertical scale. Quantitative
heights require a Z scaling factor appropriate to the reconstruction or a
detector-response calibration from matching acquisition settings. The desktop
application can fit that response from a Vickers imprint and a nearby flat patch.

## Installation

Python 3.10 or newer is required. Install `sem2surface` from PyPI with:

```bash
pip install sem2surface
```

To upgrade an existing installation, run `python -m pip install --upgrade sem2surface`.

If several Python installations are present, use the interpreter explicitly:

```bash
python3 -m pip install sem2surface  # Linux or macOS
```

### Windows

Install Python 3.10 or newer from
[python.org](https://www.python.org/downloads/windows/). Keep the standard
`pip`, Tcl/Tk, and Python Launcher components enabled. Then open PowerShell or
Command Prompt and run:

```powershell
py -m pip install sem2surface
sem2surface-gui
```

If Windows cannot find the installed launcher, start the GUI through Python:

```powershell
py -m sem2surface_gui
```

On Linux, Tkinter may be packaged separately. For example, Ubuntu and Debian
users can install `python3-tk` with their system package manager.

A virtual environment is optional. It is useful when the system Python is
externally managed, installation permissions are restricted, or other packages
have conflicting dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install sem2surface
```

VTK export is optional because VTK is a large dependency:

```bash
python -m pip install "sem2surface[vtk]"
# From this source checkout instead: python -m pip install ".[vtk]"
```

The application does not require ImageMagick or a LaTeX installation. Tkinter is
included with the standard Python installers on Windows and macOS.

## Desktop application

After installation, launch the graphical interface from a terminal:

```bash
sem2surface-gui
```

Select three to five detector images, confirm the pixel size and scaling factor,
choose an output directory, and start the reconstruction. TIFF, PNG, JPEG, and
BMP images are supported. The work runs in the background so the window remains
responsive. The Reconstruction tab displays the height map in the same
orientation as the SEM images.

Use **Crop…** to trim the left, right, top, and bottom edges with the
`x+`, `x−`, `y+`, and `y−` sliders. **Next detector** shows the same crop
on each image. **Apply** uses the crop for reconstruction, **Reset** restores
the full area in the editor, and **Cancel** discards your edits. The three
detector previews and **Signal coverage** enlarge the active crop.

**Signal interpolation** fills small interior gaps before reconstruction.
Enable **Fill small interior gaps** and set the signal floor in the original
image units and the maximum gap area in pixels. The defaults are 0 and 64.
The same settings apply to all detectors. Each gap is filled from nearby
measured values in its own detector image. Gaps that touch the crop boundary,
exceed the area limit, or include pixels missing in every detector are skipped.
When interpolation is enabled, `Interpolation_mask.png` marks the filled and
skipped pixels by detector.

Enable **Leave unresolved gaps blank** for a partial reconstruction. Only
pixels with usable readings from every detector enter the fit and the masked
FFT integration. The result uses one connected region. Grey areas in the
preview have no height estimate. CSV and NPZ export these heights as NaN,
and VTK blanks them.

Open **Signal coverage** to check the current crop before running. Switch
detectors with the dropdown and use **Overlay all detectors** to see where
any detector is missing signal. The summary shows the fraction measured by
every detector and, when interpolation is on, the expected fraction after
filling.

Drag over a known flat, unworn region to mark the **Flat reference strip**.
Its measured slopes determine a spatial drift correction applied
before integration. **Remove average slope** is on by default and levels
the final height map by subtracting a plane fitted to the measured heights
in the strip. Clear the checkbox to keep the residual inclination while
correcting spatial drift. The reconstruction uses free edges, keeps
unresolved gaps blank, and sets the height origin from the flat strip.
Automatic curvature removal is skipped in this mode.

**Load calibration…**, below the Z scale field, uses the calibrated detector
response for slope orientation and height scaling. The active mode is shown
above the button.

With no profile loaded, choose **Slope consistency** to orient the two
principal slope images by minimizing their curl. This tests both
handednesses and uses the orientation that best fits the gradients of a
single surface. Use **Reverse height sign** if a known depression appears
raised. The method uses your Z scale, free edges, and blank unresolved
gaps. Absolute height still depends on the Z scale, which may need to be
checked for the selected orientation and crop. A **Flat reference strip**
can correct broad slope drift on the unworn surface.

**Fit Vickers…** opens the first detector image. Drag to zoom, click the
four outer corners of the imprint, and draw a patch on nearby flat material.
The standard 136° angle between opposite faces is selected by default.
Enable **Custom angle** to enter a different included angle in degrees.
The fit aligns the raw detector images, samples the flat patch and interiors
of the Vickers facets, and saves and activates a detector response JSON.
The imprint may lie outside the reconstruction crop. Use original detector
images with signal on all four faces to fit a profile.

Calibration also enables an experimental option for enclosed gaps with two
surviving detectors. It compares a directional
slope estimate with harmonic interpolation on two non-overlapping intact
patches of the same shape. Both tests must improve for the gap to be
estimated. These estimates are orange in the surface preview and flagged in
NPZ, CSV and VTK exports. Other gaps stay blank. The check compares with
the all-detector reconstruction on the intact patches, so it measures
consistency within the dataset.

## Command line

Installation also provides a `sem2surface` executable:

```bash
sem2surface detector_A.tif detector_B.tif detector_C.tif \
  --z-scale 217.27243 \
  --save npz \
  --output-dir results
```

Pixel size is read from the first TIFF by default. For images without compatible
SEM metadata, provide it in micrometres:

```bash
sem2surface detector_A.png detector_B.png detector_C.png \
  --pixel-size-um 0.325521 \
  --curvature none
```

Use `--crop LEFT TOP RIGHT BOTTOM` to apply the same crop to every detector.
Coordinates are zero-based pixels after SEM footer removal, with the right and
bottom edges excluded. The Python API accepts the same coordinates as
`crop_bounds=(left, top, right, bottom)`.

Use `--interpolate-missing` to enable signal interpolation. Override the defaults
with `--signal-floor` and `--max-gap-area`. The corresponding Python options
are `interpolate_missing=True`, `signal_floor`, and `max_gap_area`.
The Python API also accepts `reference_bounds` in the same pixel coordinates
as `crop_bounds`.
Use `--mask-missing` on the CLI or `mask_missing=True` in Python to enable
the partial reconstruction.
Use `--flat-reference LEFT TOP RIGHT BOTTOM` or `flat_reference_bounds` to
fit slope drift and level the result. Use `--keep-average-slope` or
`remove_average_slope=False` to skip leveling. Use `--detector-calibration FILE.json` or
`detector_calibration=Path("FILE.json")` for calibrated slope constraints.
Use `--orientation consistent` (`orientation="consistent"`) for slope
consistency without a profile, with optional `--flip-height`
(`flip_height=True`). These options use zero FFT cutoff.

### Detector calibration format

The JSON keys under `detectors` must match the input filenames. Each entry
contains `response` with three coefficients in the order flat response,
response to row slope, and response to column slope. Use the original TIFF
intensity units and slopes in height per unit lateral distance. Positive row
and column directions are down and right in the original detector image.
Optional `offset` is the electronic offset in intensity units, and
`shift_rc` is the alignment shift in row and column pixels. The model
assumes a common local brightness multiplier after subtracting the offsets.
Use a calibration from the same acquisition settings. The calibrated
responses set the physical Z scale for these runs.
The Python API also provides
`fit_vickers_calibration(images, corners_xy, flat_bounds)`, which returns
the profile as a dictionary. Use zero-based column and row coordinates in
the first detector image. Pass `face_angle_deg` to specify a custom angle
between opposite faces.

This example shows the file structure with illustrative coefficients.

```json
{
  "detectors": {
    "detector_A.tif": {"response": [21000, 0, 7000]},
    "detector_B.tif": {"response": [15000, 6000, 0], "offset": 250},
    "detector_C.tif": {"response": [19000, -5000, 0], "shift_rc": [-0.5, 0]}
  }
}
```

Run `sem2surface --help` for the complete list of options. VTK output requires
the optional `vtk` installation described above.

## Python API

```python
from pathlib import Path

from sem2surface import construct_surface

images = [Path("detector_A.tif"), Path("detector_B.tif"), Path("detector_C.tif")]
preview, X, Y, Z, warning = construct_surface(
    images,
    z_scaling_factor_per_pixel=217.27243,
    remove_curvature=True,
    save_file_type="NPZ",
    output_dir="results",
)
```

Pixel size and manual curvature radii use metres in the Python API. Returned
coordinate and height arrays use micrometres. The old `constructSurface`
function remains as a compatibility wrapper for version 0.1 scripts, but only
FFT reconstruction is accepted and the old atomic-number arguments are ignored.

## Outputs

Every reconstruction creates:

- a colour PNG of the reconstructed surface;
- a grayscale PNG suitable for further image analysis;
- a UTF-8 log containing parameters, input names, angles, and surface RMS.

Surface arrays can additionally be saved as CSV, compressed NumPy NPZ, or VTK
structured-grid data. Optional diagnostic output includes the detector/PCA
decomposition, Radon search, and oriented gradients.

When timestamps are disabled, an existing output with the same name is replaced.
Choose a dedicated output folder or enable timestamps when results must be kept.

For TIFF acquisitions, `sem2surface` automatically removes a microscope
annotation footer when it detects a nearly uniform bright separator followed by
a statistically distinct lower band. The detector works with both 8-bit Zeiss
and 16-bit FEI exports, leaves footer-free images unchanged, and records every
detected crop in the processing log.

## Reference examples and scaling

The [examples directory](https://github.com/vyastreb/sem2surface/tree/master/examples)
contains the reference analyses:

- `Surface_1` and `Surface_2`: representative reconstructed surfaces;
- `Vickers_imprint`: reconstruction of a Vickers indentation;
- `Vickers_imprint_scaling`: identification of the Z scaling factor from the
  known Vickers geometry.

After installing the package with the VTK extra, an example can be run from any
working directory:

```bash
python examples/Surface_1/test_without_gui.py
```

<!-- PyPI cannot resolve repository-relative images. Keep this absolute URL. -->
![Reconstruction of the indented surface](https://raw.githubusercontent.com/vyastreb/sem2surface/master/img/indent_superposition.jpg)

## Release notes

### 0.3.0

- Added interactive cropping shared across detector images, larger previews of
  the active crop, and a height map oriented like the SEM images.
- Added signal coverage, optional interpolation of small detector gaps, and
  masked reconstruction that leaves unresolved areas blank.
- Added slope consistency to estimate directions from the measured slopes,
  with a height-sign control and user-supplied Z scale.
- Added detector-response fitting from a Vickers imprint, with a default 136°
  opposite-face angle and a custom-angle option.
- Added a flat reference strip for spatial drift correction and default
  removal of the final surface tilt.

### 0.2.2

- Replaced the historical hard-coded footer threshold with bit-depth-independent
  SEM annotation-band detection.
- Added safeguards against cropping isolated bright lines in specimen data.
- Added per-image logging of detected footers and removed row counts.
- Added regression coverage for 8-bit Zeiss, 16-bit FEI, footer-free, and
  isolated-line images.

## Development

Create an isolated environment and install the editable project with its test
tools:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
python -m pytest
python -m build
python -m twine check dist/*
```

### Maintainer release checklist

Use a clean virtual environment and update the version in both
`pyproject.toml` and `src/sem2surface.py`. Review the changes and run the test
suite.

```bash
python -m pytest -q
```

Commit the release changes, tag that commit, and push the commit and tag to
GitHub. Build the final artifacts from the tagged source.

```bash
git tag -a v0.3.0 -m "Release sem2surface 0.3.0"
python -m build --outdir dist
python -m twine check dist/sem2surface-0.3.0-py3-none-any.whl dist/sem2surface-0.3.0.tar.gz
```

Install the wheel in a fresh virtual environment and check
`sem2surface --version` before publishing. For an optional TestPyPI trial,
use a separate account and API token. Upload the two files for this version.

```bash
python -m twine upload --repository testpypi \
  dist/sem2surface-0.3.0-py3-none-any.whl dist/sem2surface-0.3.0.tar.gz
```

When prompted, use `__token__` as the username and the complete TestPyPI token,
including its `pypi-` prefix, as the password. Install the runtime dependencies
from PyPI before testing the wheel from TestPyPI.

```bash
python -m pip install --index-url https://test.pypi.org/simple/ --no-deps sem2surface==0.3.0
sem2surface --version
```

For the production release, authenticate with your PyPI token and upload
the verified artifacts. PyPI does not allow an uploaded file to be replaced.

```bash
python -m twine upload dist/sem2surface-0.3.0-py3-none-any.whl dist/sem2surface-0.3.0.tar.gz
```

PyPI and TestPyPI use separate accounts and tokens. Never commit a token or put
one directly in a command. For later automated releases, prefer
[PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/).

## Method references

1. Neggers, J. et al. (2021). Principal image decomposition for multi-detector
   backscatter electron topography reconstruction. *Ultramicroscopy*, 227,
   113200. [DOI](https://doi.org/10.1016/j.ultramic.2020.113200)
2. Frankot, R. T. and Chellappa, R. (1988). A method for enforcing integrability
   in shape from shading algorithms. *IEEE Transactions on Pattern Analysis and
   Machine Intelligence*, 10(4), 439-451.
   [DOI](https://doi.org/10.1109/34.3909)

## Author and license

Developed by Vladislav A. Yastrebov, CNRS, Mines Paris – PSL, Centre des
matériaux. Distributed under the
[BSD 3-Clause License](https://github.com/vyastreb/sem2surface/blob/master/LICENSE).
