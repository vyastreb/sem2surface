"""Tkinter interface for sem2surface."""

from __future__ import annotations

import json
import queue
import threading
import tkinter as tk
from math import ceil, floor, hypot
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from sem2surface import (
    DEFAULT_MAX_GAP_AREA,
    DEFAULT_SIGNAL_FLOOR,
    DEFAULT_VICKERS_FACE_ANGLE,
    CropBounds,
    _interpolatable_pixels,
    _load_detector_data,
    _missing_signal,
    _read_detector_calibration,
    _register_detector,
    construct_surface,
    fit_vickers_calibration,
    get_pixel_width,
)


DEFAULT_Z_SCALE = 2.1727243e2
DEFAULT_GAUSSIAN_SIGMA = 1.0
RADON_ORIENTATION = "Radon orientation"
CONSISTENT_ORIENTATION = "Slope consistency"
CALIBRATED_RESPONSE = "Calibrated response"


def _prepare_preview_image(source: Image.Image) -> Image.Image:
    """Return an 8-bit RGB image suitable for display by Tk.

    Pillow clips ``I;16`` SEM images when they are converted directly to RGB.
    Normalizing the finite data range first preserves their visible contrast.
    """
    if source.mode == "F" or source.mode == "I" or source.mode.startswith("I;16"):
        pixels = np.asarray(source, dtype=np.float64)
        finite = np.isfinite(pixels)
        preview = np.zeros(pixels.shape, dtype=np.uint8)
        if finite.any():
            minimum = float(pixels[finite].min())
            maximum = float(pixels[finite].max())
            if maximum > minimum:
                scaled = (pixels[finite] - minimum) * (255.0 / (maximum - minimum))
                preview[finite] = np.clip(scaled, 0, 255).astype(np.uint8)
        return Image.fromarray(preview, mode="L").convert("RGB")
    return source.convert("RGB")


def _detector_preview(pixels: np.ndarray, size: tuple[int, int]) -> Image.Image:
    preview = _prepare_preview_image(Image.fromarray(pixels.astype(np.float32)))
    preview.thumbnail(size, Image.Resampling.LANCZOS)
    return preview


def _shade_crop(
    image: Image.Image, bounds: CropBounds, source_size: tuple[int, int]
) -> Image.Image:
    width, height = source_size
    left, top, right, bottom = bounds
    box = (
        left * image.width // width,
        top * image.height // height,
        (right * image.width + width - 1) // width,
        (bottom * image.height + height - 1) // height,
    )
    shaded = Image.blend(image, Image.new("RGB", image.size), 0.9)
    shaded.paste(image.crop(box), box)
    return shaded


class _CropDialog(tk.Toplevel):
    def __init__(
        self,
        parent: tk.Tk,
        paths: list[Path],
        previews: list[Image.Image],
        source_size: tuple[int, int],
        initial: CropBounds | None,
    ) -> None:
        super().__init__(parent)
        self.title("Crop")
        self.transient(parent)
        self.result: CropBounds | None = None
        self.paths = paths
        self.previews = previews
        self.source_size = source_size
        self.detector_index = 0
        width, height = source_size
        left, top, right, bottom = initial or (0, 0, width, height)

        detector_row = tk.Frame(self)
        detector_row.pack(fill="x", padx=10, pady=(10, 5))
        tk.Button(detector_row, text="Next detector", command=self._next_detector).pack(
            side=tk.RIGHT
        )
        self.detector_label = tk.Label(detector_row, anchor="w")
        self.detector_label.pack(side=tk.LEFT, fill="x", expand=True)

        preview_width, preview_height = previews[0].size
        self.canvas = tk.Canvas(
            self, width=preview_width, height=preview_height, highlightthickness=0
        )
        self.canvas.pack(padx=10)
        self.canvas_image = self.canvas.create_image(0, 0, anchor=tk.NW)

        controls = tk.LabelFrame(self, text="Crop (pixels)", padx=8, pady=4)
        controls.pack(fill="x", padx=10, pady=(8, 4))
        controls.columnconfigure((0, 1), weight=1)
        self.trims: list[tk.IntVar] = []
        self.sliders: list[tk.Scale] = []
        trims = (left, width - right, top, height - bottom)
        sizes = (width, width, height, height)
        for i, name in enumerate(("x+  Left", "x−  Right", "y+  Top", "y−  Bottom")):
            value, size = trims[i], sizes[i]
            trim = tk.IntVar(self, value=value)
            self.trims.append(trim)
            slider = tk.Scale(
                controls, label=name, from_=0, to=size - 2 - trims[i ^ 1], orient=tk.HORIZONTAL,
                variable=trim,
            )
            slider.grid(row=i // 2, column=i % 2, sticky="ew", padx=4)
            self.sliders.append(slider)

        self.crop_label = tk.Label(self)
        self.crop_label.pack()
        actions = tk.Frame(self)
        actions.pack(padx=10, pady=(5, 10))
        for label, action in (
            ("Apply", self._apply), ("Reset", self._reset), ("Cancel", self.destroy)
        ):
            tk.Button(actions, text=label, command=action, width=8).pack(side=tk.LEFT, padx=4)
        self.bind("<Escape>", lambda _event: self.destroy())
        for trim in self.trims:
            trim.trace_add("write", self._redraw)
        self._redraw()
        self.grab_set()

    def _bounds(self) -> CropBounds:
        width, height = self.source_size
        left, right, top, bottom = (trim.get() for trim in self.trims)
        return left, top, width - right, height - bottom

    def _redraw(self, *_change: str) -> None:
        width, height = self.source_size
        sizes = (width, width, height, height)
        for i, slider in enumerate(self.sliders):
            limit = sizes[i] - 2 - self.trims[i ^ 1].get()
            if float(slider.cget("to")) != limit:
                slider.config(to=limit)
        i = self.detector_index
        bounds = self._bounds()
        image = _shade_crop(self.previews[i], bounds, self.source_size)
        self.photo = ImageTk.PhotoImage(image, master=self)
        self.canvas.itemconfigure(self.canvas_image, image=self.photo)
        self.detector_label.config(text=f"Detector {i + 1}/{len(self.paths)}   {self.paths[i].name}")
        left, top, right, bottom = bounds
        self.crop_label.config(
            text=f"{right - left} × {bottom - top} pixels   "
                 f"X [{left}, {right})   Y [{top}, {bottom})"
        )

    def _next_detector(self) -> None:
        self.detector_index = (self.detector_index + 1) % len(self.previews)
        self._redraw()

    def _reset(self) -> None:
        for trim in self.trims:
            trim.set(0)

    def _apply(self) -> None:
        self.result = self._bounds()
        self.destroy()


class _VickersDialog(tk.Toplevel):
    def __init__(self, parent: tk.Tk, source: Image.Image, name: str) -> None:
        super().__init__(parent)
        self.title(f"Calibrate from Vickers · {name}")
        self.transient(parent)
        self.geometry("760x590")
        self.minsize(480, 360)
        self.source = source
        self.full_bounds = (0, 0, *source.size)
        self.bounds = self.full_bounds
        self.corners: list[tuple[float, float]] = []
        self.flat_bounds: CropBounds | None = None
        self.result: tuple[list[tuple[float, float]], CropBounds, float] | None = None
        self.drag_start: tuple[float, float] | None = None
        self.zoom = tk.BooleanVar(self, value=True)

        toolbar = ttk.Frame(self)
        toolbar.pack(fill="x", padx=8, pady=5)
        ttk.Checkbutton(toolbar, text="Zoom on drag", variable=self.zoom, command=self._instructions).pack(
            side=tk.LEFT
        )
        ttk.Button(toolbar, text="Full image", command=self._show_full).pack(side=tk.LEFT, padx=4)
        ttk.Button(toolbar, text="Undo", command=self._undo).pack(side=tk.LEFT)

        geometry = ttk.Frame(self)
        geometry.pack(fill="x", padx=8)
        self.face_angle = tk.StringVar(self, value=f"{DEFAULT_VICKERS_FACE_ANGLE:g}")
        self.custom_angle = tk.BooleanVar(self, value=False)
        ttk.Label(geometry, text="Opposite-face angle (°)").pack(side=tk.LEFT)
        self.face_angle_entry = tk.Entry(
            geometry, width=7, textvariable=self.face_angle, state=tk.DISABLED,
            disabledbackground="#e5e5e5", disabledforeground="#676767",
        )
        self.face_angle_entry.pack(side=tk.LEFT, padx=5)
        self.custom_angle_button = ttk.Checkbutton(
            geometry, text="Custom angle", variable=self.custom_angle, command=self._toggle_custom_angle
        )
        self.custom_angle_button.pack(side=tk.LEFT)

        self.status = ttk.Label(self, anchor="w", padding=(8, 2))
        self.status.pack(fill="x")
        self.canvas = tk.Canvas(self, highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True, padx=8)
        self.canvas.bind("<Configure>", self._render)
        self.canvas.bind("<ButtonPress-1>", self._start)
        self.canvas.bind("<B1-Motion>", self._drag)
        self.canvas.bind("<ButtonRelease-1>", self._finish)

        actions = ttk.Frame(self)
        actions.pack(fill="x", padx=8, pady=6)
        self.fit_button = ttk.Button(actions, text="Fit calibration…", command=self._apply)
        self.fit_button.pack(side=tk.RIGHT)
        ttk.Button(actions, text="Cancel", command=self.destroy).pack(side=tk.RIGHT, padx=4)
        self.bind("<Escape>", lambda _event: self.destroy())
        self._instructions()
        self.grab_set()

    def _instructions(self) -> None:
        if self.zoom.get():
            message = "Drag a box around the imprint to zoom. Include some flat surface."
        elif len(self.corners) < 4:
            message = f"Click corner {len(self.corners) + 1} of 4. Mark the outer tips of the diamond."
        else:
            message = "Drag a rectangle over flat, unworn material outside the imprint."
            if self.flat_bounds is not None:
                message = "Four corners and a flat patch selected."
        self.status.config(text=message)
        self.fit_button.config(state=tk.NORMAL if self.flat_bounds is not None else tk.DISABLED)

    def _show_full(self) -> None:
        self.bounds = self.full_bounds
        self._render()

    def _undo(self) -> None:
        if self.flat_bounds is not None:
            self.flat_bounds = None
        elif self.corners:
            self.corners.pop()
        self._instructions()
        self._render()

    def _render(self, _event: tk.Event | None = None) -> None:
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        preview = _prepare_preview_image(self.source.crop(self.bounds))
        scale = min(width / preview.width, height / preview.height)
        shown = preview.resize(
            (max(1, round(preview.width * scale)), max(1, round(preview.height * scale))),
            Image.Resampling.NEAREST if scale >= 1 else Image.Resampling.LANCZOS,
        )
        x, y = (width - shown.width) / 2, (height - shown.height) / 2
        self.view = (x, y, shown.width, shown.height)
        self.photo = ImageTk.PhotoImage(shown, master=self)
        self.canvas.delete("all")
        self.canvas.create_image(x, y, anchor=tk.NW, image=self.photo)
        for i, corner in enumerate(self.corners, start=1):
            cx, cy = self._canvas_point(corner)
            self.canvas.create_oval(cx - 4, cy - 4, cx + 4, cy + 4, outline="#ffcc58", width=2)
            self.canvas.create_text(cx + 7, cy - 7, anchor=tk.SW, text=str(i), fill="#ffcc58")
        if self.flat_bounds is not None:
            self.canvas.create_rectangle(
                *self._canvas_point(self.flat_bounds[:2]), *self._canvas_point(self.flat_bounds[2:]),
                outline="#6ae9fd", width=2,
            )

    def _canvas_point(self, point: tuple[float, float]) -> tuple[float, float]:
        x, y, width, height = self.view
        left, top, right, bottom = self.bounds
        return x + (point[0] - left) * width / (right - left), y + (point[1] - top) * height / (bottom - top)

    def _image_point(self, event: tk.Event) -> tuple[float, float]:
        x, y, width, height = self.view
        left, top, right, bottom = self.bounds
        return (
            left + np.clip((event.x - x) / width, 0, 1) * (right - left),
            top + np.clip((event.y - y) / height, 0, 1) * (bottom - top),
        )

    def _start(self, event: tk.Event) -> None:
        x, y, width, height = self.view
        if x <= event.x < x + width and y <= event.y < y + height:
            self.drag_start = self._image_point(event)

    def _drag(self, event: tk.Event) -> None:
        if self.drag_start is not None and (self.zoom.get() or len(self.corners) == 4):
            self.canvas.delete("selection")
            self.canvas.create_rectangle(
                *self._canvas_point(self.drag_start), event.x, event.y,
                outline="#6ae9fd", width=2, tags="selection",
            )

    def _finish(self, event: tk.Event) -> None:
        first = self.drag_start
        self.drag_start = None
        self.canvas.delete("selection")
        if first is None:
            return
        if not self.zoom.get() and len(self.corners) < 4:
            self.corners.append(first)
        else:
            last = self._image_point(event)
            x0, x1 = sorted((first[0], last[0]))
            y0, y1 = sorted((first[1], last[1]))
            if x1 - x0 < 2 or y1 - y0 < 2:
                return
            bounds = floor(x0), floor(y0), ceil(x1), ceil(y1)
            if self.zoom.get():
                self.bounds = bounds
                self.zoom.set(False)
            else:
                self.flat_bounds = bounds
        self._instructions()
        self._render()

    def _apply(self) -> None:
        if self.flat_bounds is None:
            return
        try:
            angle = float(self.face_angle.get())
        except ValueError:
            angle = float("nan")
        if not 0 < angle < 180:
            self.status.config(text="Enter an opposite-face angle between 0 and 180 degrees.")
            self.face_angle_entry.focus_set()
            return
        self.result = self.corners, self.flat_bounds, angle
        self.destroy()

    def _toggle_custom_angle(self) -> None:
        if self.custom_angle.get():
            self.face_angle_entry.config(state=tk.NORMAL)
            self.face_angle_entry.focus_set()
            self.face_angle_entry.selection_range(0, tk.END)
        else:
            self.face_angle.set(f"{DEFAULT_VICKERS_FACE_ANGLE:g}")
            self.face_angle_entry.config(state=tk.DISABLED)


class _SignalCoverage(ttk.Frame):
    def __init__(self, parent: ttk.Notebook, app: SEMto3Dinterface) -> None:
        super().__init__(parent, padding=5)
        self.app = app
        self.paths: tuple[Path, ...] = ()
        self.images: np.ndarray | None = None
        self.previews: list[Image.Image] = []
        self.loaded_calibration = None
        self.mask_key = None
        self.refresh_id: str | None = None
        self.view: CropBounds | None = None
        self.measurement = None
        self.drag_start = None

        detectors = ttk.Frame(self)
        detectors.pack(fill="x")
        self.detector = ttk.Combobox(detectors, state="readonly", width=21)
        self.detector.pack(side=tk.LEFT, fill="x", expand=True)
        self.detector.bind("<<ComboboxSelected>>", self.schedule_refresh)
        self.all_detectors = tk.BooleanVar(self, value=True)
        ttk.Checkbutton(
            detectors, text="Overlay all detectors", variable=self.all_detectors,
            command=self.schedule_refresh,
        ).pack(side=tk.RIGHT, padx=(5, 0))

        tools = ttk.Frame(self)
        tools.pack(fill="x", pady=(5, 0))
        self.mode = tk.StringVar(self, value="measure")
        for name, mode in (("Measure", "measure"), ("Select crop", "crop"),
                           ("Zero-height patch", "reference")):
            ttk.Radiobutton(tools, text=name, value=mode, variable=self.mode).pack(side=tk.LEFT)
        reference_tools = ttk.Frame(self)
        reference_tools.pack(fill="x")
        ttk.Radiobutton(
            reference_tools, text="Flat reference strip", value="flat", variable=self.mode
        ).pack(side=tk.LEFT)
        ttk.Button(
            reference_tools, text="Clear strip", command=lambda: self._clear_reference(flat=True)
        ).pack(side=tk.RIGHT)
        ttk.Button(
            reference_tools, text="Clear patch", command=self._clear_reference
        ).pack(side=tk.RIGHT)
        self.remove_average_slope = tk.BooleanVar(self, value=True)
        ttk.Checkbutton(
            self, text="Remove average slope", variable=self.remove_average_slope
        ).pack(anchor="w")

        legend = ttk.Frame(self)
        legend.pack(fill="x", pady=(4, 0))
        ttk.Label(legend, text="No signal", foreground="#a02f17").pack(side=tk.LEFT)
        ttk.Label(legend, text="Filled on run", foreground="#00695e").pack(side=tk.LEFT, padx=10)

        self.canvas = tk.Canvas(self, width=500, height=500, highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True, pady=4)
        self.canvas.bind("<Configure>", self.schedule_refresh)
        self.canvas.bind("<ButtonPress-1>", self._start_selection)
        self.canvas.bind("<B1-Motion>", self._update_selection)
        self.canvas.bind("<ButtonRelease-1>", self._finish_selection)
        self.summary = ttk.Label(self, anchor="w")
        self.summary.pack(fill="x")
        self.status = ttk.Label(self, anchor="w", text="Drag a line or rectangle on the detector image.")
        self.status.pack(fill="x", pady=(3, 0))

    def reset(self) -> None:
        self.paths = ()
        self.images = None
        self.previews = []
        self.mask_key = None
        self.measurement = None
        self.drag_start = None
        self.view = None
        self.status.config(text="Drag a line or rectangle on the detector image.")
        self.schedule_refresh()

    def schedule_refresh(self, *_event: object) -> None:
        if self.refresh_id is None:
            self.refresh_id = self.after_idle(self.refresh)

    def refresh(self) -> None:
        self.refresh_id = None
        if not self.winfo_ismapped():
            return
        paths = tuple(self.app.filepaths)
        try:
            if len(paths) < 3:
                raise ValueError("Select three to five detector images to view signal coverage.")
            enabled, signal_floor, max_gap_area = self.app._interpolation_options()
            calibration = self.app.calibration_path
            calibration_key = (calibration, signal_floor) if calibration is not None else None
            if paths != self.paths or calibration_key != self.loaded_calibration:
                images = _load_detector_data(paths)
                if calibration is not None:
                    _, offsets, registration = _read_detector_calibration(calibration, paths)
                    images = [
                        _register_detector(image, shift_rc, signal_floor)
                        for image, shift_rc in zip(images, registration)
                    ]
                    self.offsets = offsets[:, None, None]
                self.images = np.stack(images)
                self.previews = [_detector_preview(pixels, (1200, 900)) for pixels in self.images]
                self.detector.config(values=[
                    f"{i} · {path.name}" for i, path in enumerate(paths, start=1)
                ])
                self.detector.current(0)
                self.paths = paths
                self.loaded_calibration = calibration_key
                self.mask_key = None

            _, height, width = self.images.shape
            bounds = self.app.crop_bounds or (0, 0, width, height)
            key = (bounds, signal_floor, max_gap_area if enabled else None)
            if key != self.mask_key:
                left, top, right, bottom = bounds
                active = self.images[:, top:bottom, left:right]
                self.missing = _missing_signal(active, signal_floor)
                if calibration is not None:
                    self.missing |= active <= self.offsets
                self.filled = (_interpolatable_pixels(self.missing, max_gap_area)
                               if enabled else np.zeros_like(self.missing))
                self.mask_key = key
            self._draw(bounds, enabled)
        except (OSError, ValueError) as exc:
            self.canvas.delete("all")
            self.view = None
            self.summary.config(text=str(exc))

    def _draw(self, bounds: CropBounds, enabled: bool) -> None:
        _, height, width = self.images.shape
        source_size = (width, height)
        crop = self.app.crop_bounds
        detector = self.detector.current()
        image = self.previews[detector].copy()
        image.thumbnail(
            (max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())),
            Image.Resampling.LANCZOS,
        )

        measured = ~self.missing.any(axis=0)
        unfilled = self.missing & ~self.filled
        remaining = unfilled.any(axis=0)
        if self.all_detectors.get():
            red, teal = remaining, ~measured & ~remaining
        else:
            red, teal = unfilled[detector], self.filled[detector]
        left, top, right, bottom = bounds
        state = np.zeros((height, width), dtype=np.uint8)
        state[top:bottom, left:right] = np.where(red, 1, np.where(teal, 2, 0))
        states = np.asarray(Image.fromarray(state).resize(image.size, Image.Resampling.NEAREST))
        for index, colour in ((1, "#e65b3b"), (2, "#00a69b")):
            opacity = Image.fromarray((states == index).astype(np.uint8) * 195)
            image.paste(colour, (0, 0, *image.size), opacity)
        if crop is not None:
            image = _shade_crop(image, crop, source_size)

        self.canvas.delete("all")
        x0 = (self.canvas.winfo_width() - image.width) // 2
        y0 = (self.canvas.winfo_height() - image.height) // 2
        self.view = (x0, y0, x0 + image.width, y0 + image.height)
        self.photo = ImageTk.PhotoImage(image, master=self)
        self.canvas.create_image(x0, y0, anchor=tk.NW, image=self.photo)
        for reference, colour in (
            (self.app.reference_bounds, "#f7cf4a"), (self.app.flat_reference_bounds, "#6ae9fd")
        ):
            if reference is not None:
                self.canvas.create_rectangle(
                    *self._canvas_point(reference[:2]), *self._canvas_point(reference[2:]),
                    outline=colour, width=2,
                )
        if self.measurement is not None:
            first, last = self.measurement
            self.canvas.create_line(*self._canvas_point(first), *self._canvas_point(last),
                                    fill="#f7cf4a", width=2, arrow=tk.BOTH)
        summary = f"{right - left} × {bottom - top} px · Measured on all detectors: {measured.mean():.1%}"
        if enabled:
            summary += f"\nAfter filling: {(~remaining).mean():.1%}"
        self.summary.config(text=summary)

    def _canvas_point(self, point: tuple[float, float]) -> tuple[float, float]:
        x0, y0, x1, y1 = self.view
        _, height, width = self.images.shape
        x, y = point
        return x0 + x * (x1 - x0) / width, y0 + y * (y1 - y0) / height

    def _image_point(self, event: tk.Event) -> tuple[float, float]:
        x0, y0, x1, y1 = self.view
        _, height, width = self.images.shape
        return (
            min(max((event.x - x0) * width / (x1 - x0), 0), width),
            min(max((event.y - y0) * height / (y1 - y0), 0), height),
        )

    def _start_selection(self, event: tk.Event) -> None:
        if self.view is not None:
            x0, y0, x1, y1 = self.view
            if x0 <= event.x < x1 and y0 <= event.y < y1:
                self.drag_start = self._image_point(event)

    def _update_selection(self, event: tk.Event) -> None:
        if self.drag_start is None or self.view is None:
            return
        points = (*self._canvas_point(self.drag_start), *self._canvas_point(self._image_point(event)))
        self.canvas.delete("selection")
        if self.mode.get() == "measure":
            self.canvas.create_line(*points, fill="#f7cf4a", width=2, tags="selection")
        else:
            self.canvas.create_rectangle(*points, outline="#f7cf4a", width=2, tags="selection")

    def _finish_selection(self, event: tk.Event) -> None:
        first = self.drag_start
        self.drag_start = None
        self.canvas.delete("selection")
        if first is None or self.view is None:
            return
        last = self._image_point(event)
        mode = self.mode.get()
        if mode == "measure":
            self.measurement = first, last
            self.show_measurement()
        elif self.app.worker is not None and self.app.worker.is_alive():
            self.status.config(text="Wait for the current reconstruction to finish.")
        else:
            x0, x1 = sorted((first[0], last[0]))
            y0, y1 = sorted((first[1], last[1]))
            bounds = floor(x0), floor(y0), ceil(x1), ceil(y1)
            self._apply_selection(mode, bounds)
        self.schedule_refresh()

    def show_measurement(self, *_change: object) -> None:
        if self.measurement is None or self.mode.get() != "measure":
            return
        first, last = self.measurement
        distance_px = hypot(last[0] - first[0], last[1] - first[1])
        try:
            distance_um = distance_px * self.app._pixel_size() * 1e6
        except (OSError, ValueError):
            text = f"Length: {distance_px:.2f} px. Set the pixel size to measure in µm."
        else:
            text = f"Length: {distance_um:.2f} µm ({distance_px:.2f} px)"
        self.status.config(text=text)

    def _apply_selection(self, mode: str, bounds: CropBounds) -> None:
        left, top, right, bottom = bounds
        if right - left < 2 or bottom - top < 2:
            self.status.config(text="Select a rectangle at least 2 × 2 pixels.")
            return
        _, height, width = self.images.shape
        if mode == "crop":
            self.app._apply_crop(bounds, (width, height))
            self.status.config(text="Crop selected. Review its coverage before running.")
            return
        crop = self.app.crop_bounds or (0, 0, width, height)
        if not (crop[0] <= left < right <= crop[2] and crop[1] <= top < bottom <= crop[3]):
            self.status.config(text="Select the reference inside the current crop.")
            return
        signal = self.images[:, top:bottom, left:right]
        _, signal_floor, _ = self.app._interpolation_options()
        missing = _missing_signal(signal, signal_floor)
        if self.app.calibration_path is not None:
            missing |= signal <= self.offsets
        measured = ~missing.any(axis=0)
        if not measured.any():
            self.status.config(text="Select a patch with signal in every detector.")
            return
        if mode == "flat":
            self.app.flat_reference_bounds = bounds
            self.app.toggle_interpolation_options()
            description = "Flat reference strip set."
        else:
            self.app.reference_bounds = bounds
            description = "Zero-height patch set."
        self.status.config(text=f"{description} {measured.mean():.1%} measured on all detectors.")

    def _clear_reference(self, *, flat: bool = False) -> None:
        if flat:
            self.app.flat_reference_bounds = None
            self.app.toggle_interpolation_options()
            self.status.config(text="Flat reference strip cleared.")
        else:
            self.app.reference_bounds = None
            self.status.config(text="Zero-height patch cleared.")
        self.schedule_refresh()


def header() -> None:
    print("************************************************")
    print("*      SEM/BSE 3D surface reconstruction       *")
    print("************************************************")


class SEMto3Dinterface:
    """Desktop interface for reconstruction from three to five images."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("SEM/BSE 3D surface reconstruction")
        self.root.minsize(980, 720)
        self.root.protocol("WM_DELETE_WINDOW", self.exit_application)

        self.filepaths: list[Path] = []
        self.crop_bounds: CropBounds | None = None
        self.reference_bounds: CropBounds | None = None
        self.flat_reference_bounds: CropBounds | None = None
        self.calibration_path: Path | None = None
        self.uncalibrated_orientation = RADON_ORIENTATION
        self.drift_path: Path | None = None
        self.user_mask_preference: bool | None = None
        self.image_references: list[ImageTk.PhotoImage | None] = [None] * 5
        self.after_id: str | None = None
        self.worker: threading.Thread | None = None
        self.worker_results: queue.Queue[tuple[str, object]] = queue.Queue()

        self._build_controls()
        self._build_detector_panel()
        self._build_result_panel()
        self._build_information_panel()

        self.root.grid_columnconfigure(2, weight=1)
        self.root.grid_rowconfigure(0, weight=1)
        self.root.bind("<Configure>", self.on_resize)

    def _build_controls(self) -> None:
        self.left_frame = tk.Frame(self.root)
        self.left_frame.grid(row=0, column=0, padx=10, pady=5, sticky="ns")

        button_frame = tk.Frame(self.left_frame)
        button_frame.pack(pady=2)
        self.upload_button = tk.Button(
            button_frame, text="Upload Files", command=self.upload_files
        )
        self.upload_button.grid(row=0, column=0, padx=2, pady=2)
        self.reshuffle_button = tk.Button(
            button_frame,
            text="Reshuffle Images",
            command=self.reshuffle_images,
            state=tk.DISABLED,
        )
        self.reshuffle_button.grid(row=0, column=1, padx=2, pady=2)
        self.run_button = tk.Button(
            button_frame, text="Run 3D reconstruction", command=self.run, state=tk.DISABLED
        )
        self.run_button.grid(row=1, column=0, padx=2, pady=2)
        self.exit_button = tk.Button(
            button_frame, text="Exit", command=self.exit_application
        )
        self.exit_button.grid(row=1, column=1, padx=2, pady=2)

        scale_frame = tk.LabelFrame(
            self.left_frame, text="Z scaling factor per pixel (1/m)", padx=5, pady=5
        )
        scale_frame.pack(pady=3, fill="x")
        self.z_scale_entry = tk.Entry(scale_frame)
        self.z_scale_entry.insert(0, str(DEFAULT_Z_SCALE))
        self.z_scale_entry.pack(fill="x")

        direction = ttk.Frame(scale_frame)
        direction.pack(fill="x", pady=(5, 0))
        self.orientation_choice = ttk.Combobox(
            direction, values=(RADON_ORIENTATION, CONSISTENT_ORIENTATION), state="readonly", width=20
        )
        self.orientation_choice.set(RADON_ORIENTATION)
        self.orientation_choice.pack(side=tk.LEFT)
        self.orientation_choice.bind("<<ComboboxSelected>>", self._change_orientation)
        self.flip_height = tk.BooleanVar(value=False)
        self.flip_height_button = ttk.Checkbutton(
            direction, text="Reverse height sign", variable=self.flip_height, state=tk.DISABLED
        )
        self.flip_height_button.pack(side=tk.LEFT, padx=(5, 0))

        calibration = ttk.Frame(scale_frame)
        calibration.pack(fill="x", pady=(5, 0))
        self.calibration_button = ttk.Button(
            calibration, text="Load calibration…", command=self.load_calibration, state=tk.DISABLED
        )
        self.calibration_button.pack(side=tk.LEFT)
        self.vickers_button = ttk.Button(
            calibration, text="Fit Vickers…", command=self.fit_calibration, state=tk.DISABLED
        )
        self.vickers_button.pack(side=tk.LEFT, padx=4)
        self.clear_calibration_button = ttk.Button(
            calibration, text="Clear", command=self.clear_calibration, state=tk.DISABLED, width=6
        )
        self.clear_calibration_button.pack(side=tk.RIGHT)

        format_frame = tk.LabelFrame(
            self.left_frame, text="Output", padx=5, pady=5
        )
        format_frame.pack(pady=3, fill="x")
        self.output_format = tk.StringVar(value="do not save")
        format_row = tk.Frame(format_frame)
        format_row.pack(fill="x")
        for label, value in (
            ("CSV", "CSV"),
            ("NPZ", "NPZ"),
            ("VTK", "VTK"),
            ("do not save", "do not save"),
        ):
            tk.Radiobutton(
                format_row, text=label, variable=self.output_format, value=value
            ).pack(side=tk.LEFT, padx=(0, 7))

        self.output_directory = tk.StringVar(value=str(Path.cwd()))
        folder_row = tk.Frame(format_frame)
        folder_row.pack(fill="x", pady=(5, 0))
        tk.Button(folder_row, text="Output folder...", command=self.choose_output_folder).pack(
            side=tk.LEFT
        )
        self.output_directory_label = tk.Label(
            folder_row,
            text=self._short_path(Path(self.output_directory.get())),
            anchor="w",
            width=24,
        )
        self.output_directory_label.pack(side=tk.LEFT, padx=(5, 0), fill="x", expand=True)

        filters = tk.Frame(self.left_frame)
        filters.pack(pady=3, fill="x")
        cutoff_frame = tk.LabelFrame(filters, text="FFT cutoff", padx=5, pady=5)
        cutoff_frame.pack(side=tk.LEFT, fill="both", expand=True)
        self.cutoff_slider = tk.Scale(
            cutoff_frame, from_=0, to=100, orient=tk.HORIZONTAL, label="Cutoff (%)"
        )
        self.cutoff_slider.pack(fill="x")

        gaussian_frame = tk.LabelFrame(filters, text="Gaussian filter", padx=5, pady=5)
        gaussian_frame.pack(side=tk.LEFT, fill="both", expand=True, padx=(5, 0))
        self.gaussian_enabled = tk.BooleanVar(value=False)
        tk.Checkbutton(
            gaussian_frame,
            text="Enable",
            variable=self.gaussian_enabled,
            command=self.toggle_gaussian_entry,
        ).pack(anchor="w")
        self.gaussian_sigma = tk.DoubleVar(value=DEFAULT_GAUSSIAN_SIGMA)
        self.gaussian_entry = tk.Entry(
            gaussian_frame, textvariable=self.gaussian_sigma, width=10, state=tk.DISABLED
        )
        self.gaussian_entry.pack(anchor="w")

        interpolation = tk.LabelFrame(self.left_frame, text="Signal gaps", padx=5, pady=5)
        interpolation.pack(pady=3, fill="x")
        self.interpolate_missing = tk.BooleanVar(value=False)
        tk.Checkbutton(
            interpolation, text="Fill small interior gaps", variable=self.interpolate_missing,
            command=self.toggle_interpolation_options,
        ).pack(anchor="w")
        self.mask_missing = tk.BooleanVar(value=False)
        self.mask_missing_button = tk.Checkbutton(
            interpolation, text="Leave unresolved gaps blank", variable=self.mask_missing,
            command=self.toggle_interpolation_options,
        )
        self.mask_missing_button.pack(anchor="w")
        self.unmasked_cutoff = None
        interpolation_row = tk.Frame(interpolation)
        interpolation_row.pack(anchor="w")
        tk.Label(interpolation_row, text="Signal floor").pack(side=tk.LEFT)
        self.signal_floor = tk.StringVar(value=f"{DEFAULT_SIGNAL_FLOOR:g}")
        self.signal_floor_entry = tk.Entry(
            interpolation_row, textvariable=self.signal_floor, width=6, state=tk.DISABLED
        )
        self.signal_floor_entry.pack(side=tk.LEFT, padx=(2, 8))
        tk.Label(interpolation_row, text="Max gap area (px)").pack(side=tk.LEFT)
        self.max_gap_area = tk.StringVar(value=str(DEFAULT_MAX_GAP_AREA))
        self.max_gap_area_entry = tk.Entry(
            interpolation_row, textvariable=self.max_gap_area, width=6, state=tk.DISABLED
        )
        self.max_gap_area_entry.pack(side=tk.LEFT, padx=2)

        pixel_frame = tk.LabelFrame(
            self.left_frame, text="Pixel size (micrometres)", padx=5, pady=5
        )
        pixel_frame.pack(pady=3, fill="x")
        pixel_row = tk.Frame(pixel_frame)
        pixel_row.pack(fill="x")
        self.use_tiff_pixel_size = tk.BooleanVar(value=True)
        tk.Checkbutton(
            pixel_row,
            text="From TIFF",
            variable=self.use_tiff_pixel_size,
            command=self.toggle_pixel_size_entry,
        ).pack(side=tk.LEFT)
        tk.Label(pixel_row, text="manual").pack(side=tk.LEFT, padx=(10, 2))
        self.pixel_size_text = tk.StringVar()
        self.pixel_size_entry = tk.Entry(
            pixel_row, textvariable=self.pixel_size_text, width=12, state=tk.DISABLED
        )
        self.pixel_size_entry.pack(side=tk.LEFT)

        curvature_frame = tk.LabelFrame(
            self.left_frame, text="Curvature", padx=5, pady=5
        )
        curvature_frame.pack(pady=3, fill="x")
        self.remove_curvature = tk.BooleanVar(value=True)
        tk.Checkbutton(
            curvature_frame,
            text="Remove curvature",
            variable=self.remove_curvature,
            command=self.toggle_curvature_options,
        ).pack(anchor="w")
        self.curvature_mode = tk.StringVar(value="automatic")
        mode_row = tk.Frame(curvature_frame)
        mode_row.pack(anchor="w", padx=(20, 0))
        self.automatic_radio = tk.Radiobutton(
            mode_row,
            text="automatic",
            variable=self.curvature_mode,
            value="automatic",
            command=self.toggle_manual_curvature_entries,
        )
        self.automatic_radio.pack(side=tk.LEFT)
        self.manual_radio = tk.Radiobutton(
            mode_row,
            text="manual",
            variable=self.curvature_mode,
            value="manual",
            command=self.toggle_manual_curvature_entries,
        )
        self.manual_radio.pack(side=tk.LEFT)

        radii_row = tk.Frame(curvature_frame)
        radii_row.pack(anchor="w", padx=(20, 0))
        tk.Label(radii_row, text="Rx (m)").pack(side=tk.LEFT)
        self.rx_entry = tk.Entry(radii_row, width=10, state=tk.DISABLED)
        self.rx_entry.pack(side=tk.LEFT, padx=(2, 8))
        tk.Label(radii_row, text="Ry (m)").pack(side=tk.LEFT)
        self.ry_entry = tk.Entry(radii_row, width=10, state=tk.DISABLED)
        self.ry_entry.pack(side=tk.LEFT, padx=2)

        options_frame = tk.LabelFrame(self.left_frame, text="Options", padx=5, pady=5)
        options_frame.pack(pady=3, fill="x")
        self.timestamp_enabled = tk.BooleanVar(value=False)
        tk.Checkbutton(
            options_frame, text="Add time stamp", variable=self.timestamp_enabled
        ).pack(anchor="w")
        self.save_images = tk.BooleanVar(value=False)
        tk.Checkbutton(
            options_frame, text="Save extra images", variable=self.save_images
        ).pack(anchor="w")

    def _build_detector_panel(self) -> None:
        detector_frame = tk.Frame(self.root, width=180)
        detector_frame.grid(row=0, column=1, padx=5, pady=5, sticky="ns")
        self.crop_button = tk.Button(
            detector_frame, text="Crop…", command=self.edit_crop, state=tk.DISABLED
        )
        self.crop_button.pack(pady=(0, 2), fill="x")
        self.detector_canvases: list[tk.Canvas] = []
        self.filename_labels: list[tk.Label] = []
        for index in range(5):
            frame = tk.LabelFrame(detector_frame, text=f"Detector {index + 1}")
            frame.pack(pady=2, fill="x")
            canvas = tk.Canvas(frame, width=145, height=82, relief=tk.SUNKEN, borderwidth=1)
            canvas.pack(padx=4, pady=2)
            label = tk.Label(frame, text="", wraplength=150)
            label.pack(padx=2, pady=2)
            self.detector_canvases.append(canvas)
            self.filename_labels.append(label)

    def _build_result_panel(self) -> None:
        self.result_tabs = ttk.Notebook(self.root)
        self.result_tabs.grid(row=0, column=2, padx=5, pady=5, sticky="nsew")
        self.result_frame = ttk.Frame(self.result_tabs)
        self.result_canvas = tk.Canvas(self.result_frame, width=500, height=500)
        self.result_canvas.pack(expand=True, fill="both", padx=5, pady=5)
        self.coverage = _SignalCoverage(self.result_tabs, self)
        self.result_tabs.add(self.result_frame, text="Reconstruction")
        self.result_tabs.add(self.coverage, text="Signal coverage")
        self.result_tabs.bind("<<NotebookTabChanged>>", self.coverage.schedule_refresh)
        self.drift_frame = ttk.Frame(self.result_tabs)
        self.drift_canvas = tk.Canvas(self.drift_frame, width=500, height=500)
        self.drift_canvas.pack(expand=True, fill="both", padx=5, pady=5)
        self.drift_canvas.bind("<Configure>", self._display_drift)
        self.drift_canvas.bind("<Map>", self._display_drift)
        self.result_tabs.bind("<<NotebookTabChanged>>", self._display_drift, add="+")
        for option in (self.interpolate_missing, self.mask_missing, self.signal_floor, self.max_gap_area):
            option.trace_add("write", self.coverage.schedule_refresh)
        for option in (self.use_tiff_pixel_size, self.pixel_size_text):
            option.trace_add("write", self.coverage.show_measurement)

    def _build_information_panel(self) -> None:
        info_frame = tk.LabelFrame(self.root, text="Information")
        info_frame.grid(row=1, column=0, columnspan=3, padx=10, pady=5, sticky="ew")
        self.information = tk.Label(info_frame, text="Select three to five detector images.")
        self.information.pack(padx=5, pady=5)

    @staticmethod
    def _short_path(path: Path) -> str:
        text = str(path)
        return text if len(text) <= 32 else "..." + text[-29:]

    def choose_output_folder(self) -> None:
        selected = filedialog.askdirectory(
            title="Select output folder", initialdir=self.output_directory.get()
        )
        if selected:
            self.output_directory.set(selected)
            self.output_directory_label.config(text=self._short_path(Path(selected)))

    def exit_application(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            messagebox.showwarning(
                "Reconstruction running", "Wait for the current reconstruction to finish."
            )
            return
        self.root.destroy()

    def on_resize(self, _event: tk.Event | None = None) -> None:
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
        self.after_id = self.root.after(250, self.update_images)

    @staticmethod
    def _preview(
        path: Path, width: int, height: int, *, crop_bounds: CropBounds | None = None
    ) -> ImageTk.PhotoImage:
        with Image.open(path) as source:
            image = _prepare_preview_image(source)
            image.thumbnail((max(width, 1), max(height, 1)), Image.Resampling.LANCZOS)
            if crop_bounds is not None:
                image = _shade_crop(image, crop_bounds, source.size)
        return ImageTk.PhotoImage(image)

    def edit_crop(self) -> None:
        try:
            images = _load_detector_data(self.filepaths)
            height, width = images[0].shape
            if width < 2:
                raise ValueError("Detector images must be at least two pixels wide to crop")
            size = (
                max(1, min(720, self.root.winfo_screenwidth() - 40)),
                max(1, min(480, self.root.winfo_screenheight() - 270)),
            )
            previews = [_detector_preview(pixels, size) for pixels in images]
        except (OSError, ValueError) as exc:
            messagebox.showerror("Crop unavailable", str(exc))
            return

        dialog = _CropDialog(self.root, self.filepaths, previews, (width, height), self.crop_bounds)
        self.root.wait_window(dialog)
        if dialog.result is None:
            return
        self._apply_crop(dialog.result, (width, height))

    def _apply_crop(self, bounds: CropBounds, source_size: tuple[int, int]) -> None:
        width, height = source_size
        left, top, right, bottom = bounds
        for attribute in ("reference_bounds", "flat_reference_bounds"):
            reference = getattr(self, attribute)
            if reference is not None:
                ref_left, ref_top, ref_right, ref_bottom = reference
                if not (left <= ref_left < ref_right <= right and top <= ref_top < ref_bottom <= bottom):
                    setattr(self, attribute, None)
        self.toggle_interpolation_options()
        if bounds == (0, 0, width, height):
            self.crop_bounds = None
            self.information.config(text="Using the full detector area.")
        else:
            self.crop_bounds = bounds
            self.information.config(
                text=f"Shared crop applied. {right - left} × {bottom - top} pixels."
            )
        self.update_images()
        self.coverage.schedule_refresh()

    def update_images(self) -> None:
        self.after_id = None
        for index, canvas in enumerate(self.detector_canvases):
            canvas.delete("all")
            if index >= len(self.filepaths):
                self.image_references[index] = None
                self.filename_labels[index].config(text="")
                continue
            width = max(canvas.winfo_width() - 6, 1)
            height = max(canvas.winfo_height() - 6, 1)
            try:
                photo = self._preview(
                    self.filepaths[index], width, height, crop_bounds=self.crop_bounds
                )
            except (OSError, ValueError) as exc:
                self.image_references[index] = None
                canvas.create_text(width // 2, height // 2, text="Preview unavailable")
                self.information.config(text=f"Could not preview {self.filepaths[index].name}: {exc}")
            else:
                self.image_references[index] = photo
                canvas.create_image(width // 2, height // 2, anchor=tk.CENTER, image=photo)
            self.filename_labels[index].config(text=self.filepaths[index].name)

    def upload_files(self) -> None:
        selected = filedialog.askopenfilenames(
            title="Select three to five detector images",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.tif *.tiff *.bmp"),
                ("All files", "*.*"),
            ],
        )
        if not selected:
            return
        self.filepaths = [Path(path) for path in selected[:5]]
        self.crop_bounds = None
        self.reference_bounds = None
        self.flat_reference_bounds = None
        self.clear_calibration()
        self.coverage.reset()
        self.output_directory.set(str(self.filepaths[0].parent))
        self.output_directory_label.config(
            text=self._short_path(self.filepaths[0].parent)
        )
        count = len(self.filepaths)
        valid = 3 <= count <= 5
        self.run_button.config(state=tk.NORMAL if valid else tk.DISABLED)
        self.reshuffle_button.config(state=tk.NORMAL if valid else tk.DISABLED)
        self.crop_button.config(state=tk.NORMAL if valid else tk.DISABLED)
        self.calibration_button.config(state=tk.NORMAL if valid else tk.DISABLED)
        self.vickers_button.config(state=tk.NORMAL if valid else tk.DISABLED)
        self.information.config(
            text=(
                f"Loaded {count} detector images."
                if valid
                else "At least three detector images are required."
            )
        )
        self.update_images()

    def reshuffle_images(self) -> None:
        count = len(self.filepaths)
        if count == 3:
            self.filepaths[1], self.filepaths[2] = self.filepaths[2], self.filepaths[1]
        elif count in (4, 5):
            self.filepaths = [self.filepaths[-1], *self.filepaths[:-1]]
            self.filepaths[-2], self.filepaths[-1] = (
                self.filepaths[-1],
                self.filepaths[-2],
            )
        self.update_images()
        self.coverage.schedule_refresh()

    def display_reconstruction(self, image_path: str | Path) -> None:
        self._display_output(self.result_canvas, Path(image_path))

    def _display_drift(self, _event: tk.Event) -> None:
        if self.drift_path is not None and self.drift_canvas.winfo_ismapped():
            self._display_output(self.drift_canvas, self.drift_path)

    def _display_output(self, canvas: tk.Canvas, image_path: Path) -> None:
        width = max(canvas.winfo_width() - 10, 1)
        height = max(canvas.winfo_height() - 10, 1)
        photo = self._preview(Path(image_path), width, height)
        canvas.delete("all")
        canvas.create_image(width // 2, height // 2, anchor=tk.CENTER, image=photo)
        canvas.image = photo

    def load_calibration(self) -> None:
        if len(self.filepaths) < 3:
            messagebox.showerror("Detector calibration", "Select the detector images first.")
            return
        filename = filedialog.askopenfilename(
            title="Load detector calibration", filetypes=[("Detector calibration", "*.json")]
        )
        if not filename:
            return
        path = Path(filename)
        try:
            _read_detector_calibration(path, self.filepaths)
        except ValueError as exc:
            messagebox.showerror("Detector calibration", str(exc))
            return
        self._activate_calibration(path)
        self.information.config(text=f"Loaded detector calibration {path.name}.")

    def _activate_calibration(self, path: Path) -> None:
        self.calibration_path = path
        self.orientation_choice.set(CALIBRATED_RESPONSE)
        self.orientation_choice.config(state=tk.DISABLED)
        self.flip_height_button.config(state=tk.DISABLED)
        self.clear_calibration_button.config(state=tk.NORMAL)
        self.coverage.paths = ()
        self.toggle_interpolation_options()
        self.coverage.schedule_refresh()

    def clear_calibration(self) -> None:
        if self.calibration_path is not None:
            self.information.config(text=f"Detector calibration cleared. {self.uncalibrated_orientation}.")
        self.calibration_path = None
        self.orientation_choice.set(self.uncalibrated_orientation)
        self.orientation_choice.config(state="readonly")
        self.clear_calibration_button.config(state=tk.DISABLED)
        self._change_orientation()
        self.coverage.schedule_refresh()

    def _uses_slope_consistency(self) -> bool:
        return self.calibration_path is None and self.uncalibrated_orientation == CONSISTENT_ORIENTATION

    def _change_orientation(self, _event: tk.Event | None = None) -> None:
        self.uncalibrated_orientation = self.orientation_choice.get()
        self.flip_height_button.config(state=tk.NORMAL if self._uses_slope_consistency() else tk.DISABLED)
        self.toggle_interpolation_options()

    def fit_calibration(self) -> None:
        paths = list(self.filepaths)
        if len(paths) < 3:
            messagebox.showerror("Vickers calibration", "Select the detector images first.")
            return
        try:
            _, signal_floor, _ = self._interpolation_options()
            with Image.open(paths[0]) as source:
                dialog = _VickersDialog(self.root, source.copy(), paths[0].name)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Vickers calibration", str(exc))
            return
        self.root.wait_window(dialog)
        if dialog.result is None:
            return
        corners, flat_bounds, angle = dialog.result
        self._set_running(True)
        self.information.config(text="Fitting Vickers calibration…")
        self.worker = threading.Thread(
            target=self._fit_vickers_worker, args=(paths, corners, flat_bounds, signal_floor, angle),
            daemon=True,
        )
        self.worker.start()
        self.root.after(100, self._poll_worker)

    def _fit_vickers_worker(
        self, paths: list[Path], corners: list[tuple[float, float]], flat: CropBounds,
        signal_floor: float, face_angle_deg: float,
    ) -> None:
        try:
            profile = fit_vickers_calibration(
                paths, corners, flat, signal_floor=signal_floor, face_angle_deg=face_angle_deg,
            )
        except Exception as exc:
            self.worker_results.put(("calibration_error", exc))
        else:
            self.worker_results.put(("calibration", profile))

    def _save_vickers_calibration(self, profile: dict) -> None:
        error = profile["fit"]["rms_fraction_of_contrast"]
        if error > .15:
            messagebox.showwarning(
                "Vickers calibration",
                f"The fit residual is {error:.0%} of the measured contrast. "
                "Check the selected corners and choose a flat patch on the same material.",
            )
        while True:
            filename = filedialog.asksaveasfilename(
                title="Save new Vickers calibration", initialdir=self.output_directory.get(),
                defaultextension=".json", filetypes=[("Detector calibration", "*.json")],
                confirmoverwrite=False,
            )
            if not filename:
                self.information.config(text="Vickers calibration was not saved.")
                return
            path = Path(filename)
            try:
                with path.open("x", encoding="utf-8") as file:
                    json.dump(profile, file, indent=2)
                    file.write("\n")
                break
            except FileExistsError:
                messagebox.showerror("Vickers calibration", "Choose a new calibration filename.")
            except OSError as exc:
                self.information.config(text="Vickers calibration could not be saved.")
                messagebox.showerror("Vickers calibration", str(exc))
                return
        self._activate_calibration(path)
        self.information.config(
            text=f"Active calibration: {path.name}. Fit RMS is {error:.1%} of measured contrast."
        )

    def toggle_pixel_size_entry(self) -> None:
        state = tk.DISABLED if self.use_tiff_pixel_size.get() else tk.NORMAL
        self.pixel_size_entry.config(state=state)

    def toggle_gaussian_entry(self) -> None:
        state = tk.NORMAL if self.gaussian_enabled.get() else tk.DISABLED
        self.gaussian_entry.config(state=state)

    def toggle_interpolation_options(self) -> None:
        requires_mask = (
            self.flat_reference_bounds is not None or self.calibration_path is not None
            or self._uses_slope_consistency()
        )
        if requires_mask and self.user_mask_preference is None:
            self.user_mask_preference = self.mask_missing.get()
            self.mask_missing.set(True)
        elif not requires_mask and self.user_mask_preference is not None:
            self.mask_missing.set(self.user_mask_preference)
            self.user_mask_preference = None
        self.mask_missing_button.config(state=tk.DISABLED if requires_mask else tk.NORMAL)
        self.z_scale_entry.config(state=tk.DISABLED if self.calibration_path is not None else tk.NORMAL)
        filling = self.interpolate_missing.get()
        masking = self.mask_missing.get()
        self.signal_floor_entry.config(state=tk.NORMAL if filling or masking else tk.DISABLED)
        self.max_gap_area_entry.config(state=tk.NORMAL if filling else tk.DISABLED)
        if masking and self.unmasked_cutoff is None:
            self.unmasked_cutoff = self.cutoff_slider.get()
            self.cutoff_slider.set(0)
            self.cutoff_slider.config(state=tk.DISABLED)
        elif not masking and self.unmasked_cutoff is not None:
            self.cutoff_slider.config(state=tk.NORMAL)
            self.cutoff_slider.set(self.unmasked_cutoff)
            self.unmasked_cutoff = None
        self.toggle_curvature_options()

    def toggle_curvature_options(self) -> None:
        state = tk.NORMAL if self.remove_curvature.get() else tk.DISABLED
        automatic = (
            self.flat_reference_bounds is None and self.calibration_path is None
            and not self._uses_slope_consistency()
        )
        self.automatic_radio.config(
            state=state if automatic else tk.DISABLED,
            text="automatic" if automatic else "automatic (skipped)",
        )
        self.manual_radio.config(state=state)
        self.toggle_manual_curvature_entries()

    def toggle_manual_curvature_entries(self) -> None:
        manual = self.remove_curvature.get() and self.curvature_mode.get() == "manual"
        state = tk.NORMAL if manual else tk.DISABLED
        self.rx_entry.config(state=state)
        self.ry_entry.config(state=state)

    def _pixel_size(self) -> float:
        if self.use_tiff_pixel_size.get():
            return get_pixel_width(self.filepaths[0])
        manual = float(self.pixel_size_entry.get())
        if not np.isfinite(manual) or manual <= 0:
            raise ValueError("Manual pixel size must be positive")
        return manual * 1e-6

    def _interpolation_options(self) -> tuple[bool, float, int]:
        interpolate_missing = self.interpolate_missing.get()
        signal_floor = (
            float(self.signal_floor.get())
            if interpolate_missing or self.mask_missing.get() else DEFAULT_SIGNAL_FLOOR
        )
        max_gap_area = int(self.max_gap_area.get()) if interpolate_missing else DEFAULT_MAX_GAP_AREA
        if not np.isfinite(signal_floor) or max_gap_area < 1:
            raise ValueError("Enter a finite signal floor and a positive maximum gap area")
        return interpolate_missing, signal_floor, max_gap_area

    def _read_parameters(self) -> dict[str, object]:
        if len(self.filepaths) < 3:
            raise ValueError("Select at least three detector images")
        z_scale = float(self.z_scale_entry.get()) if self.calibration_path is None else DEFAULT_Z_SCALE
        pixel_size = self._pixel_size()

        remove_curvature = self.remove_curvature.get()
        curvature_mode = self.curvature_mode.get()
        manual_rx = manual_ry = None
        if remove_curvature and curvature_mode == "manual":
            manual_rx = float(self.rx_entry.get())
            manual_ry = float(self.ry_entry.get())
            if manual_rx == 0 or manual_ry == 0:
                raise ValueError("Manual curvature radii must be nonzero")

        interpolate_missing, signal_floor, max_gap_area = self._interpolation_options()
        consistent = self._uses_slope_consistency()

        return {
            "plot_images_decomposition": self.save_images.get(),
            "gaussian_filter_enabled": self.gaussian_enabled.get(),
            "sigma": self.gaussian_sigma.get() if self.gaussian_enabled.get() else 0.0,
            "remove_curvature": remove_curvature,
            "curvature_mode": curvature_mode,
            "manual_rx": manual_rx,
            "manual_ry": manual_ry,
            "cutoff_frequency": 0.0 if self.mask_missing.get() else self.cutoff_slider.get() / 100.0,
            "save_file_type": self.output_format.get(),
            "time_stamp": self.timestamp_enabled.get(),
            "pixelsize": pixel_size,
            "z_scaling_factor_per_pixel": z_scale,
            "output_dir": Path(self.output_directory.get()),
            "crop_bounds": self.crop_bounds,
            "interpolate_missing": interpolate_missing,
            "signal_floor": signal_floor,
            "max_gap_area": max_gap_area,
            "reference_bounds": self.reference_bounds,
            "mask_missing": self.mask_missing.get(),
            "flat_reference_bounds": self.flat_reference_bounds,
            "remove_average_slope": self.coverage.remove_average_slope.get(),
            "detector_calibration": self.calibration_path,
            "orientation": "consistent" if consistent else "radon",
            "flip_height": consistent and self.flip_height.get(),
        }

    def _set_running(self, running: bool) -> None:
        state = tk.DISABLED if running else tk.NORMAL
        self.upload_button.config(state=state)
        self.reshuffle_button.config(state=state)
        self.crop_button.config(state=state)
        self.run_button.config(state=state)
        self.exit_button.config(state=state)
        self.calibration_button.config(state=state)
        self.vickers_button.config(state=state)
        self.orientation_choice.config(
            state=tk.DISABLED if running or self.calibration_path is not None else "readonly"
        )
        self.flip_height_button.config(
            state=tk.NORMAL if not running and self._uses_slope_consistency() else tk.DISABLED
        )
        self.clear_calibration_button.config(
            state=state if self.calibration_path is not None else tk.DISABLED
        )

    def run(self) -> None:
        try:
            parameters = self._read_parameters()
        except (OSError, ValueError) as exc:
            messagebox.showerror("Invalid parameters", str(exc))
            return
        self._set_running(True)
        self.show_drift_comparison = parameters["flat_reference_bounds"] is not None
        self.drift_path = None
        if str(self.drift_frame) in self.result_tabs.tabs():
            self.result_tabs.hide(self.drift_frame)
        self.information.config(text="Reconstruction is running...")
        self.worker = threading.Thread(
            target=self._run_worker, args=(list(self.filepaths), parameters), daemon=True
        )
        self.worker.start()
        self.root.after(100, self._poll_worker)

    def _run_worker(self, paths: list[Path], parameters: dict[str, object]) -> None:
        try:
            result = construct_surface(paths, **parameters)
        except Exception as exc:  # transferred to the UI thread
            self.worker_results.put(("error", exc))
        else:
            self.worker_results.put(("success", result))

    def _poll_worker(self) -> None:
        try:
            status, payload = self.worker_results.get_nowait()
        except queue.Empty:
            if self.worker is not None and self.worker.is_alive():
                self.root.after(100, self._poll_worker)
            return

        self._set_running(False)
        if status == "calibration_error":
            self.information.config(text="Vickers calibration failed.")
            messagebox.showerror("Vickers calibration", str(payload))
            return
        if status == "calibration":
            self._save_vickers_calibration(payload)
            return
        if status == "error":
            self.information.config(text="Reconstruction failed.")
            messagebox.showerror("Reconstruction failed", str(payload))
            return

        image_name, _, _, z, warning = payload
        self.result_tabs.select(self.result_frame)
        self.root.update_idletasks()
        self.display_reconstruction(image_name)
        if self.show_drift_comparison:
            result_path = Path(image_name)
            comparison = result_path.with_name(
                result_path.name.replace("Surface_FFT", "Surface_Drift_comparison", 1)
            )
            if comparison.is_file():
                self.drift_path = comparison
                self.result_tabs.add(self.drift_frame, text="Drift comparison")
        output = Path(image_name).parent
        retained = np.isfinite(z).mean()
        status = "Reconstruction finished."
        if retained < 1:
            status = f"Partial reconstruction. {retained:.1%} of the crop reconstructed."
        self.information.config(text=f"{status} Output: {output}")
        if warning:
            messagebox.showwarning("Reconstruction warning", warning)


def main() -> None:
    """Launch the desktop application."""
    header()
    root = tk.Tk()
    SEMto3Dinterface(root)
    root.mainloop()


if __name__ == "__main__":
    main()
