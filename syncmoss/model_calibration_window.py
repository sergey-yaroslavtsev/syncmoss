# -*- coding: utf-8 -*-
"""
model_calibration_window.py -- Calibrate -> "Start calibration from model" in
the window (model_calibration does the calculation): the raw spectrum of the
path box against the table's model. The dialog takes the velocity range, the
waveform and the sweep direction; its Preview draws the model on that axis;
Calibrate runs the fit in a thread and writes Calibration.dat into the
parameters folder, as "Start calibration" does (PhysicsApp.take_calibration).
"""
import os
import traceback

import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (QButtonGroup, QDialog, QFormLayout, QHBoxLayout, QLineEdit,
                               QPushButton, QRadioButton, QVBoxLayout)

from syncmoss import model_calibration as mc
from syncmoss.fitting_io import read_fit_inputs
from syncmoss.instrumental_io import channel_average, resolve_instrumental_for_file
from syncmoss.models import FitInterrupted
from syncmoss.spectrum_plotter import _style_axis, _tc

# What the window is busy with meanwhile (PhysicsApp.busy_with)
BUSY_WITH = 'Calibration from model'


def open_model_calibration(app):
    """Calibrate -> Start calibration from model: the dialog, then the
    calibration in a thread (start_calibration)."""
    if app._reject_if_busy(BUSY_WITH):
        return
    request = calibration_request(app)
    if request is None:
        return
    dialog = CalibrationDialog(app, request)
    try:
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        settings = dialog.settings()
    finally:
        dialog.deleteLater()
    start_calibration(app, request, *settings)


def calibration_request(app):
    """``(path, counts, reference)`` of a calibration -- None after saying why
    there is none: the first spectrum of the path box, read raw; the table's
    model with the window's instrumental function (CMS/SMS), JN, pool, SMS
    polarization and channel average."""
    paths = [] if app.parse_model_only_request()[0] else app.parse_process_path()
    if not paths:
        app.set_status("Calibration: give the raw spectrum of the reference in the path box", "orange")
        return None
    path = os.path.abspath(paths[0])
    try:
        counts = mc.raw_counts(path)
    except Exception as exc:
        app.set_status(f"Calibration needs a raw spectrum (.mca, .cmca, .ws5, .w98, .moe, .m1, .mcs): {exc}",
                       "orange")
        return None
    if not (app.initialize_parameters() and app.check_user_expressions("Calibration")
            and app.check_values_within_bounds("Calibration")):
        return None
    inputs = read_fit_inputs(app)
    instrument = resolve_instrumental_for_file(app, None, use_dat_metadata=False)
    reference = mc.Reference(inputs, instrument, int(app.jn0_input.text()), app.pool, float(app.SMS_pol),
                             channel_average=channel_average(app))
    refused = mc.refusal(reference, np.asarray(inputs['p'], dtype=float))
    if refused:
        app.set_status(f"Calibration was not started — {refused}.", "red")
        return None
    return path, counts, reference


def _single_preview(request):
    """CalibrationDialog's preview of a calibration request: ``(channels,
    counts, model)`` on the drive the settings give (model_calibration.preview)."""
    _path, counts, reference = request

    def preview_of(waveform, velocity_range, vel_start):
        channels, _velocity, model = mc.preview(counts, reference, waveform, velocity_range, vel_start)
        return channels, counts, model
    return preview_of


class CalibrationDialog(QDialog):
    """The settings of a calibration from the model: the velocity range, the
    waveform and the sweep direction (the window's, to start with); Preview
    draws the model on the axis they give -- *preview_of(waveform, range,
    vel_start)*'s ``(channels, counts, model)``, a calibration request's by
    default."""

    def __init__(self, app, request, title="Calibrate from model", preview_of=None):
        super().__init__(app)
        self.app = app
        self.request = request
        self.preview_of = preview_of or _single_preview(request)
        self.setWindowTitle(title)
        last = getattr(app, 'model_calibration_settings', None) or {}

        self.range_input = QLineEdit(range_text(last['range']) if 'range' in last else "", self)
        self.range_input.setToolTip("R for -R..R, or 'from to'. Approximate: the fit finds it.")

        self.sine = QRadioButton("Sine", self)
        self.triangle = QRadioButton("Triangle", self)
        (self.triangle if last.get('waveform') == mc.TRIANGLE else self.sine).setChecked(True)
        waveform = QButtonGroup(self)
        for button in (self.sine, self.triangle):
            waveform.addButton(button)
        self.up_down = QRadioButton("up-down", self)
        self.down_up = QRadioButton("down-up", self)
        (self.up_down if app.velocity_direction else self.down_up).setChecked(True)
        direction = QButtonGroup(self)
        for button in (self.up_down, self.down_up):
            direction.addButton(button)

        form = QFormLayout()
        form.addRow("Velocity range, mm/s", self.range_input)
        form.addRow("Waveform", _row(self.sine, self.triangle))
        form.addRow("Direction", _row(self.up_down, self.down_up))
        preview = QPushButton("Preview", self)
        preview.clicked.connect(self.preview)
        start = QPushButton("Calibrate", self)
        start.setDefault(True)
        start.clicked.connect(self.start)
        cancel = QPushButton("Cancel", self)
        cancel.clicked.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addLayout(_row(preview, start, cancel))

    def settings(self):
        """``(waveform, velocity range, vel_start)``: the range ``(lowest,
        highest)`` (parse_range), None when the field is not one."""
        waveform = mc.TRIANGLE if self.triangle.isChecked() else mc.SINE
        return waveform, parse_range(self.range_input.text()), int(self.up_down.isChecked())

    def _valid(self):
        waveform, velocity_range, vel_start = self.settings()
        if velocity_range is None:
            self.app.set_status("Give the velocity range, mm/s: R for -R..R, or 'from to'", "orange")
            return None
        return waveform, velocity_range, vel_start

    def preview(self):
        """The raw counts and the model on the axis the settings give."""
        valid = self._valid()
        if valid is None:
            return
        waveform, velocity_range, vel_start = valid
        try:
            channels, counts, model = self.preview_of(waveform, velocity_range, vel_start)
        except Exception as exc:
            traceback.print_exc()
            self.app.set_status(f"Preview failed: {exc}", "red")
            return
        plot_calibration_preview(self.app, channels, counts, model,
                                 f"Preview: {velocity_range[0]:g} to {velocity_range[1]:g} mm/s, "
                                 f"{mc.WAVEFORM_NAMES[waveform]}, {'up-down' if vel_start else 'down-up'}")

    def start(self):
        if self._valid() is not None:
            self.accept()


def parse_range(text):
    """The velocity range a calibration is given, ``(lowest, highest)`` mm/s:
    one number R, -R to R; two, from one to the other (either order). None
    for anything else, or a range of no width."""
    try:
        values = [float(part) for part in text.replace(',', ' ').split()]
    except ValueError:
        return None
    if len(values) == 1:
        values = [-abs(values[0]), abs(values[0])]
    if len(values) != 2 or not max(values) > min(values):
        return None
    return min(values), max(values)


def range_text(velocity_range):
    """parse_range's text of a range: R when it is -R to R."""
    low, high = velocity_range
    return f"{high:g}" if low == -high else f"{low:g} {high:g}"


def _row(*widgets):
    layout = QHBoxLayout()
    for widget in widgets:
        layout.addWidget(widget)
    return layout


def plot_calibration_preview(app, channels, counts, model, title):
    """The raw counts and the model, channel by channel, on the main plot."""
    tc = _tc(app._theme)
    figure = app.figure
    figure.clear()
    figure.patch.set_facecolor(tc['figure_facecolor'])
    ax = figure.add_subplot(111)
    ax.grid(color=tc['gridcolor'], linestyle=(0, (1, 10)), linewidth=1)
    ax.plot(channels, counts, linestyle='None', marker='x', color='m', label='Counts')
    ax.plot(channels, model, color='r', label='Model')
    ax.set_xlim(channels[0], channels[-1])
    ax.set_xlabel('Channel', color=tc['axes_text_color'])
    ax.set_ylabel('Counts', color=tc['axes_text_color'])
    ax.set_title(title, color=tc['axes_text_color'], fontsize='small')
    _style_axis(ax, tc)
    figure.tight_layout()
    app.canvas.draw()
    app.toolbar.push_current()


class ModelCalibrationThread(QThread):
    """The calibration (model_calibration.calibrate, fold_and_write) out of the
    window's thread. Its signals are 'done' and 'failed', not 'finished': a
    custom signal of that name shadows QThread.finished."""
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, counts, reference, waveform, velocity_range, vel_start, out_dir, cancel):
        super().__init__()
        self.counts = counts
        self.reference = reference
        self.waveform = waveform
        self.velocity_range = velocity_range
        self.vel_start = vel_start
        self.out_dir = out_dir
        self.cancel = cancel

    def run(self):
        try:
            result = mc.calibrate(self.counts, self.reference, self.waveform, self.velocity_range,
                                  self.vel_start, cancel=self.cancel)
            shift = self.reference.instrumental_shift()
            folded, fold_offset = mc.fold_and_write(self.counts, result, self.out_dir, shift=shift)
            self.done.emit(dict(result, folded=folded, fold_offset=fold_offset, shift=shift,
                                sms=int(self.reference.instrument['Met']) == mc.SMS))
        except FitInterrupted as exc:
            self.failed.emit(str(exc) or "Interrupted")
        except Exception as exc:
            traceback.print_exc()
            self.failed.emit(str(exc))


def start_calibration(app, request, waveform, velocity_range, vel_start):
    """Run the calibration of *request* (calibration_request) in a thread. The
    dialog's settings are kept for the next one, its direction as the
    window's (the velocity button)."""
    _path, counts, reference = request
    app.model_calibration_settings = {'range': velocity_range, 'waveform': waveform}
    app.velocity_direction = bool(vel_start)
    app.update_velocity_label()
    app.inprogress = True
    app.busy_with = BUSY_WITH
    app.cal_btn.setEnabled(False)
    app.set_status("Calibration from model in progress...", "blue")
    thread = ModelCalibrationThread(counts, reference, waveform, velocity_range, vel_start,
                                    app.params_dir, app.fit_cancel)
    thread.done.connect(lambda result: calibration_done(app, result))
    thread.failed.connect(lambda message: calibration_failed(app, message))
    app.model_calibration_thread = thread
    app._start_calculation(thread)


def calibration_done(app, result):
    """Draw the folded calibration and take Calibration.dat, as after "Start
    calibration" (PhysicsApp.take_calibration: after an SMS one the
    instrumental function moves by the first moment the axis took)."""
    try:
        velocity, counts, fit = result['folded']
        moved = app.take_calibration(velocity, counts, fit, sms=result['sms'])
        n_ch = len(result['velocity'])
        waveform = result['waveform']
        note = f"; instrumental function re-centred by {moved:+.4f} mm/s" if moved else ""
        app.set_status(f"Calibration from model completed: {mc.WAVEFORM_NAMES[waveform]}, amplitude "
                       f"{abs(mc.amplitude_of(waveform, result['drive'], n_ch)):.4f} mm/s around "
                       f"{mc.centre_of(waveform, result['drive'], n_ch):+.4f} mm/s, "
                       f"D = {result['deviance']:.3f}{note}", "green")
    except Exception as exc:
        traceback.print_exc()
        app.set_status(f"Error processing calibration results: {exc}", "red")
    finally:
        app._calculation_ended()
        app.cal_btn.setEnabled(True)


def calibration_failed(app, message):
    app.set_status(f"Calibration error: {message}", "red")
    app._calculation_ended()
    app.cal_btn.setEnabled(True)
