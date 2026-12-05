"""Calibrate -> Start calibration from model (model_calibration,
model_calibration_window): the velocity axis from a raw spectrum with the
table's model as its reference -- on the alpha-Fe spectra of the calibration
tests, whose drives are known (tests/data/generate_cal_fixtures.py,
test_calibration.py). The agreement with the alpha-Fe calibration on the real
SMS recording is in test_calibration.py, beside the run it compares with.
Ported from SYNCisot's tests_isot/test_isot_calibration.py (branch syncisot)."""
import os

import numpy as np
import pytest

import syncmoss.model_calibration as mc
from syncmoss import model_calibration_window as mcw
from syncmoss.constants import ALPHA_FE_FIELD, NAT_WIDTH, number_of_baseline_parameters as NB

from conftest import SerialPool

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
# 512 channels; the drive 6.5 mm/s around -0.12 mm/s, its maximum half a
# channel after the start of the recording
SINUS = os.path.join(DATA, 'synthetic_alpha_fe_cms_sinus.mca')
SINUS_AMPLITUDE, SINUS_CENTRE = 6.5, -0.12
# 256 channels; two ramps of 12/128 mm/s per channel from +6 mm/s
LINEAR = os.path.join(DATA, 'synthetic_alpha_fe_cms_linear.mca')
LINEAR_STEP = 12.0 / 128
# A range 8 % off the truth: what the fitted start (model_calibration, step 3)
# takes every time (SYNCisot measured 15-17 % only sometimes)
OFF = 0.08

# The Sextet's columns (parameters_table): T, delta, H, L, G, A
T, DELTA, H, L, G, A = 0, 1, 3, 4, 5, 8
SEXTET = 14
# The CMS source as resolve_instrumental_for_file gives it: G, MulCo, no smearing
CMS = {'Met': mc.CMS, 'INS': 0.097, 'x0': 0.0, 'MulCo': 0.28, 'dtheta': 0.0, 'r_ratio': 0.0}
JN = 32


def alpha_fe_inputs():
    """An alpha-Fe Sextet as a calibration takes the table's model: delta,
    epsilon and H fixed, Ns, T and L free; no links. T near the fixtures'
    depths (their outer lines 33 % deep)."""
    sextet = np.zeros(SEXTET)
    sextet[[T, H, L, 13]] = 3.0, ALPHA_FE_FIELD, NAT_WIDTH, 3.0          # 13: I1/I3
    p = np.concatenate(([20000.0], np.zeros(NB - 1), sextet))
    free = {0, NB + T, NB + L}
    bounds = np.array([[-np.inf] * p.size, [np.inf] * p.size])
    bounds[0][NB + T] = 0.0
    bounds[0][NB + L] = NAT_WIDTH
    return {'model': ['Sextet'], 'p': p, 'con1': [], 'con2': [], 'con3': [], 'Distri': [], 'Cor': [],
            'Expr': [], 'NExpr': [], 'DistriN': [], 'Recon': [], 'ReconN': [], 'bounds': bounds,
            'fix': np.array([i for i in range(p.size) if i not in free], dtype=int)}


def alpha_fe_reference(instrument=None, channel_average=False, jn=JN):
    return mc.Reference(alpha_fe_inputs(), dict(instrument or CMS), jn, SerialPool(), 0.98,
                        channel_average=channel_average)


# ---------------------------------------------------------------------------
# The drive and the range
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('waveform', [mc.SINE, mc.TRIANGLE])
@pytest.mark.parametrize('vel_start', [0, 1])
def test_the_start_drive_spans_the_given_range(waveform, vel_start):
    n_ch, low, high = 512, -4.0, 6.0
    drive = mc.start_drive(waveform, n_ch, 0, (low, high), vel_start)
    assert mc.amplitude_of(waveform, drive, n_ch) == pytest.approx(5.0 if vel_start else -5.0, rel=1e-12)
    assert mc.centre_of(waveform, drive, n_ch) == pytest.approx(1.0, rel=1e-12)
    v = mc.drive_curve(waveform, n_ch)(np.arange(n_ch, dtype=float), drive)
    assert (v[0] > 1.0) == (vel_start == 1)       # up-down starts at the maximum
    assert low * (1 + 1e-12) <= np.min(v) and np.max(v) <= high * (1 + 1e-12)


@pytest.mark.parametrize('waveform', [mc.SINE, mc.TRIANGLE])
def test_a_drive_is_its_amplitude_and_centre(waveform):
    n_ch, phase = 512, 6
    drive = mc.drive_from(waveform, n_ch, phase, -4.3, 0.7)
    assert mc.amplitude_of(waveform, drive, n_ch) == pytest.approx(-4.3, rel=1e-12)
    assert mc.centre_of(waveform, drive, n_ch) == pytest.approx(0.7, rel=1e-12)
    # the phase is the given one, as Calibration's coarse search sets it
    if waveform == mc.SINE:
        assert drive[1] == pytest.approx(np.pi / n_ch * phase)
    else:
        assert drive[0] - drive[1] == pytest.approx(drive[2] * phase / 2, rel=1e-12)


@pytest.mark.parametrize('text, expected', [('6', (-6.0, 6.0)), ('-6', (-6.0, 6.0)), ('-5 6.3', (-5.0, 6.3)),
                                            ('6.3, -5', (-5.0, 6.3)), ('0', None), ('2 2', None),
                                            ('1 2 3', None), ('x', None), ('', None)])
def test_the_range_is_r_or_from_to(text, expected):
    assert mcw.parse_range(text) == expected
    if expected is not None:
        assert mcw.parse_range(mcw.range_text(expected)) == expected


def test_a_reference_needs_two_resolved_lines():
    reference = alpha_fe_reference()
    p = np.array(reference.inputs['p'])
    assert mc.refusal(reference, p) is None
    # alpha-Fe's six lines, SYNCmoss's outer pair at +-5.3123 mm/s
    positions = reference.line_positions(p)
    assert len(positions) == 6 and positions[-1] == pytest.approx(5.3123, abs=1e-4)
    singlet = p.copy()
    singlet[NB + H] = 0.0                          # every line at delta
    assert 'two resolved lines' in mc.refusal(reference, singlet)
    reference.inputs = dict(reference.inputs, model=['Sextet', 'Nbaseline', 'Sextet'])
    assert 'Nbaseline' in mc.refusal(reference, p)


def test_a_distributed_component_gives_its_lines():
    """A Distr below a component leaves the plot no markers for it; the
    reference's lines are the component's at its own values."""
    reference = alpha_fe_reference()
    # the Distr row: the parameter it spreads (H), from, to, points, its text's slot
    p = np.concatenate((reference.inputs['p'], [NB + H, 32.0, 34.0, 5, 0.0]))
    reference.inputs = dict(reference.inputs, model=['Sextet', 'Distr'], Distri=['1'], p=p)
    assert len(reference.line_positions(p)) == 6


# ---------------------------------------------------------------------------
# The calibration: the synthetic drives from ranges 8 % off
# ---------------------------------------------------------------------------
_SINUS_GROUP = pytest.mark.xdist_group("model_calibration_sinus")


@pytest.fixture(scope='module')
def sinus_result():
    counts = mc.raw_counts(SINUS)
    R = SINUS_AMPLITUDE * (1 - OFF)
    return counts, mc.calibrate(counts, alpha_fe_reference(), mc.SINE, (-R, R), 1)


@_SINUS_GROUP
def test_a_sine_drive_is_recovered(sinus_result):
    counts, result = sinus_result
    n_ch = counts.size
    assert mc.amplitude_of(mc.SINE, result['drive'], n_ch) == pytest.approx(SINUS_AMPLITUDE, abs=0.005)
    assert mc.centre_of(mc.SINE, result['drive'], n_ch) == pytest.approx(SINUS_CENTRE, abs=0.005)
    assert result['deviance'] < 1.5          # Lorentzian lines against the model's: near 1


@_SINUS_GROUP
def test_the_calibration_is_written_as_calibration_dat(sinus_result, tmp_path):
    counts, result = sinus_result
    (v, data, fit), fold_offset = mc.fold_and_write(counts, result, str(tmp_path))
    channel = 2 * np.pi * SINUS_AMPLITUDE / counts.size        # the fastest channel's span
    assert v.min() == pytest.approx(SINUS_CENTRE - SINUS_AMPLITUDE, abs=channel)
    assert v.max() == pytest.approx(SINUS_CENTRE + SINUS_AMPLITUDE, abs=channel)
    assert data.sum() == pytest.approx(counts.sum(), rel=0.01)
    assert 0 <= fold_offset <= 0.5
    with open(tmp_path / 'Calibration.dat') as f:
        header = f.readline().split()
        rows = np.array([line.split() for line in f if line.strip()], dtype=float)
    assert header[:2] == ['#', 'sin'] and float(header[-1]) == pytest.approx(fold_offset)
    assert rows[:, 0] == pytest.approx(v) and rows[:, 1] == pytest.approx(data)


@_SINUS_GROUP
def test_an_sms_axis_takes_the_instrumental_function_s_first_moment(sinus_result, tmp_path):
    """Calibration.py's gauge (model_calibration's notes): the folded axis
    moves by the SMS function's first moment; a CMS one by nothing -- its line
    is centred by construction."""
    INS = np.array([0.2, 0.05, 0.8, 0.1, -0.02, 0.6])
    sms = alpha_fe_reference({'Met': mc.SMS, 'INS': INS, 'x0': 0.0, 'MulCo': 2.0})
    assert sms.instrumental_shift() == pytest.approx(0.05 * 0.8 ** 2 - 0.02 * 0.6 ** 2)
    assert alpha_fe_reference().instrumental_shift() == 0.0
    counts, result = sinus_result
    for name in ('a', 'b'):                        # fold_and_write writes Calibration.dat into each
        (tmp_path / name).mkdir()
    (plain, _d, _f), _o = mc.fold_and_write(counts, result, str(tmp_path / 'a'))
    (moved, _d, _f), _o = mc.fold_and_write(counts, result, str(tmp_path / 'b'), shift=0.25)
    assert moved == pytest.approx(plain + 0.25, abs=1e-12)


def test_a_triangle_drive_is_recovered():
    counts = mc.raw_counts(LINEAR)
    R = 6.0 * (1 + OFF)
    result = mc.calibrate(counts, alpha_fe_reference(), mc.TRIANGLE, (-R, R), 1)
    assert result['drive'][2] == pytest.approx(LINEAR_STEP, rel=1e-3)
    assert mc.amplitude_of(mc.TRIANGLE, result['drive'], counts.size) == pytest.approx(6.0, abs=0.02)
    assert mc.centre_of(mc.TRIANGLE, result['drive'], counts.size) == pytest.approx(0.0, abs=0.02)


@pytest.mark.slow
def test_an_off_centre_range_is_found():
    """-6 to 7 mm/s: its centre 0.62 mm/s from the drive's."""
    counts = mc.raw_counts(SINUS)
    result = mc.calibrate(counts, alpha_fe_reference(), mc.SINE, (-6.0, 7.0), 1)
    assert mc.amplitude_of(mc.SINE, result['drive'], counts.size) == pytest.approx(SINUS_AMPLITUDE, abs=0.005)
    assert mc.centre_of(mc.SINE, result['drive'], counts.size) == pytest.approx(SINUS_CENTRE, abs=0.005)


# ---------------------------------------------------------------------------
# The channel average
# ---------------------------------------------------------------------------
def test_a_raw_channel_is_one_visit_of_its_own_width():
    """With the window's channel average every raw channel is averaged over
    one box, as wide as the drive fitted to the axis makes it
    (Calibration._raw_drive, models.channel_widths) -- the counts of the model
    with that source, against the boxes taken by hand: the mean of the plain
    model over each channel's velocities. Both carry TI's integration error
    (at most 8e-5 of Ns at JN 128, measured with 256 velocities per box); the
    averaging moves the counts by 45 % of the deepest dip on these wide
    channels."""
    import syncmoss.Calibration as cal
    import syncmoss.models as m5
    n_ch, oversample, jn = 64, 256, 128
    drive = mc.start_drive(mc.SINE, n_ch, 2, (-6.0, 6.0), 1)
    v = mc.drive_curve(mc.SINE, n_ch)(np.arange(n_ch, dtype=float), drive)
    reference = alpha_fe_reference(channel_average=True, jn=jn)
    p = reference.inputs['p']
    averaged = reference.counts(v, p, reference.source(v))
    plain = alpha_fe_reference(jn=jn)
    widths = m5.channel_widths(v, cal._raw_drive(v))
    assert np.max(widths) > 0 and np.min(widths) < np.max(widths)      # a sine: narrower at the turns
    # each channel's box of velocities, centred on its point, swept evenly
    offsets = (np.arange(oversample) + 0.5) / oversample - 0.5
    boxes = (v[:, None] + widths[:, None] * offsets).ravel()
    by_hand = plain.counts(boxes, p, plain.source(boxes)).reshape(n_ch, oversample).mean(axis=1)
    point = plain.counts(v, p, plain.source(v))
    assert np.max(np.abs(averaged - point)) > 0.1 * (p[0] - np.min(point))     # it does average
    assert np.max(np.abs(averaged - by_hand)) < 2e-4 * p[0]                     # TI's integration error


@pytest.mark.slow
def test_the_sweep_is_averaged_over_its_channels():
    """With the window's channel average (the synthetic sine recording was
    averaged over 16 positions in every channel) the drive comes back as
    well. Slow: the averaged source is prepared anew for every drive the
    final fit tries."""
    counts = mc.raw_counts(SINUS)
    R = SINUS_AMPLITUDE * (1 - OFF)
    averaged = mc.calibrate(counts, alpha_fe_reference(channel_average=True), mc.SINE, (-R, R), 1)
    n_ch = counts.size
    assert mc.amplitude_of(mc.SINE, averaged['drive'], n_ch) == pytest.approx(SINUS_AMPLITUDE, abs=0.005)
    assert mc.centre_of(mc.SINE, averaged['drive'], n_ch) == pytest.approx(SINUS_CENTRE, abs=0.005)
    assert averaged['deviance'] < 1.5


# ---------------------------------------------------------------------------
# The window: the refusals, Preview, then Calibrate (the menu entry:
# test_calibrate_menu.py)
# ---------------------------------------------------------------------------
def _value_input(pt, row, col):
    return pt.row_widgets[row].layout().itemAt(col + 1).widget().layout().itemAt(1).widget()


def _fix_box(pt, row, col):
    return pt.row_widgets[row].layout().itemAt(col + 1).widget().layout().itemAt(0).layout().itemAt(1).widget()


def _alpha_fe_table(app):
    """The table holding alpha-Fe as alpha_fe_inputs: CMS with the source G
    0.097 and no smearing, a Sextet with Ns, T and L free."""
    app.MS_fit.setChecked(True)
    app.on_ms_sms_changed(app.MS_fit)
    app.GCMS_input.setText("0.097")
    app.dtheta_input.setText("0")
    app.jn0_input.setText(str(JN))
    app.pool = SerialPool()
    pt = app.params_table
    pt.select_model(1, 'Sextet')
    for col, value in ((T, 8.0), (H, ALPHA_FE_FIELD), (L, NAT_WIDTH), (G, 0.0)):
        _value_input(pt, 1, col).setText(str(value))
    for col in range(SEXTET):
        _fix_box(pt, 1, col).setChecked(col not in (T, L))


@pytest.mark.gui
def test_what_cannot_be_calibrated_is_refused(physics_app):
    app = physics_app
    _alpha_fe_table(app)
    app.process_path.setPlainText(repr([app.calibration_path]))           # a .dat
    assert mcw.calibration_request(app) is None
    assert "raw spectrum" in app.log.toPlainText()
    app.process_path.setPlainText(repr([SINUS]))
    _value_input(app.params_table, 1, H).setText("0")                    # one line
    assert mcw.calibration_request(app) is None
    assert "two resolved lines" in app.log.toPlainText()


@pytest.mark.gui
def test_preview_then_calibrate_in_the_window(physics_app, qapp):
    app = physics_app
    _alpha_fe_table(app)
    app.process_path.setPlainText(repr([SINUS]))
    request = mcw.calibration_request(app)
    assert request is not None

    # the direction starts from the window's
    app.velocity_direction = False
    dialog = mcw.CalibrationDialog(app, request)
    assert dialog.down_up.isChecked()
    dialog.range_input.setText('6')
    dialog.up_down.setChecked(True)
    assert dialog.settings() == (mc.SINE, (-6.0, 6.0), 1)
    dialog.preview()
    model_line = [line for line in app.figure.axes[0].get_lines() if line.get_label() == 'Model']
    assert len(model_line) == 1 and len(model_line[0].get_xdata()) == 512
    dialog.deleteLater()

    mcw.start_calibration(app, request, *dialog.settings())
    assert app.velocity_direction is True and "up-down" in app.cal_cho_title.text()   # the window's button
    app.model_calibration_thread.wait()
    qapp.processEvents()
    assert not app.inprogress and app.cal_btn.isEnabled()
    assert "Calibration from model completed" in app.log.toPlainText()
    # written where Start calibration writes, and taken
    written = os.path.join(app.params_dir, 'Calibration.dat')
    assert app.calibration_path == written and os.path.isfile(written)
    v = np.loadtxt(written, comments='#')[:, 0]
    assert v.max() == pytest.approx(SINUS_CENTRE + SINUS_AMPLITUDE, abs=2 * np.pi * SINUS_AMPLITUDE / 512)
    # the next dialog starts from this one's range and waveform
    again = mcw.CalibrationDialog(app, request)
    assert again.range_input.text() == '6' and again.sine.isChecked()
    again.deleteLater()
