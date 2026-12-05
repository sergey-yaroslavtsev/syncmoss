"""End-to-end regression test for the velocity calibration.

``Calibration.Calibration`` builds the alpha-Fe model parameter arrays BY HAND and
indexes them with hardcoded integer offsets. When the scalar ("thin") and
polarized ("thick") models were merged, the Sextet grew from 11 to 13 parameters
(theta_k, phi_h inserted; asymmetry -> texture A) and the Doublet from 7 to 9, so
every one of those offsets shifted. These tests fit real and synthetic alpha-Fe
spectra end-to-end and check the recovered velocity scale, guarding those offsets.

* SMS (synchrotron, ``VVV == 3``, sinusoidal drive): fitted against the real
  ``alpha_fe_sms_000.mca`` for both velocity directions (``Vel_start`` 0 and 1),
  compared to committed golden results captured from the working calibration,
  with the impurity sextet and the Be doublet in its final fit; and once with
  the default final fit (no impurity sextet).
* CMS (conventional source, ``VVV == 1``, linear/triangular drive): fitted
  against a synthetic linear-step alpha-Fe spectrum (``synthetic_alpha_fe_cms_linear.mca``,
  drive amplitude +/-6 mm/s). CMS uses a single Gaussian instrumental width
  (``GCMS``) rather than the multi-line SMS ``INS`` array.
* CMS with a sinusoidal drive: a synthetic spectrum
  (``synthetic_alpha_fe_cms_sinus.mca``, amplitude 6.5 mm/s, source shift
  -0.12 mm/s, recording half a channel out of phase). Only this path builds the
  final CMS model from the refined count rates and applies the global intensity
  scale, so it guards the fit curve returned to the GUI.

Heavy: each case spawns a (single-process) multiprocessing pool and runs the full
fit, so the module is marked ``slow``.
"""
import json
import os
import shutil

import numpy as np
import pytest

from conftest import FROZEN_PARAMETERS

pytestmark = pytest.mark.slow

# Each module fixture below runs whole calibrations (20-70 s). In a parallel run
# (--dist loadgroup) the tests sharing one go to the same worker, so it runs
# once instead of once per worker that gets one of them.
_SMS_GROUP = pytest.mark.xdist_group("calibration_sms")
_SMS_DEFAULT_GROUP = pytest.mark.xdist_group("calibration_sms_default")
_CMS_GROUP = pytest.mark.xdist_group("calibration_cms")
_CMS_SINUS_GROUP = pytest.mark.xdist_group("calibration_cms_sinus")

_HERE = os.path.dirname(os.path.abspath(__file__))
# Be.txt and KB.txt are read as shipped (the beamline's current presets); the
# instrumental function is the tests' frozen one -- the shipped INS files are
# the user's working state and change with every instrumental-function search
_SRC_PARAMS = os.path.abspath(os.path.join(_HERE, "..", "syncmoss", "parameters"))
_SMS_MCA = os.path.join(_HERE, "data", "alpha_fe_sms_000.mca")
_CMS_MCA = os.path.join(_HERE, "data", "synthetic_alpha_fe_cms_linear.mca")
_CMS_SINUS_MCA = os.path.join(_HERE, "data", "synthetic_alpha_fe_cms_sinus.mca")
_GOLDEN = os.path.join(_HERE, "data", "calibration_000_golden.json")
# What the golden results' final fit held besides alpha-Fe: the impurity sextet
# and the Be doublet (the SMS default until 2026-10-29)
_GOLDEN_IMPURITIES = (True, 'Be')


def _run_calibration(mca, vel_start, vvv, jn=32, return_drive=False, impurities=None):
    """Run a full calibration on ``mca`` in a throw-away params dir.

    ``dir_path`` is a copy of the parameters folder so the fit writes its
    ``Calibration.dat`` there and never mutates the tracked data files.
    With ``return_drive`` the drive waveform the calibration chose (``'sin'``
    or ``'lin'``, from the ``Calibration.dat`` header) is returned as a fourth
    value. ``impurities``: Calibration's (None: the defaults).
    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("MPLBACKEND", "Agg")
    for required in ("INSint.txt", "INSexp.txt"):
        if not os.path.exists(os.path.join(FROZEN_PARAMETERS, required)):
            pytest.skip(f"instrumental parameter file missing: {required}")

    import multiprocessing as mp
    import tempfile
    from syncmoss.Calibration import Calibration

    work = tempfile.mkdtemp()
    for fn in ("Be.txt", "KB.txt"):
        src = os.path.join(_SRC_PARAMS, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(work, fn))
    MulCo, x0 = np.genfromtxt(os.path.join(FROZEN_PARAMETERS, "INSint.txt"), delimiter=" ")
    INS = np.genfromtxt(os.path.join(FROZEN_PARAMETERS, "INSexp.txt"), delimiter=" ")
    try:
        from syncmoss.instrumental_io import read_gcms_file
        GCMS = read_gcms_file(FROZEN_PARAMETERS)[0]    # "G" or "G Δθ"
    except Exception:
        GCMS = 0.1

    pool = mp.Pool(processes=1)
    try:
        A, B, C = Calibration(work, mca, pool, vvv, INS, jn, x0, MulCo, Vel_start=vel_start, GCMS=GCMS,
                              impurities=impurities)
        with open(os.path.join(work, "Calibration.dat")) as f:
            drive = f.readline().split()[1]
    finally:
        pool.close()
        pool.join()
        shutil.rmtree(work, ignore_errors=True)
    result = (np.asarray(A, dtype=float), np.asarray(B, dtype=float),
              np.asarray(C, dtype=float))
    return result + (drive,) if return_drive else result


@pytest.fixture(scope="module")
def sms_results():
    """Run the SMS calibration on the real alpha-Fe spectrum for both
    directions, with the golden results' final fit."""
    if not os.path.exists(_SMS_MCA):
        pytest.skip("SMS calibration fixture missing")
    return {vs: _run_calibration(_SMS_MCA, vs, vvv=3, impurities=_GOLDEN_IMPURITIES) for vs in (0, 1)}


@pytest.fixture(scope="module")
def golden():
    with open(_GOLDEN) as f:
        return json.load(f)


@_SMS_GROUP
@pytest.mark.parametrize("vel_start", [0, 1])
def test_sms_velocity_axis_is_finite(sms_results, vel_start):
    v = sms_results[vel_start][0]
    assert v.size == 512
    assert np.all(np.isfinite(v))


@_SMS_GROUP
@pytest.mark.parametrize("vel_start", [0, 1])
def test_sms_folded_spectrum_and_fit(sms_results, vel_start):
    """The folded data (B) and folded fit (C) must be consistent: same length
    as the velocity axis, finite, and the fit must actually describe the data
    (the committed reference runs deviate by <4.5% of the peak counts)."""
    v, data, fit = sms_results[vel_start]
    assert data.size == v.size and fit.size == v.size
    assert np.all(np.isfinite(data)) and np.all(np.isfinite(fit))
    assert float(np.max(np.abs(data - fit))) < 0.10 * float(np.max(data))


@_SMS_GROUP
@pytest.mark.parametrize("vel_start", [0, 1])
def test_sms_matches_golden(sms_results, golden, vel_start):
    """The recovered velocity axis must reproduce the committed calibration.

    A wrong Sextet/Doublet parameter offset would shift the fitted line positions
    by >0.5 mm/s, so the tight span/endpoint tolerance guards those offsets.
    """
    v = sms_results[vel_start][0]
    ref = golden[str(vel_start)]
    assert v.size == ref["n"]
    assert float(v.max() - v.min()) == pytest.approx(ref["v_span"], abs=0.05)
    assert float(v.min()) == pytest.approx(ref["v_min"], abs=0.05)
    assert float(v.max()) == pytest.approx(ref["v_max"], abs=0.05)
    # alpha-Fe outermost lines are at +/-5.31 mm/s -> the axis must cover them.
    assert v.min() < -4.5 and v.max() > 4.5


@_SMS_GROUP
def test_the_model_calibration_gives_the_alpha_fe_axis(sms_results, tmp_path):
    """Start calibration from model with the model this calibration's final
    fit holds -- alpha-Fe (its T and texture A free), the impurity sextet (its
    T free), the Be doublet -- from a symmetric range around the drive's
    centre (0.67 mm/s): the same folded axis, to a twentieth of the fastest
    channel's velocity span (measured: 3e-4 mm/s)."""
    import syncmoss.Calibration as cal
    import syncmoss.model_calibration as mc
    from syncmoss.constants import ALPHA_FE_FIELD, NAT_WIDTH, number_of_baseline_parameters as NB
    from conftest import SerialPool
    MulCo, x0 = np.genfromtxt(os.path.join(FROZEN_PARAMETERS, "INSint.txt"), delimiter=" ")
    INS = np.genfromtxt(os.path.join(FROZEN_PARAMETERS, "INSexp.txt"), delimiter=" ")
    alpha = [8.08, 0, 0, ALPHA_FE_FIELD, NAT_WIDTH, 0, 90, 0, 0, 0, 0, 0, 0, 3]       # Calibration's
    impurity = np.array(cal.IMPURITY_SEXTET, dtype=float)
    impurity[0] = alpha[0] / 16
    p = np.concatenate(([20000.0], np.zeros(NB - 1), alpha, impurity,
                        cal._read_optics_preset(_SRC_PARAMS, 'Be'))).astype(float)
    free = {0, NB, NB + 8, NB + 14}                                       # Ns, T, A; the impurity's T
    bounds = np.array([[-np.inf] * p.size, [np.inf] * p.size])
    inputs = {'model': ['Sextet', 'Sextet', 'Doublet'], 'p': p, 'con1': [], 'con2': [], 'con3': [],
              'Distri': [], 'Cor': [], 'Expr': [], 'NExpr': [], 'DistriN': [], 'Recon': [], 'ReconN': [],
              'bounds': bounds, 'fix': np.array([i for i in range(p.size) if i not in free], dtype=int)}
    sms = {'Met': mc.SMS, 'INS': INS, 'x0': float(x0), 'MulCo': float(MulCo), 'dtheta': 0.0, 'r_ratio': 0.0}
    reference = mc.Reference(inputs, sms, 32, SerialPool(), 0.98)
    counts = mc.raw_counts(_SMS_MCA)
    result = mc.calibrate(counts, reference, mc.SINE, (-5.65, 5.65), 1)
    (v, _data, _fit), _offset = mc.fold_and_write(counts, result, str(tmp_path), shift=reference.instrumental_shift())
    alpha_fe = sms_results[1][0]
    channel = 2 * np.pi * mc.amplitude_of(mc.SINE, result['drive'], counts.size) / counts.size
    assert v.size == alpha_fe.size
    assert np.max(np.abs(v - alpha_fe)) < channel / 20


@_SMS_GROUP
def test_sms_velocity_direction_reverses(sms_results):
    """Vel_start flips the sweep direction, so the two axes are mirror-like:
    the span matches but the (min, max) endpoints swap sign roughly.

    (Not parametrized: the body compares BOTH directions against each other, so a
    `vel_start` parameter was unused and simply ran the identical assertion twice.)
    """
    v0, v1 = sms_results[0][0], sms_results[1][0]
    assert float(v0.max() - v0.min()) == pytest.approx(float(v1.max() - v1.min()), abs=0.05)


@pytest.fixture(scope="module")
def sms_default_result():
    """The SMS calibration with the default final fit: alpha-Fe and the Be
    doublet, no impurity sextet."""
    if not os.path.exists(_SMS_MCA):
        pytest.skip("SMS calibration fixture missing")
    return _run_calibration(_SMS_MCA, 0, vvv=3)


@_SMS_DEFAULT_GROUP
def test_sms_default_final_fit(sms_default_result, golden):
    """Without the impurity sextet (about 4 % of this foil) the span grows by
    0.027 mm/s (measured 2026-10-29), still within the golden tolerance, and
    the fit still describes the data."""
    v, data, fit = sms_default_result
    ref = golden["0"]
    assert v.size == ref["n"]
    assert float(v.max() - v.min()) == pytest.approx(ref["v_span"], abs=0.05)
    assert float(v.min()) == pytest.approx(ref["v_min"], abs=0.05)
    assert float(v.max()) == pytest.approx(ref["v_max"], abs=0.05)
    assert float(np.max(np.abs(data - fit))) < 0.10 * float(np.max(data))


@pytest.fixture(scope="module")
def cms_result():
    """Run the CMS (VVV=1) calibration on the synthetic linear-drive spectrum."""
    if not os.path.exists(_CMS_MCA):
        pytest.skip("CMS calibration fixture missing")
    return _run_calibration(_CMS_MCA, vel_start=1, vvv=1, jn=24)


# Synthetic CMS drive amplitude (see generate_cal_fixtures.py: vmax = 6.0 mm/s),
# so the folded velocity axis must span ~2 * 6 = 12 mm/s.
_CMS_TRUE_VMAX = 6.0


@_CMS_GROUP
def test_cms_velocity_axis_is_finite(cms_result):
    v = cms_result[0]
    assert v.size > 0
    assert np.all(np.isfinite(v))


@_CMS_GROUP
def test_cms_folded_spectrum_and_fit(cms_result):
    """Folded data (B) and fit (C) consistency for the CMS/linear path."""
    v, data, fit = cms_result
    assert data.size == v.size and fit.size == v.size
    assert np.all(np.isfinite(data)) and np.all(np.isfinite(fit))
    assert float(np.max(np.abs(data - fit))) < 0.10 * float(np.max(data))


@_CMS_GROUP
def test_cms_recovers_linear_drive_amplitude(cms_result):
    """CMS uses a single Gaussian instrumental width (GCMS); the linear-drive
    spectrum must be calibrated to ~2 * vmax, guarding both the CMS instrumental
    handling and the Sextet parameter offsets on the linear-fit path."""
    v = cms_result[0]
    span = float(v.max() - v.min())
    assert span == pytest.approx(2 * _CMS_TRUE_VMAX, abs=1.0), (
        f"recovered CMS velocity span {span:.3f} mm/s far from expected {2 * _CMS_TRUE_VMAX}"
    )
    assert v.min() < -4.5 and v.max() > 4.5


@pytest.fixture(scope="module")
def cms_sinus_result():
    """Run the CMS (VVV=1) calibration on the synthetic sinusoidal-drive spectrum."""
    if not os.path.exists(_CMS_SINUS_MCA):
        pytest.skip("CMS sinusoidal calibration fixture missing")
    return _run_calibration(_CMS_SINUS_MCA, vel_start=1, vvv=1, jn=24, return_drive=True)


# Drive of the synthetic sinusoidal spectrum (generate_cal_fixtures.synth_sinus_spectrum).
_CMS_SINUS_VMAX = 6.5
_CMS_SINUS_SHIFT = -0.12
_CMS_SINUS_CHANNELS = 512


@_CMS_SINUS_GROUP
def test_cms_sinus_detected_as_sinusoidal(cms_sinus_result):
    """CMS tries both waveforms; this spectrum must be recognised as sinusoidal,
    otherwise the remaining tests would not exercise the sinusoidal path."""
    assert cms_sinus_result[3] == "sin"


@_CMS_SINUS_GROUP
def test_cms_sinus_recovers_drive(cms_sinus_result):
    """The folded axis must run from shift - vmax to shift + vmax, to within
    the velocity a channel spans where the drive is fastest."""
    v = cms_sinus_result[0]
    channel_step = 2 * np.pi * _CMS_SINUS_VMAX / _CMS_SINUS_CHANNELS
    assert float(v.min()) == pytest.approx(_CMS_SINUS_SHIFT - _CMS_SINUS_VMAX, abs=channel_step)
    assert float(v.max()) == pytest.approx(_CMS_SINUS_SHIFT + _CMS_SINUS_VMAX, abs=channel_step)


@_CMS_SINUS_GROUP
def test_cms_sinus_fit_sits_on_data(cms_sinus_result):
    """The fit curve returned to the GUI must sit on the data, not merely follow
    its shape. Its count rates are free, so off the noise the folded fit and
    data agree on average: the mean residual must stay within a few standard
    errors of the Poisson noise (a wrongly applied global intensity scale
    shifts the whole curve by per cent of the count rate)."""
    v, data, fit, _ = cms_sinus_result
    assert data.size == v.size and fit.size == v.size
    assert np.all(np.isfinite(data)) and np.all(np.isfinite(fit))
    assert float(np.max(np.abs(data - fit))) < 0.10 * float(np.max(data))
    standard_error = np.sqrt(np.mean(data) / data.size)
    assert abs(float(np.mean(data - fit))) < 5 * standard_error
