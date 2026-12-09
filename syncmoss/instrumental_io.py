"""
Instrumental function calculation and refinement module for SYNCMoss.
Handles the calculation, fitting, and refinement of instrumental functions.
"""
import os
import time
import errno
import shutil
import tempfile
import numpy as np
from PySide6.QtWidgets import QMessageBox
from syncmoss.constants import (number_of_baseline_parameters, ALPHA_FE_FIELD,
                                NAT_WIDTH, SMS_POL_DEFAULT)
import syncmoss.models as m5
import syncmoss.minimi_lib as mi
from syncmoss.minimi_lib import chi2_spread, poisson_deviance
from syncmoss.expression_eval import eval_expr
import syncmoss.sms_theory as smst
from syncmoss.spectrum_io import (load_spectrum, estimate_edge_background,
                                  resolve_calibration_path, calculate_backgrounds,
                                  read_as_text, read_calibration_header)
from syncmoss.model_io import read_model, read_bounds_and_fix
from syncmoss.exclusion_regions import fitted


# Built-in defaults used by "Reset to default values" in Instrumental function menu.
DEFAULT_INSEXP_TEXT = (
    "0.16472623639571624 0.11257879642037069 0.7019583961622452 "
    "0.08985576770449756 -0.05913725754557238 0.42733862867647215 "
    "-0.5403075049599122 0.012656364797966438 0.5697684674481738 "
)
DEFAULT_INSINT_TEXT = "2.448293819453453 0.03380920627191801 "

DAT_INS_EXP_PREFIX = '#@INSexp'
DAT_INS_INT_PREFIX = '#@INSint'
DAT_GCMS_PREFIX = '#@GCMS'
# The THEORETICAL (simulated 57FeBO3) SMS instrumental function. A converted
# .dat carries it INSTEAD of #@INSexp when it is the one in use, with #@INSint
# for the integration constants (build_dat_metadata_lines). Files written before
# carry both; the setting then chooses (resolve_instrumental_for_file).
DAT_INS_TH_PREFIX = '#@INSth'
# Read-only legacy spelling. Files written before the rename carry #@INSacc and
# must keep loading; nothing writes it any more.
DAT_INS_ACC_PREFIX_LEGACY = '#@INSacc'
# Not an instrumental function: how many channels apart the drive's two visits
# summed into each point of a folded spectrum are (models.channel_windows; the
# calibration measures it, fold_offset_of). A .dat without it: 0.
DAT_FOLD_PREFIX = '#@Fold'

# Global store of the theoretical instrumental function, next to INSexp/INSint.
# BOTH are kept: INSth.txt holds the simulated shape and INSexp.txt the Gaussian
# sum, so switching "Choose how to approximate instrumental function" switches
# the description without refitting, and switching back is free. Which one is
# USED is the setting, not which file exists -- see
# get_sms_instrumental_from_global_files.
INS_TH_FILE = 'INSth.txt'
INS_TH_FILE_LEGACY = 'INSacc.txt'
INS_EXP_FILE = 'INSexp.txt'

# Below this the instrumental function counts as already centred. Far under any
# velocity resolution (a natural linewidth is 0.098 mm/s); it exists only so a
# second calibration of an unchanged setup does not rewrite the file.
INS_RECENTRE_TOL = 1e-9

# Backwards-compatible aliases for callers outside this module.
DAT_INS_ACC_PREFIX = DAT_INS_TH_PREFIX
INS_ACC_FILE = INS_TH_FILE


def _parse_float_sequence(text):
    """Parse whitespace/comma separated float values from string."""
    if text is None:
        return np.array([], dtype=float)
    cleaned = str(text).replace(',', ' ').strip()
    if not cleaned:
        return np.array([], dtype=float)
    values = []
    for token in cleaned.split():
        values.append(float(token))
    return np.array(values, dtype=float)


def is_data_line(stripped):
    """True when *stripped* -- a non-empty line of a .dat spectrum, stripped --
    is a data line: one that starts with a number. The header (comments, the
    #@ instrumental-function lines) is everything above the first one; only
    data follows it."""
    try:
        float(stripped.split()[0])
    except ValueError:
        return False
    return True


def parse_dat_instrumental_metadata(file_path):
    """Read #@INSexp / #@INSth / #@INSint / #@GCMS metadata from a .dat file
    header (every line above the first data line, see is_data_line).

    #@INSexp or #@INSth, with #@INSint, mark a spectrum converted in SMS mode,
    #@GCMS marks a spectrum converted in CMS mode: the Gaussian width G of the
    source line, its cosine smearing Δθ ('dtheta') and the source and aperture
    diameters d and D, whose ratio d/D is the 'r_ratio'; a file written before
    carries G alone (cms_source_numbers). Also #@Fold, the fold offset
    ('fold_offset', None without the line).
    """
    result = {
        'INS': None,
        'MulCo': None,
        'x0': None,
        'GCMS': None,
        'dtheta': None,
        'source_diameter': None,
        'aperture_diameter': None,
        'r_ratio': None,
        'INSacc': None,
        'has_insexp': False,
        'has_insint': False,
        'has_gcms': False,
        'has_insacc': False,
        'fold_offset': None,
    }

    if not file_path or not os.path.exists(file_path):
        return result

    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                if is_data_line(stripped):
                    break

                # #@INSth must be tested BEFORE #@INSexp: neither is a prefix of
                # the other, but keeping them adjacent makes that obvious.
                # #@INSacc is the pre-rename spelling and is still READ.
                th_prefix = next(
                    (p for p in (DAT_INS_TH_PREFIX, DAT_INS_ACC_PREFIX_LEGACY)
                     if stripped.startswith(p)), None)
                if th_prefix is not None:
                    parsed = _parse_float_sequence(
                        stripped[len(th_prefix):].strip())
                    if parsed.size > 0 and smst.ins_kind(parsed) != smst.KIND_GAUSS:
                        result['INSacc'] = parsed
                        result['has_insacc'] = True
                    continue

                if stripped.startswith(DAT_INS_EXP_PREFIX):
                    payload = stripped[len(DAT_INS_EXP_PREFIX):].strip()
                    parsed = _parse_float_sequence(payload)
                    if parsed.size > 0:
                        result['INS'] = parsed
                        result['has_insexp'] = True
                    continue

                if stripped.startswith(DAT_INS_INT_PREFIX):
                    payload = stripped[len(DAT_INS_INT_PREFIX):].strip()
                    parsed = _parse_float_sequence(payload)
                    if parsed.size >= 2:
                        result['MulCo'] = float(parsed[0])
                        result['x0'] = float(parsed[1])
                        result['has_insint'] = True
                    continue

                if stripped.startswith(DAT_GCMS_PREFIX):
                    payload = stripped[len(DAT_GCMS_PREFIX):].strip()
                    parsed = _parse_float_sequence(payload)
                    if parsed.size > 0:
                        g, dtheta, source, aperture = cms_source_numbers(parsed)
                        result.update(GCMS=g, dtheta=dtheta, source_diameter=source,
                                      aperture_diameter=aperture, r_ratio=r_ratio_of(source, aperture),
                                      has_gcms=True)
                    continue

                if stripped.startswith(DAT_FOLD_PREFIX):
                    parsed = _parse_float_sequence(stripped[len(DAT_FOLD_PREFIX):].strip())
                    if parsed.size > 0:
                        result['fold_offset'] = float(parsed[0])
                    continue
    except Exception as e:
        print(f"[Instrumental function] Could not read DAT metadata from {file_path}: {e}")

    return result


def get_legacy_sms_instrumental(app):
    """The conventional (Gaussian-sum) instrumental function in INSexp.txt."""
    insexp_path = os.path.join(app.params_dir, 'INSexp.txt')
    return np.atleast_1d(np.array(
        np.genfromtxt(insexp_path, delimiter=' ', skip_footer=0), dtype=float))


def read_accurate_instrumental(app):
    """The theoretical instrumental function in INSth.txt, or None.

    None means "the conventional Gaussian-sum instrumental function is the
    current one" -- which is the shipping state, and the state the legacy search
    and "Reset to default values" restore.
    """
    path = os.path.join(app.params_dir, INS_TH_FILE)
    if not os.path.exists(path):
        # the pre-rename name, so an existing installation keeps working
        legacy = os.path.join(app.params_dir, INS_TH_FILE_LEGACY)
        if not os.path.exists(legacy):
            return None
        path = legacy
    try:
        INS = np.atleast_1d(np.array(
            np.genfromtxt(path, delimiter=' ', skip_footer=0), dtype=float))
    except Exception as e:
        print(f"[Instrumental function] Could not read {path}: {e}")
        return None
    if INS.size == 0 or smst.ins_kind(INS) == smst.KIND_GAUSS:
        print(f"[Instrumental function] {path} does not hold a theoretical "
              f"instrumental function; ignoring it")
        return None
    return INS


def write_accurate_instrumental(app, INS):
    """Store the theoretical instrumental function (or clear it with None)."""
    path = os.path.join(app.params_dir, INS_TH_FILE)
    if INS is None:
        # clear BOTH spellings, or a stale INSacc.txt would keep being read
        for p in (path, os.path.join(app.params_dir, INS_TH_FILE_LEGACY)):
            if os.path.exists(p):
                try:
                    os.remove(p)
                    print(f"[Instrumental function] removed {p} "
                          f"(back to the conventional instrumental function)")
                except OSError as e:
                    print(f"[Instrumental function] could not remove {p}: {e}")
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for v in np.atleast_1d(INS):
            f.write(str(float(v)) + ' ')
    print(f"[Instrumental function] wrote {path}")


# Raised inside the theory search when the user presses "! INTERRUPT !"; lives
# in models.py because TI raises it too. Same name and role as the SYNCtime
# branch's, so the mechanism is portable.
FitInterrupted = m5.FitInterrupted


def search_cancelled(app):
    """True when the user has asked for the current search to stop.

    ``fit_cancel`` is a threading.Event on the main window; anything driving the
    search head-less (a test, a script) simply has none, and never cancels.
    """
    event = getattr(app, 'fit_cancel', None)
    return event is not None and event.is_set()


def recentre_instrumental_after_calibration(app):
    """Put the instrumental function's gravity centre at zero. Returns the
    shift removed, or 0.0 when there was nothing to do.

    THE OTHER HALF OF WHAT CALIBRATION DOES. Calibration relabels the velocity
    axis by ``INS_shift = ins_centroid(INS)`` (Calibration.py, step 11). That is
    a GAUGE transformation: for the transmission integral

        T(v) = int dE S(E) exp(-sigma(E + v))

    replacing S(E) by S(E - d) gives exactly T(v + d), so moving the source and
    moving the axis are the same operation -- verified numerically to 4e-6 of
    the dip depth. Which means the axis move is only correct if the SOURCE moves
    with it. Relabelling v' = v + c requires the model to become

        M(v') = TI(v' - c; INS) = TI(v'; INS shifted by -c)

    and shifting the stored INS by -c is precisely putting its gravity centre at
    zero, since centroid(INS) - c = 0.

    Doing only the axis half leaves every later fit off by c. That is small for
    the legacy Gaussian sum, whose first moment is +0.0008 mm/s by accident of
    how it was fitted, and NOT small for the simulated source, which is
    asymmetric by construction and sits at -0.0144 -- about 15 % of a natural
    linewidth, and exactly the shift a sextet needed opening to absorb.

    Doing both halves leaves the fit untouched, puts the alpha-Fe pattern's
    centre of gravity at zero in the picture, and makes the NEXT calibration
    compute INS_shift = 0, so the pair is a fixed point rather than something
    the user has to iterate.

    The description re-centred is the one the calibration used: the one in use,
    as the setting chooses it (get_sms_instrumental_from_global_files). Both
    files are kept and the Gaussian sum is the default, so re-centring INSth.txt
    merely because it exists moved the axis by the Gaussian sum's centre with
    nothing moving back -- every sextet fitted after the calibration came out
    shifted by that centre. Either kind is re-centred, because the argument is
    about the gauge, not about which shape is used: the simulated one by its
    ``shift``, the Gaussian sum by moving every line position. The Gaussian
    sum's centroid is small by accident (+0.0008 mm/s in the shipped file,
    because it was fitted against an axis that had already absorbed it) --
    that is luck, not a guarantee, and a freshly searched sum has no reason to
    be centred at all.

    CMS needs nothing: its instrumental function is a single Gaussian width, so
    its centroid is zero by construction -- call this after SMS calibrations
    only.
    """
    def recentre(INS, write):
        centre = float(smst.ins_centroid(INS))
        # Already centred: leave the file alone rather than rewriting it for a
        # rounding residue. Re-calibrating an unchanged setup must be a no-op.
        if not np.isfinite(centre) or abs(centre) < INS_RECENTRE_TOL:
            return 0.0
        write(centre)
        print(f"[Instrumental function] re-centred after calibration: gravity "
              f"centre {centre:+.5f} -> 0 mm/s")
        return centre

    INS = get_sms_instrumental_from_global_files(app)[0]
    if smst.ins_kind(INS) == smst.KIND_PHYSICAL:
        def write_physical(centre):
            ph = smst.decode_physical(INS)
            ph['shift'] = float(ph['shift']) - centre
            write_accurate_instrumental(
                app, smst.encode_physical(**{k: ph[k] for k in smst.PHYS_FIELDS}))
        return recentre(INS, write_physical)

    if INS.size < 3 or smst.ins_kind(INS) != smst.KIND_GAUSS:
        return 0.0

    def write_gauss(centre):
        moved = np.array(INS, dtype=float)
        # a sum of Gaussians is translated by moving every line position
        moved[1::3] -= centre
        path = os.path.join(app.params_dir, INS_EXP_FILE)
        with open(path, "w") as f:
            f.write(' '.join(str(float(v)) for v in moved) + ' ')
        print(f"[Instrumental function] wrote {path}")

    return recentre(INS, write_gauss)


# Which description "Find / Refine Instr. func." uses, and which stored shape
# every fit reads, when the user has not chosen. 'gauss' is the empirical sum of
# Gaussians SYNCmoss has always shipped; 'theory' is the simulated 57FeBO3
# source. The Gaussian sum is the DEFAULT for now so that the simulated shape is
# something a user opts into while it settles -- switching costs nothing, since
# both descriptions are stored side by side (INSexp.txt and INSth.txt).
DEFAULT_INSTRUMENTAL_METHOD = 'gauss'


def instrumental_method(app):
    """'theory' or 'gauss' -- which description the user has selected.

    Set from Supp -> "Choose how to approximate instrumental function"; defaults
    to 'theory' for anything that does not carry the attribute (tests, scripts).
    """
    return getattr(app, 'instrumental_method', DEFAULT_INSTRUMENTAL_METHOD)


# Whether a fit's errors carry sqrt(chi2) (minimi_hi's chi2_correction): Supp ->
# "Empirical correction of errors by χ²", on unless the user turns it off.
DEFAULT_CHI2_CORRECTION = True


def chi2_correction(app):
    """True when the fits multiply their covariance by the chi-square (Supp);
    the default for anything without the attribute (tests, scripts)."""
    return getattr(app, 'chi2_correction', DEFAULT_CHI2_CORRECTION)


# Whether every point is the model averaged over its channel -- the range of
# velocities the drive runs through while the point is counted (models,
# "Channel average") -- or the model at the point's velocity: Supp -> "Average
# model over each channel", on unless the user turns it off. Fits, Show model,
# the instrumental-function searches and the calibrations all follow it.
DEFAULT_CHANNEL_AVERAGE = True


def channel_average(app):
    """True when the model averages every point over its channel (Supp); the
    default for anything without the attribute (tests, scripts)."""
    return getattr(app, 'channel_average', DEFAULT_CHANNEL_AVERAGE)


def deviance_per_point(B, model):
    """The Poisson deviance of *model* against the counts *B*, per point: what
    the searches' fits minimise (weights='P'), so it is also what their grid,
    line-count and start choices compare."""
    return float(poisson_deviance(np.asarray(B, dtype=float), np.asarray(model, dtype=float)) / len(B))


def get_sms_instrumental_from_global_files(app):
    """The SMS instrumental function currently in use, with its grid constants.

    WHICH of the two it is comes from the user's setting, not from which file
    happens to exist. ``INSth.txt`` holds the theoretical shape and
    ``INSexp.txt`` the conventional Gaussian sum; both are kept, so switching
    the setting switches the description with no refitting either way.

    This used to return the theoretical one whenever INSth.txt was present,
    which meant selecting "Set of Gaussians" changed only which SEARCH ran --
    the fit went on using the theoretical shape.

    Falls back to the other description, with a printed note, when the selected
    one has not been found yet. MulCo/x0 come from INSint.txt in both cases:
    they describe the transmission-integral grid, not the shape.
    """
    instrumental_int_path = os.path.join(app.params_dir, 'INSint.txt')
    MulCo, x0 = np.genfromtxt(instrumental_int_path, delimiter=' ', skip_footer=0)

    if instrumental_method(app) == 'gauss':
        INS = get_legacy_sms_instrumental(app)
    else:
        INS = read_accurate_instrumental(app)
        if INS is None:
            print(f"[Instrumental function] no theoretical shape stored in "
                  f"{INS_TH_FILE}; using the Gaussian sum from {INS_EXP_FILE}")
            INS = get_legacy_sms_instrumental(app)
    return np.array(INS, dtype=float), float(MulCo), float(x0)


GCMS_FILE = 'GCMS.txt'

# The diameters, mm, of the CMS source's active spot (d) and of the aperture
# that limits the rays reaching the detector (D) -- usually the sample, or a
# lead mask on it -- as Supp -> "Set CMS source and aperture diameters" takes
# them. Only their ratio enters: d/D, the r/R of the radii (models.Voigt_disc).
# The defaults: the most common source, and d/D = 0.25, the least bad ratio
# when the geometry is not known (docs/cosine_smearing.md, study part R2).
DEFAULT_SOURCE_DIAMETER = 5.0
DEFAULT_APERTURE_DIAMETER = 20.0
# G (mm/s) and Δθ (rad) "Reset instrumental function to default values" sets.
DEFAULT_GCMS = 0.09
DEFAULT_DTHETA = 0.1


def cms_source_numbers(values):
    """(G, Δθ, d, D) -- d and D the source and aperture diameters -- from the
    numbers of a #@GCMS line or of GCMS.txt. G alone is the form written
    before: no smearing (Δθ 0), and then the diameters do not matter (the
    defaults); a number a line lacks is that default too."""
    values = [float(v) for v in np.atleast_1d(values)]
    if not values:
        raise ValueError("no G: the CMS source needs at least its Gaussian width")
    defaults = [0.0, DEFAULT_SOURCE_DIAMETER, DEFAULT_APERTURE_DIAMETER]
    return tuple(values[:4] + defaults[len(values) - 1:])


def r_ratio_of(source_diameter, aperture_diameter):
    """d/D of the diameters, the r/R of the radii (models.source_smearing's
    ``r_ratio``), above 0 for any real source; 0 without an aperture, which the
    smearing refuses (models.disc_rule)."""
    return source_diameter / aperture_diameter if aperture_diameter > 0 else 0.0


def read_gcms_file(params_dir):
    """(G, Δθ, d, D) stored in parameters/GCMS.txt: the CMS source's Gaussian
    width G, its cosine smearing Δθ (rad) and the source and aperture
    diameters d and D (mm) (cms_source_numbers)."""
    return cms_source_numbers(np.genfromtxt(os.path.join(params_dir, GCMS_FILE)))


def write_gcms_file(params_dir, G, dtheta, source_diameter, aperture_diameter):
    """Store G, Δθ and the diameters d and D, every digit (the fields show 4
    decimals)."""
    with open(os.path.join(params_dir, GCMS_FILE), "w") as f:
        f.write('\t'.join(str(float(v)) for v in (G, dtheta, source_diameter, aperture_diameter)))


def get_internal_gcms(app):
    """Current internal G value for CMS: the G input field, falling back to
    parameters/GCMS.txt, then to 0.1."""
    try:
        return float(app.GCMS_input.text())
    except Exception:
        pass
    try:
        return read_gcms_file(app.params_dir)[0]
    except Exception:
        return 0.1


def get_internal_dtheta(app):
    """The CMS cosine smearing Δθ (rad) of the field next to G
    (models.source_smearing's ``dtheta``), falling back to parameters/GCMS.txt,
    then to 0 (none)."""
    try:
        return float(app.dtheta_input.text())
    except Exception:
        pass
    try:
        return read_gcms_file(app.params_dir)[1]
    except Exception:
        return 0.0


def get_cms_diameters(app):
    """(d, D), the source and aperture diameters in mm of the Supp setting,
    falling back to parameters/GCMS.txt, then to the defaults."""
    try:
        return float(app.source_diameter_input.text()), float(app.aperture_diameter_input.text())
    except Exception:
        pass
    try:
        return read_gcms_file(app.params_dir)[2:]
    except Exception:
        return DEFAULT_SOURCE_DIAMETER, DEFAULT_APERTURE_DIAMETER


def get_internal_r_ratio(app):
    """d/D of the Supp setting's diameters (get_cms_diameters):
    models.source_smearing's ``r_ratio``."""
    return r_ratio_of(*get_cms_diameters(app))


def drive_rest_velocity(A):
    """Where the drive is at rest on the velocity axis A of a spectrum (mm/s):
    the middle of its range, as the drive sweeps symmetrically (sine or
    triangle). The cosine smearing scales velocities from there
    (models.source_smearing's ``v_center``). A must be the WHOLE axis, not the
    points a fit keeps."""
    return 0.5 * (float(np.min(A)) + float(np.max(A)))


def fold_offset_of(app, spectrum_file, calibration_path=None):
    """How many channels apart the drive's two visits summed into each point of
    *spectrum_file* are (models.channel_windows): a .dat says it in its #@Fold
    line; raw counts (an .mca, ...) are folded as they are read, with the
    calibration file (*calibration_path*, resolved as load_spectrum resolves
    it), whose first line carries it (Calibration writes it). None when it is
    not known: a .dat without the line, a calibration without it, no file."""
    if not spectrum_file:
        return None
    path = str(spectrum_file)
    if read_as_text(path):
        return parse_dat_instrumental_metadata(path)['fold_offset'] if path.lower().endswith('.dat') else None
    header = read_calibration_header(resolve_calibration_path(app, calibration_path, [path]))
    return None if header is None else header[3]


def fold_lines(fold_offset):
    """The #@Fold line a .dat carries for *fold_offset* (fold_offset_of); none
    when it is not known (None)."""
    return [] if fold_offset is None else [f'{DAT_FOLD_PREFIX} {float(fold_offset)}']


def drive_values(app, A, name='', fold_offset=None):
    """What the WHOLE velocity axis A of a spectrum gives the source of its TI
    calls (source_for), to add to its resolved method
    (resolve_instrumental_for_file): 'v_center', where the drive is at rest
    (drive_rest_velocity); 'drive', the drive fitted to the axis
    (models.fit_drive), whose channel windows the channel average takes -- None
    with it off (Supp); and 'fold_offset', how many channels apart the two
    visits to each point are (*fold_offset*, fold_offset_of; 0 when not known:
    they coincide). An axis that is not a drive's is refused, *name* (the
    spectrum's file) saying which."""
    drive = None
    if channel_average(app):
        try:
            drive = m5.fit_drive(A)
        except ValueError as e:
            raise ValueError(f"{name or 'spectrum'}: {e}; the channel average (Supp) needs the whole velocity "
                             f"axis") from None
    return {'v_center': drive_rest_velocity(A), 'drive': drive,
            'fold_offset': 0.0 if fold_offset is None else float(fold_offset)}


def _smearing_note(dtheta, r_ratio=0.0):
    """The log-box words for a CMS spectrum's cosine smearing ('' when off)."""
    if not dtheta:
        return ""
    return f", Δθ = {dtheta:g} rad, d/D = {r_ratio:g}"


def resolve_instrumental_for_file(app, spectrum_file, use_dat_metadata=True, force_method=None):
    """
    Resolve the instrumental parameters (CMS or SMS) for one spectrum.

    The single source of truth for "what instrumental function does this spectrum
    use". When ``use_dat_metadata`` is enabled the spectrum's own .dat header
    decides the method: a #@GCMS line marks a CMS spectrum, #@INSexp or #@INSth
    with #@INSint an SMS spectrum (#@GCMS wins if a file carries both). Otherwise — or when
    the file has no usable metadata — the UI-selected method (CMS/SMS checkboxes)
    with the internal values is used: the G input field for CMS, the global
    INSexp/INSint files for SMS. This is what lets different spectra of one
    simultaneous fit use dedicated values, including mixing CMS and SMS spectra.

    ``force_method`` ('CMS' or 'SMS') locks the method instead of letting the file
    or the checkboxes choose it: only metadata of that method is honoured (the
    other method's metadata is ignored), and the internal fallback is that method.
    Used by the instrumental-function refinement, where the user explicitly
    refines one method and the reference file must not flip it.

    Returns:
        dict with keys:
            'method' : 'CMS' or 'SMS'
            'Met'    : models.TI Met argument (1 for CMS, 0 for SMS)
            'INS'    : float G (CMS) or instrumental-function array (SMS)
            'x0'     : float
            'MulCo'  : float
            'dtheta' : the cosine smearing's Δθ (models.source_smearing), CMS:
                       the #@GCMS line's second number (0 when it has none),
                       else the Δθ field; SMS: 0
            'r_ratio': its d/D of the source and aperture diameters, the same
                       way from the line or the Supp setting; SMS: 0
            'source' : 'file' or 'internal'
            'note'   : human-readable description for the log box

    The velocity the cosine smearing starts from (models.source_smearing's
    v_center) and the points' channel widths are not here: they need the
    spectrum's velocities, and the callers add them (drive_values). The
    smearing itself, and with it the Norm, is prepared for the velocities and
    JN of each TI call (source_for).
    """
    ui_method = force_method or (
        'CMS' if (getattr(app, 'MS_fit', None) is not None and app.MS_fit.isChecked()) else 'SMS'
    )
    name = os.path.basename(str(spectrum_file)) if spectrum_file else ''
    mulco_cms = float(getattr(app, 'MulCoCMS', 0.28))
    fallback_reason = None

    if use_dat_metadata and spectrum_file and str(spectrum_file).lower().endswith('.dat'):
        meta = parse_dat_instrumental_metadata(spectrum_file)
        has_sms = ((meta['INS'] is not None or meta['INSacc'] is not None)
                   and meta['MulCo'] is not None and meta['x0'] is not None)
        # File metadata may set the method, unless we are locked to the other one.
        if meta['has_gcms'] and force_method != 'SMS':
            g, dtheta, r_ratio = float(meta['GCMS']), float(meta['dtheta']), float(meta['r_ratio'])
            return {
                'method': 'CMS', 'Met': 1, 'INS': g, 'x0': 0.0,
                'MulCo': mulco_cms, 'dtheta': dtheta, 'r_ratio': r_ratio, 'source': 'file',
                'note': f"{name}: CMS — G = {g:g}{_smearing_note(dtheta, r_ratio)} from .dat metadata (#@GCMS)",
            }
        if has_sms and force_method != 'CMS':
            # A .dat written by this program carries ONE description of its
            # source -- #@INSth (simulated) or #@INSexp (Gaussian sum), the one
            # in use when it was written (build_dat_metadata_lines) -- and
            # #@INSint the integration constants. That one is used, whatever the
            # setting is now, so spectra of either kind are fitted together each
            # with its own.
            #
            # Files written before carry BOTH; for them, and only for them, the
            # setting chooses, as it did then.
            if meta['has_insacc'] and (meta['INS'] is None
                                       or instrumental_method(app) == 'theory'):
                return {
                    'method': 'SMS', 'Met': 0, 'INS': meta['INSacc'],
                    'x0': float(meta['x0']), 'MulCo': float(meta['MulCo']),
                    'dtheta': 0.0, 'r_ratio': 0.0, 'source': 'file',
                    'note': f"{name}: SMS — {smst.describe_ins(meta['INSacc'])} "
                            f"from .dat metadata (#@INSth)",
                }
            return {
                'method': 'SMS', 'Met': 0, 'INS': meta['INS'], 'x0': float(meta['x0']),
                'MulCo': float(meta['MulCo']), 'dtheta': 0.0, 'r_ratio': 0.0, 'source': 'file',
                'note': f"{name}: SMS — instrumental function from .dat metadata (#@INSexp/#@INSint)",
            }
        # No usable metadata for the (possibly forced) method -> internal fallback.
        missing = []
        if force_method != 'CMS':
            if meta['INS'] is None and meta['INSacc'] is None:
                missing.append('#@INSexp or #@INSth')
            if meta['MulCo'] is None or meta['x0'] is None:
                missing.append('#@INSint')
        if force_method != 'SMS':
            missing.append('#@GCMS')
        fallback_reason = f"no usable .dat metadata ({', '.join(missing)})"
    elif not use_dat_metadata:
        fallback_reason = ".dat metadata use is disabled"
    elif spectrum_file:
        fallback_reason = "input is not a .dat file"

    suffix = f" ({fallback_reason})" if fallback_reason else ""
    if ui_method == 'CMS':
        g = get_internal_gcms(app)
        dtheta, r_ratio = get_internal_dtheta(app), get_internal_r_ratio(app)
        return {
            'method': 'CMS', 'Met': 1, 'INS': float(g), 'x0': 0.0,
            'MulCo': mulco_cms, 'dtheta': dtheta, 'r_ratio': r_ratio, 'source': 'internal',
            'note': f"{name or 'model'}: CMS — internal G = {g:g}{_smearing_note(dtheta, r_ratio)}{suffix}",
        }
    INS_global, MulCo_global, x0_global = get_sms_instrumental_from_global_files(app)
    which = (f"global {INS_TH_FILE} ({smst.describe_ins(INS_global)})"
             if smst.ins_kind(INS_global) != smst.KIND_GAUSS
             else "global INSexp/INSint files")
    return {
        'method': 'SMS', 'Met': 0, 'INS': INS_global, 'x0': float(x0_global),
        'MulCo': float(MulCo_global), 'dtheta': 0.0, 'r_ratio': 0.0, 'source': 'internal',
        'note': f"{name or 'model'}: SMS — {which}{suffix}",
    }


def instrumental_notes(method_params_list, files):
    """The log lines on the instrumental functions of several spectra: the
    'note' of resolve_instrumental_for_file for each of *files* (None: no
    file), "<file name>: <description>", with a description that several
    share told once: "300 spectra: SMS — global INSexp/INSint files"."""
    groups = {}
    for mp, file in zip(method_params_list, files):
        name = os.path.basename(str(file)) if file else 'model'
        groups.setdefault(mp['note'][len(name) + 2:], []).append(mp['note'])
    return [notes[0] if len(notes) == 1 else f"{len(notes)} spectra: {description}"
            for description, notes in groups.items()]


def same_method_params(a, b):
    """True when two resolve_instrumental_for_file() results are numerically identical."""
    return (
        a['method'] == b['method']
        and a['Met'] == b['Met']
        and float(a['x0']) == float(b['x0'])
        and float(a['MulCo']) == float(b['MulCo'])
        and np.array_equal(np.atleast_1d(a['INS']), np.atleast_1d(b['INS']))
        and float(a.get('dtheta', 0.0)) == float(b.get('dtheta', 0.0))
        and float(a.get('r_ratio', 0.0)) == float(b.get('r_ratio', 0.0))
    )


def analyze_instrumental_methods(app, spectrum_files, use_dat_metadata):
    """Resolve the instrumental method of every spectrum and report the two
    situations the fit dialog warns about.

    Returns ``(overridden, nonuniform, resolved)``:
      * ``resolved``   : list of resolve_instrumental_for_file() results, in order.
      * ``overridden`` : list of ``(file, resolved)`` whose method comes from the
                         .dat metadata and differs from the UI-selected method
                         (i.e. the file overrides the CMS/SMS checkbox). Empty
                         when .dat metadata is disabled (everything is internal).
      * ``nonuniform`` : True when more than one spectrum is involved and they do
                         not all share identical instrumental parameters (a mix
                         of CMS and SMS, or the same method with different values).
    """
    ui_method = 'CMS' if (getattr(app, 'MS_fit', None) is not None and app.MS_fit.isChecked()) else 'SMS'
    resolved = [resolve_instrumental_for_file(app, f, use_dat_metadata=use_dat_metadata) for f in spectrum_files]
    overridden = [(f, r) for f, r in zip(spectrum_files, resolved)
                  if r['source'] == 'file' and r['method'] != ui_method]
    nonuniform = len(resolved) > 1 and not all(same_method_params(resolved[0], r) for r in resolved[1:])
    return overridden, nonuniform, resolved


def compute_norm(pool, JN, method_params, x=None, smearing=None):
    """Normalization integral for a resolved method (CMS or SMS): the part of the
    unit-area source line that TI's grid samples -- TI's own node sum for an
    empty model. It must be computed with the same JN and source as the TI
    call it is passed to; how CMS and SMS use it is explained at "SOURCE
    NORMALISATION" in models.TI. A number, the same at every velocity. With
    the source smeared (*smearing*, prepared for the velocities *x*: the CMS
    cosine smearing, the channel average), the source differs from velocity to
    velocity, and so does this: an array over x."""
    pNorm = np.array([float(0)] * number_of_baseline_parameters)
    pNorm[0] = 1
    if smearing is None:
        return m5.TI(
            np.array([float(1000)]), pNorm, [], JN, pool,
            method_params['x0'], method_params['MulCo'], method_params['INS'],
            [0], [0], Met=method_params['Met'],
        )[0]
    return np.asarray(m5.TI(
        np.asarray(x, dtype=float), pNorm, [], JN, pool,
        method_params['x0'], method_params['MulCo'], method_params['INS'],
        [0], [0], Met=method_params['Met'], smearing=smearing,
    ), dtype=float)


def source_for(pool, x, JN, method_params):
    """The source of a TI call for the velocities x at JN nodes, from a
    resolved method with its drive values (drive_values), as TI takes it:
    (Norm, smearing) -- the source's smearing (models.source_smearing: the
    cosine smearing, CMS with Δθ, and the channel average when the method
    carries a drive, the two windows of every point of x with its fold offset;
    None for neither) and the Norm of the source with it (compute_norm).
    Prepared before TI is called, for exactly that call's x and JN -- any part
    of the spectrum's points."""
    mp = method_params
    drive = mp.get('drive')
    smearing = m5.source_smearing(pool, x, JN, mp['MulCo'], mp['INS'], mp['Met'], mp.get('dtheta', 0.0),
                                  mp.get('v_center', 0.0), mp.get('r_ratio', 0.0), x0=mp['x0'],
                                  windows=None if drive is None else m5.channel_windows(x, drive,
                                                                                        mp.get('fold_offset', 0.0)))
    return compute_norm(pool, JN, mp, x, smearing), smearing


def cms_norm_following_g(pool, MulCoCMS):
    """``norm(JN, G)``: compute_norm of the CMS source of width G on JN points.

    models.TI needs, for CMS, the Norm of the very G and JN it integrates with
    (see "SOURCE NORMALISATION" there). The instrumental-function search FITS G,
    so one Norm computed at the start would go stale. The last value is kept and
    recomputed only when G or JN differs from the previous call: the numerical
    derivatives of every other parameter reuse it.
    """
    last = {}

    def norm(JN, G):
        key = (int(JN), float(G))
        if last.get('key') != key:
            last['key'] = key
            last['Norm'] = compute_norm(pool, int(JN), {'x0': 0, 'MulCo': MulCoCMS,
                                                        'INS': G, 'Met': 1})
        return last['Norm']
    return norm


# How many times more integration points the high-resolution convergence check
# uses. Kept in sync with the "(re)find instrumental function" fit, which
# recomputes its result at JN*4 to draw the cyan F2-F difference line.
HIRES_INTEGRATION_FACTOR = 4


def hires_model_diff(pool, JN, A, p, model, method_params, SPC_f,
                     Distri=[0], Cor=[0], pol=SMS_POL_DEFAULT, Recon=[0]):
    """High-resolution convergence check: (model at JN*4) - (model at JN).

    ``SPC_f`` is the already-computed model at the displayed ``JN`` (so it is
    not recomputed here). The same model is recomputed with
    ``JN*HIRES_INTEGRATION_FACTOR`` integration points and its own
    normalization, and the difference is returned. Drawn as the cyan line on
    the spectrum plot: a visible wiggle means the numerical transmission
    integral is under-sampled at the current JN. Mirrors the F2-F line drawn
    by the instrumental-function fit.
    """
    JN_hi = int(JN) * HIRES_INTEGRATION_FACTOR
    norm_hi, smearing_hi = source_for(pool, A, JN_hi, method_params)
    SPC_hi = m5.TI(
        A, p, model, JN_hi, pool,
        method_params['x0'], method_params['MulCo'], method_params['INS'],
        Distri, Cor, Met=method_params['Met'], Norm=norm_hi, pol=pol, Recon=Recon, smearing=smearing_hi,
    )
    return SPC_hi - SPC_f


def build_dat_metadata_lines(app):
    """Instrumental header lines to embed into .dat files converted from RAW.

    CMS mode (the CMS checkbox is checked): a single #@GCMS line with the
    current G, cosine smearing Δθ and source and aperture diameters d and D.
    SMS mode: the ONE instrumental function in use
    (get_sms_instrumental_from_global_files) -- #@INSth for the theoretical
    shape, #@INSexp for the Gaussian sum -- and the #@INSint line of its
    integration grid. One description only, so the file alone says which shape
    its fits use, whatever the setting is then; spectra converted with
    different descriptions can be fitted together, each with its own.

    Returns:
        (lines, method): list of header strings (without newlines) and the
        method name ('CMS' or 'SMS').
    """
    if getattr(app, 'MS_fit', None) is not None and app.MS_fit.isChecked():
        numbers = (get_internal_gcms(app), get_internal_dtheta(app)) + tuple(get_cms_diameters(app))
        return [DAT_GCMS_PREFIX + ''.join(f' {float(v)}' for v in numbers)], 'CMS'

    INS, MulCo, x0 = get_sms_instrumental_from_global_files(app)
    prefix = DAT_INS_EXP_PREFIX if smst.ins_kind(INS) == smst.KIND_GAUSS else DAT_INS_TH_PREFIX
    lines = [
        prefix + ' ' + ' '.join(str(float(v)) for v in np.atleast_1d(INS)),
        f'{DAT_INS_INT_PREFIX} {float(MulCo)} {float(x0)}',
    ]
    return lines, 'SMS'


def read_dat_metadata_lines(file_path):
    """Verbatim instrumental header lines (#@INSexp/#@INSint/#@GCMS) of a .dat
    file, and its #@Fold line, without trailing newlines. Empty list when the
    file has none. The header is every line above the first data line (see
    is_data_line).

    Used to carry instrumental metadata across spectrum-processing operations
    (subtract model, half points, sum) so a converted .dat does not silently
    lose its #@GCMS / #@INSexp / #@INSint header, nor its fold offset (half
    points halves it: fold_lines).
    """
    lines = []
    if not file_path or not os.path.exists(file_path):
        return lines
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                if is_data_line(stripped):
                    break
                # the LEGACY spelling has to be here too: a .dat written before
                # the rename carries #@INSacc, and dropping it here would
                # silently lose that file's theoretical shape the first time any
                # operation (subtract model, half points, sum) copied its
                # metadata forward
                if stripped.startswith((DAT_INS_EXP_PREFIX, DAT_INS_INT_PREFIX,
                                        DAT_GCMS_PREFIX, DAT_INS_TH_PREFIX,
                                        DAT_INS_ACC_PREFIX_LEGACY, DAT_FOLD_PREFIX)):
                    lines.append(stripped)
    except Exception as e:
        print(f"[Instrumental function] Could not read DAT metadata lines from {file_path}: {e}")
    return lines


def dat_metadata_key(file_path):
    """A hashable, comparable representation of a .dat file's instrumental
    metadata, or None when the file carries none. Two files share metadata iff
    their keys are equal."""
    meta = parse_dat_instrumental_metadata(file_path)
    if meta['has_gcms']:
        return ('CMS',) + tuple(round(float(meta[k]), 9)
                                for k in ('GCMS', 'dtheta', 'source_diameter', 'aperture_diameter'))
    if (meta['has_insexp'] or meta['has_insacc']) and meta['has_insint']:
        ins = (tuple(round(float(v), 9) for v in np.atleast_1d(meta['INS']))
               if meta['has_insexp'] else None)
        acc = (tuple(round(float(v), 9) for v in np.atleast_1d(meta['INSacc']))
               if meta['has_insacc'] else None)
        return ('SMS', ins, round(float(meta['MulCo']), 9),
                round(float(meta['x0']), 9), acc)
    return None


def shared_dat_metadata_lines(file_paths):
    """Instrumental header lines to carry over when several .dat spectra are
    combined into one (the "sum all spectra" case).

    Files without metadata are ignored. If every file that *has* metadata agrees,
    those lines are returned; if they disagree, [] is returned so the combined
    file is written without (now-ambiguous) instrumental metadata.
    """
    keyed = [(dat_metadata_key(fp), fp) for fp in file_paths]
    keyed = [(k, fp) for k, fp in keyed if k is not None]
    if not keyed:
        return []
    first_key = keyed[0][0]
    if all(k == first_key for k, _ in keyed):
        return read_dat_metadata_lines(keyed[0][1])
    return []


# The instrumental-function lines build_dat_metadata_lines writes: what
# "Overwrite instrumental function in selected .dat files" replaces. The legacy
# #@INSacc too: left behind, it would be a second description next to the new one.
DAT_INS_PREFIXES = (DAT_GCMS_PREFIX, DAT_INS_EXP_PREFIX, DAT_INS_INT_PREFIX,
                    DAT_INS_TH_PREFIX, DAT_INS_ACC_PREFIX_LEGACY)


def write_dat_instrumental_lines(file_path, lines):
    """Make *lines* the instrumental-function header of the .dat spectrum
    *file_path*. They take the place of the #@ lines it has (where the first of
    them was), or go just above its data when it has none -- so a first line
    such as the calibration's '# sin n1 n2' stays first. Every other line keeps
    its bytes and its line ending.

    Returns False, leaving the file untouched, when it already carries exactly
    these lines; True when it was rewritten. Raises ValueError for a file with
    no data line, OSError when it cannot be read or written.
    """
    # latin-1 turns every byte into one character and back, so the lines left
    # alone are written back as they were, whatever their encoding; newline=''
    # keeps their line endings
    with open(file_path, 'r', encoding='latin-1', newline='') as f:
        rows = f.readlines()
    old, data_start = [], None
    for index, row in enumerate(rows):
        stripped = row.strip()
        if not stripped:
            continue
        if is_data_line(stripped):
            data_start = index
            break
        if stripped.startswith(DAT_INS_PREFIXES):
            old.append(index)
    if data_start is None:
        raise ValueError("it has no data line (a line starting with a number)")
    if [rows[i].strip() for i in old] == list(lines):
        return False
    ending = next((row[len(row.rstrip('\r\n')):] for row in rows
                   if row.endswith(('\n', '\r'))), '\n')
    at = old[0] if old else data_start
    for i in reversed(old):
        del rows[i]
    rows[at:at] = [line + ending for line in lines]
    _replace_file(file_path, rows)
    return True


def _replace_file(file_path, rows):
    """Write *rows* (latin-1 text, line endings included) in place of
    *file_path*, through a temporary file in its folder: a failure half-way
    leaves the file as it was. A read-only file is refused, as writing it
    directly would be."""
    file_path = os.path.realpath(file_path)
    if not os.access(file_path, os.W_OK):
        raise PermissionError(errno.EACCES, "the file is read-only", file_path)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(file_path),
                               prefix=os.path.basename(file_path) + '.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='latin-1', newline='') as f:
            f.writelines(rows)
        shutil.copymode(file_path, tmp)
        os.replace(tmp, file_path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _confirm_overwrite(app, text, informative, detailed):
    """The question overwrite_dat_instrumental asks: True when the user chose
    to write."""
    box = QMessageBox(app)
    box.setIcon(QMessageBox.Icon.Question)
    box.setWindowTitle("Overwrite instrumental function")
    box.setText(text)
    box.setInformativeText(informative)
    box.setDetailedText(detailed)
    write_btn = box.addButton("Overwrite", QMessageBox.ButtonRole.AcceptRole)
    box.setDefaultButton(box.addButton(QMessageBox.StandardButton.Cancel))
    box.exec()
    return box.clickedButton() is write_btn


def overwrite_dat_instrumental(app, paths):
    """Instrumental function -> Overwrite instrumental function in selected .dat
    files: the instrumental function in memory, for the CMS/SMS mode selected
    (the lines RAW -> .dat conversion writes), replaces the one in the header
    of every .dat file of *paths*, or is added to it -- after a confirmation.

    Only .dat files carry it, so the others are left alone. The calibration
    file -- Calibration.dat of the parameters folder, and the one in use if
    another was chosen -- is never written: it is not a spectrum, and the SMS
    refinement would start from its header instead of from memory.
    """
    if not paths:
        app.set_status("No spectrum selected", "orange")
        return

    def real(path):
        # one spelling per file, whatever the case, slashes, relative path or link
        return os.path.normcase(os.path.realpath(path))

    calibrations = {real(os.path.join(app.params_dir, 'Calibration.dat')),
                    real(resolve_calibration_path(app, None, []))}
    targets, refused, seen, others = [], [], set(), 0
    for path in paths:
        if not str(path).lower().endswith('.dat'):
            others += 1
            continue
        key = real(path)
        if key in seen:
            continue
        seen.add(key)
        name = os.path.basename(path)
        if key in calibrations:
            refused.append(f"{name} (the calibration file)")
        elif not os.path.isfile(path):
            refused.append(f"{name} (no such file)")
        else:
            targets.append(path)
    if not seen:
        app.set_status("Instrumental function information can be written only in .dat files",
                       "orange")
        return
    if not targets:
        app.set_status("The instrumental function was not written: " + "; ".join(refused),
                       "orange")
        return

    try:
        lines, method = build_dat_metadata_lines(app)
    except Exception as e:
        app.set_status(f"The instrumental function was not written: could not read the one "
                       f"in memory ({e})", "red")
        return
    what = (f"CMS: {lines[0]}" if method == 'CMS'
            else "SMS: " + ", ".join(line.split()[0] for line in lines))

    notes = ["The instrumental-function lines the files have are replaced, or added where "
             "there are none. Nothing else in the files changes."]
    if others:
        notes.append(f"{others} selected file(s) that are not .dat are left alone.")
    if refused:
        notes.append("Not written: " + "; ".join(refused))
    if not _confirm_overwrite(app, f"Write the instrumental function in memory ({what}) "
                                   f"into {len(targets)} .dat file(s)?",
                              "\n\n".join(notes), "\n".join(targets)):
        app.set_status("Overwrite instrumental function canceled", "orange")
        return

    written, unchanged, failed = 0, 0, []
    for path in targets:
        try:
            if write_dat_instrumental_lines(path, lines):
                written += 1
            else:
                unchanged += 1
        except Exception as e:
            failed.append(f"{os.path.basename(path)} ({getattr(e, 'strerror', None) or e})")
    message = [f"Instrumental function in memory ({what}) written into {written} .dat file(s)"
               + (f"; {unchanged} already had it" if unchanged else "")]
    if refused or failed:
        message.append("Not written: " + "; ".join(refused + failed))
    if others:
        message.append(f"{others} file(s) that are not .dat left alone")
    if not getattr(app, 'use_dat_instrumental_metadata', True):
        message.append("The global instrumental function is in use: fits do not read these headers now")
    app.set_status("\n".join(message), "orange" if refused or failed else "green")


def default_theory_instrumental():
    """The built-in theoretical instrumental function, as a KIND_PHYSICAL array.

    THEORY_START plus THEORY_FIXED: the operating point of spectrum 008 with the
    crystal constants from the 83-spectrum global fit.
    """
    kw = dict(THEORY_FIXED)
    kw.update({k: THEORY_START[k] for k in THEORY_START})
    return smst.encode_physical(**kw)


def reset_instrumental_defaults(app):
    """Restore the default instrumental function OF THE ONE IN USE.

    CMS (the CMS box checked): G, Δθ and the diameters d and D, written to
    GCMS.txt and set in the window.

    SMS: the selected description. The two are independent stores and the
    user switches between them, so a reset resets the one that is selected and
    leaves the other alone -- resetting both would throw away a search the user
    is not even looking at.

        gauss   INSexp.txt (with INSint.txt, its integration grid)
        theory  INSth.txt, back to the built-in starting values

    It used to always rewrite INSexp/INSint and DELETE the theoretical shape,
    which from "theory" mode silently discarded the thing being reset.
    """
    try:
        os.makedirs(app.params_dir, exist_ok=True)
        if getattr(app, 'MS_fit', None) is not None and app.MS_fit.isChecked():
            values = (DEFAULT_GCMS, DEFAULT_DTHETA, DEFAULT_SOURCE_DIAMETER, DEFAULT_APERTURE_DIAMETER)
            write_gcms_file(app.params_dir, *values)
            for field, value in zip((app.GCMS_input, app.dtheta_input, app.source_diameter_input,
                                     app.aperture_diameter_input), values):
                field.setText(str(value))
            app.GCMS = DEFAULT_GCMS
            what = "G {:g}, Δθ {:g}, d {:g}, D {:g}".format(*values)
        elif instrumental_method(app) == 'theory':
            write_accurate_instrumental(app, default_theory_instrumental())
            what = INS_TH_FILE
        else:
            insexp_path = os.path.join(app.params_dir, INS_EXP_FILE)
            instrumental_int_path = os.path.join(app.params_dir, 'INSint.txt')
            with open(insexp_path, 'w', encoding='utf-8') as f:
                f.write(DEFAULT_INSEXP_TEXT)
            with open(instrumental_int_path, 'w', encoding='utf-8') as f:
                f.write(DEFAULT_INSINT_TEXT)
            what = f"{INS_EXP_FILE}, INSint.txt"

        app.set_status(f"Defaults restored: {what}", "green")
        QMessageBox.information(app, "Instrumental function", f"Defaults restored: {what}")
        return True
    except Exception as e:
        app.set_status(f"Failed to restore instrumental defaults: {e}", "red")
        return False




def _load_be_param(params_dir):
    """Reference-absorber (Be window Doublet) parameters from Be.txt, with the
    built-in fallback values when the file is missing or unreadable."""
    try:
        be_path = os.path.join(params_dir, 'Be.txt')
        Be_param = np.genfromtxt(be_path, delimiter='\t', skip_footer=0)
        print('Be file was read')
    except Exception:
        Be_param = np.array([0.057, 0.066, -0.261, NAT_WIDTH, 0.375, 90, 0, 0.427, 1])
        print('COULD NOT READ Be.txt')
    return Be_param


# Lorentzian FWHM of the ESRF standard single-line absorber, measured with this
# model on the 83 raw spectra of the (T, theta) study: 0.128 mm/s, i.e. 1.30
# natural widths, with a line-centre optical depth of 4.18. It is NOT known to
# the +-0.002 the covariance reports: width and thickness are strongly anti-
# correlated (the fit trades t against g at nearly constant t*g^2), and between
# stages of the same global fit the pair moved over 0.128-0.146 mm/s and
# 3.2-4.2. Take +-0.01 mm/s, i.e. 1.3 +- 0.1 natural widths, as the honest
# uncertainty; what the data say firmly is that it is NOT the natural width.
#
# The number is only this stable once the fit is allowed what the experiment
# actually had: a polynomial baseline per spectrum and a velocity zero per
# measurement session. Without those it drifts higher still -- the absorber
# width absorbs the mismatch. Holding the reference absorber at exactly the
# natural width, as the legacy search does, forces the difference into the
# instrumental function instead, which the 4-parameter theoretical shape cannot
# absorb; so the theoretical search starts here and lets it vary.
ESRF_STANDARD_LINE_WIDTH = 0.1277       # mm/s


class SearchRefused(Exception):
    """The search was not started; the message says why."""


def single_spectrum_request(app, exclusion_regions=()):
    """What a search fits when it is not told (see search_data): the first
    spectrum shown, on its own."""
    return {'kind': 'single', 'files': [os.path.abspath(app.path_list[0])],
            'exclusion_regions': tuple(exclusion_regions), 'template': None, 'spectra': None}


def search_data(app, request):
    """The spectra of *request* loaded for a search.

    *request* (made by the main window) says which: 'files', and 'kind' --
    'single' (one spectrum), 'nbaseline' (a model with Nbaseline rows, one
    section per file) or 'one_model' (several spectra, no Nbaseline rows: the
    model of the table expanded over them, see search_reference); and the
    'exclusion_regions' left out.

    Returns 'A_list'/'B_list' (every point of each spectrum), 'A'/'B' (all of
    them joined) with 'lengths' (each one's points; None for one spectrum), and
    the points that are fitted -- those outside the exclusion regions -- as
    'A_fit'/'B_fit'/'lengths_fit'. TI is point by point in velocity
    (tests/test_model_pointwise.py), so fitting the kept points IS the fit with
    the regions left out. 'channel_windows' and 'channel_windows_fit': the two
    windows of those points (models.channel_windows: shifts and widths, a row
    per visit), from the drive of every spectrum's whole axis and its fold
    offset (drive_values); None with the channel average off (Supp).
    """
    files = list(request['files'])
    A_list, B_list = load_spectrum(app, files, calibration_path=app.calibration_path)
    regions = tuple(request.get('exclusion_regions') or ())
    keeps = [fitted(a, b, regions) for a, b in zip(A_list, B_list)]
    emptied = [os.path.basename(f) for f, k in zip(files, keeps) if not k.any()]
    if emptied:
        raise SearchRefused(f"every point of {', '.join(emptied)} is excluded")
    joint = len(files) > 1
    try:
        values = [drive_values(app, a, os.path.basename(f), fold_offset_of(app, f)) for a, f in zip(A_list, files)]
    except ValueError as e:
        raise SearchRefused(str(e)) from None
    averaged = values[0]['drive'] is not None
    windows = ([m5.channel_windows(a, v['drive'], v['fold_offset']) for a, v in zip(A_list, values)]
               if averaged else None)

    def joined(pieces):
        return tuple(np.concatenate([piece[row] for piece in pieces], axis=1) for row in (0, 1))
    return {
        'files': files, 'regions': regions, 'A_list': A_list, 'B_list': B_list,
        'A': np.concatenate(A_list), 'B': np.concatenate(B_list),
        'lengths': [len(a) for a in A_list] if joint else None,
        'A_fit': np.concatenate([a[k] for a, k in zip(A_list, keeps)]),
        'B_fit': np.concatenate([b[k] for b, k in zip(B_list, keeps)]),
        'lengths_fit': [int(k.sum()) for k in keeps] if joint else None,
        'channel_windows': joined(windows) if averaged else None,
        'channel_windows_fit': (joined([(s[:, k], w[:, k]) for (s, w), k in zip(windows, keeps)])
                                if averaged else None),
    }


def _links_of(con1, con2, con3):
    """A model's links as minimi_hi takes them (confu): a column per link,
    target / source / factor; without links one column that names no slot."""
    if len(con1) == 0:
        return np.array([[-1], [-1], [-1]])
    return np.array([con1, con2, con3])


def apply_links(p, confu, Expr, NExpr):
    """*p* with the links and Expressions applied as minimi_hi applies them to
    every trial point: each linked slot from its source, then each Expression
    and the slots linked to it."""
    p = np.array(p, dtype=float)
    for i in range(len(p)):
        matches = np.flatnonzero(confu[0] == i)
        if matches.size:
            p[i] = p[int(confu[1][matches[0]])] * confu[2][matches[0]]
    for e_i in range(len(Expr)):
        p[NExpr[e_i]] = eval_expr(str(Expr[e_i]), p)
        for c_i in np.flatnonzero(confu[1] == NExpr[e_i]):
            p[int(confu[0][c_i])] = p[int(confu[1][c_i])] * confu[2][c_i]
    return p


def search_reference(app, mode, data, request, CMS_ch=0, free_absorber_width=False):
    """build_reference_model for the spectra of *data* (search_data).

    A model with Nbaseline rows is the table's, as built. A 'one_model'
    request expands the table's model over the spectra as the simultaneous
    one-model fit does (one_model.expand): a shared parameter has one value, an
    independent =(X) one a value per spectrum, every spectrum its own baseline.
    ``extra`` carries 'starts' as well -- where each spectrum's baseline sits in
    p -- and, for a 'one_model' request, the expanded model as 'inputs'.
    """
    from syncmoss import fitting_io, one_model   # both import this module
    if mode == 1 and request['kind'] == 'one_model':
        spectra = request['spectra']
        backgrounds = calculate_backgrounds([s.path for s in spectra], app.calibration_path)
        inputs = one_model.expand(request['template'], spectra, backgrounds)
        model = inputs['model']
        confu = _links_of(inputs['con1'], inputs['con2'], inputs['con3'])
        p = apply_links(inputs['p'], confu, inputs['Expr'], inputs['NExpr'])
        bounds = np.array(inputs['bounds'], dtype=float)
        fix = fitting_io.fixed_parameters(inputs)
        extra = {'Distri': inputs['Distri'], 'Cor': inputs['Cor'], 'Recon': inputs['Recon'],
                 'confu': confu, 'Expr': inputs['Expr'], 'NExpr': inputs['NExpr'],
                 'inputs': inputs}
    else:
        model, p, bounds, fix, extra = build_reference_model(
            app, mode, data['B_list'][0], CMS_ch, free_absorber_width)
    extra['starts'] = fitting_io.section_starts(model)
    return model, p, bounds, fix, extra


def model_errors_and_covariance(er, covariance_matrix, mod_p_len):
    """The model's part of a search's errors and covariance.

    The instrumental parameters sit after the model's *mod_p_len*, and the
    covariance has a row per free parameter in index order, so the free model
    parameters are its leading block. A fit that could not move has a single 0
    for errors (minimi_hi): it is returned as it is.
    """
    er = np.asarray(er, dtype=float).ravel()
    covariance = np.atleast_2d(np.asarray(covariance_matrix, dtype=float))
    if len(er) < mod_p_len:
        return er, covariance
    errors = er[:mod_p_len]
    free = int(np.count_nonzero(~np.isnan(errors)))
    return errors, covariance[:free, :free]


def build_reference_model(app, mode, B, CMS_ch=0, free_absorber_width=False):
    """Reference absorber used to see the instrumental function, for one mode.

    This is the part of the instrumental-function procedure that does NOT depend
    on the shape being fitted, so the legacy Gaussian-sum search and the NEW
    theoretical search share it verbatim.

    mode 0 : ESRF single-line standard  -- Be-window Doublet + Singlet;
             only the baseline Ns (0) and the Singlet effective thickness T (17)
             are free. In CMS a single-line absorber with no Be window: a
             Singlet at the natural width, no Gaussian, its T (8) and shift (9)
             free; Ns (0) and Nnr (4) free as for alpha-Fe.
    mode 1 : the model currently in the parameters table, its free
             parameters fitted with the instrumental function; a linked
             parameter and an Expression follow their sources (``extra``
             carries the links and Expressions for minimi_hi).
    mode 2 : pure alpha-Fe -- Be-window Doublet + polarized Sextet; Ns (0),
             T (17) and the texture A (25) are free, plus Nnr (4) in CMS.

    ``free_absorber_width`` (modes 0 and 2) additionally releases the reference
    absorber's own Lorentzian width and starts it at the measured
    ESRF_STANDARD_LINE_WIDTH instead of the natural one. Default False, so the
    legacy search is untouched.

    Returns ``(model, p, bounds, fix, extra)`` where ``extra`` carries the
    mode-1 distribution / correlation / reconstruction lists (empty otherwise)
    and the links ('confu') and Expressions ('Expr', 'NExpr') minimi_hi
    re-applies at every trial point (none in modes 0 and 2).
    ``p`` holds ONLY the model parameters: the caller appends its own
    instrumental parameters and the matching bounds.
    """
    def release_width(p, bounds, fix, idx, start=None):
        """Free parameter ``idx`` (an absorber Lorentzian width) and bound it."""
        if start is not None:
            p[idx] = start
        bounds[0][idx] = 0.3 * NAT_WIDTH
        bounds[1][idx] = 6.0 * NAT_WIDTH
        return p, bounds, np.asarray(fix, dtype=int)[np.asarray(fix, dtype=int) != idx]

    extra = {'Distri': [0], 'Cor': [0], 'Recon': [0], 'confu': _links_of([], [], []),
             'Expr': [], 'NExpr': np.array([], dtype=int)}

    if mode == 1:
        model, p, con1, con2, con3, Distri, Cor, Expr, NExpr, DistriN, Recon, ReconN = read_model(app)

        # The links and Expressions are handed to minimi_hi, which re-applies
        # them at every trial point. They used to be applied here once and then
        # held: a linked parameter or an Expression whose source was free stayed
        # at its start value while the source moved.
        extra['confu'] = _links_of(con1, con2, con3)
        extra['Expr'], extra['NExpr'] = list(Expr), np.array(NExpr, dtype=int)
        p = apply_links(p, extra['confu'], extra['Expr'], extra['NExpr'])

        # Box bounds and user-fixed parameters straight from the table
        bounds, fix = read_bounds_and_fix(app, len(p))

        # The slots something else sets are not varied themselves: the linked
        # ones, the Expressions, the distribution and Recon placeholders (the
        # Recon weights are held -- a model with a Recon is refused anyway).
        fix = np.concatenate((fix, con1), axis=0)
        fix = np.concatenate((fix, DistriN), axis=0)
        fix = np.concatenate((fix, NExpr), axis=0)
        fix = np.concatenate((fix, ReconN), axis=0)
        fix = np.unique(fix)
        extra['Distri'], extra['Cor'], extra['Recon'] = Distri, Cor, Recon
        return model, p, bounds, fix, extra

    if mode == 0 and CMS_ch == 1:
        model = ['Singlet']
        bg_tmp = estimate_edge_background(B)
        p = np.array([bg_tmp * 0.6, 0, 0, 0, bg_tmp * 0.4, 0, 0, 0])
        p = np.concatenate((p, np.array([5, -0.1, NAT_WIDTH, 0])))
        # Layout: baseline(8) + Singlet(4): T 8, shift 9, L 10, G 11.
        bounds = np.array([[-np.inf] * len(p), [np.inf] * len(p)], dtype=float)
        bounds[0][0] = 0
        bounds[0][4] = 0
        bounds[0][8] = 0.001
        # Fix everything except Ns, Nnr + T and shift of the singlet (0, 4, 8, 9)
        fix = np.array([1, 2, 3, 5, 6, 7, 10, 11], dtype=int)
        return model, p, bounds, fix, extra

    if mode == 0:
        model = ['Doublet', 'Singlet']
        p = np.array([estimate_edge_background(B)])
        p = np.concatenate((p, np.array([0, 0, 0, 0, 0, 0, 0])))

        Be_param = _load_be_param(app.params_dir)
        p = np.concatenate((p, Be_param))
        p1 = np.array([4.6, -0.097, NAT_WIDTH, 0.0])
        p = np.concatenate((p, p1))
        # Layout: baseline(8) + polarized Doublet(9) + Singlet(4); Singlet T is 17.
        bounds = np.array([[-np.inf] * len(p), [np.inf] * len(p)], dtype=float)
        bounds[0][0] = 0
        bounds[0][17] = 0.001
        # Fix everything except Ns + T of singlet (indices 0 and 17)
        fix = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20], dtype=int)
        if free_absorber_width:
            # 19 = the Singlet's Lorentzian width
            p, bounds, fix = release_width(p, bounds, fix, 19,
                                           ESRF_STANDARD_LINE_WIDTH)
        return model, p, bounds, fix, extra

    if mode == 2:
        model = ['Doublet', 'Sextet']
        if CMS_ch == 0:
            p = np.array([estimate_edge_background(B)])
            p = np.concatenate((p, np.array([0, 0, 0, 0, 0, 0, 0])))
        else:
            bg_tmp = estimate_edge_background(B)
            p = np.array([bg_tmp * 0.6])
            p = np.concatenate((p, np.array([0, 0, 0, bg_tmp * 0.4, 0, 0, 0])))

        Be_param = _load_be_param(app.params_dir)
        if CMS_ch == 1:
            Be_param[0] = 0

        p = np.concatenate((p, Be_param))
        # Polarized Sextet (14): I, d, e, H, L, G, theta_k=90, phi_h=0, A=0, Am=0, a+, a-, GH, I13.
        p1 = np.array([7.5, 0, 0, ALPHA_FE_FIELD, NAT_WIDTH, 0, 90, 0, 0, 0, 0, 0, 0, 3])
        p = np.concatenate((p, p1))
        # Layout: baseline(8) + polarized Doublet(9) + polarized Sextet(14);
        # Sextet T is index 17, its texture A is index 25, its Am is index 26.
        bounds = np.array([[-np.inf] * len(p), [np.inf] * len(p)], dtype=float)
        bounds[0][0] = 0
        bounds[0][17] = 0.001
        if CMS_ch == 0:
            # Fix everything except Ns + T and A of sextet (indices 0, 17, 25)
            fix = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23, 24, 26, 27, 28, 29, 30], dtype=int)
        else:
            # Fix everything except Ns, Nnr + T and A of sextet (indices 0, 4, 17, 25)
            fix = np.array([1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23, 24, 26, 27, 28, 29, 30], dtype=int)
            bounds[0][4] = 0
        if free_absorber_width:
            # 21 = the Sextet's Lorentzian width. An alpha-Fe foil's lines are
            # not at the natural width either, and the theoretical instrumental
            # function has no freedom to absorb the difference -- measured on
            # for_tests/000_sms.dat, releasing it takes chi2 from 2.17 to 1.95.
            p, bounds, fix = release_width(p, bounds, fix, 21)
        return model, p, bounds, fix, extra

    raise ValueError(f"build_reference_model: unknown mode {mode!r}")


# Where a Δθ search starts when the Δθ field is 0. It cannot start AT 0: the
# smearing grows as 1 - cos Δθ ~ Δθ^2/2 there, so every spectrum is flat in Δθ
# and the search has no direction to move in. atan(R/L) of a source about 7
# aperture radii from the aperture, a usual geometry.
DTHETA_SEARCH_START = 0.15     # rad

# How far "Refine Δθ: pure α-Fe" lets H go from the alpha-Fe field, T. H is free
# because the alpha-Fe line positions set the axis scale in the calibration:
# with H held the refine reads them again and gives back the Δθ the calibration
# was made with (docs/cosine_smearing.md, study parts H and H2). An axis
# calibrated at Δθ_cal moves H by ~H (Δθ^2 - Δθ_cal^2)/4 -- 0.33 T for 0.2 from
# a calibration without smearing, 0.74 T for 0.3 -- and the bound only keeps a
# poorly determined Δθ from running off with H.
DTHETA_FIELD_MARGIN = 1.0


def dtheta_alpha_fe_reference(B, source):
    """Pure alpha-Fe reference of the CMS cosine smearing search ("Refine Δθ:
    pure α-Fe"), for a spectrum of counts B: ``(model, p, bounds, fix, extra)``
    as build_reference_model returns them.

    A polarized Sextet at the natural width, its T (8) and texture A (16) free
    from 10 and 0, its field H (11) free from the alpha-Fe field within
    DTHETA_FIELD_MARGIN, so that Δθ comes from the line shape whatever the
    axis scale. Of the baseline, Ns (0) and its
    curvature c²s (2) are free; the non-resonant part is the source's, set from
    *source* -- 'f_LM' (the source's Lamb-Moessbauer factor) and 'C_high' (the
    122/136 keV quanta counted) -- by an Expression, minimi_hi applying it at
    every trial point:

        Nnr = Ns (1 - f_LM) / f_LM + C_high,

    and its O, c² and lin linked to the resonant part's (the table's default
    links): the source's recoil 14.4 keV quanta and its high-energy ones come
    from where the source is, as the resonant ones do, so they share its
    curvature. 'C_static', the detector's static noise, does not depend on
    where the source is: it is added to the spectrum afterwards, flat
    (``extra['offset']``).
    """
    f_lm, c_high, c_static = float(source['f_LM']), float(source['C_high']), float(source['C_static'])
    if not 0 < f_lm < 1:
        raise SearchRefused("f_LM must be between 0 and 1")
    if c_high < 0 or c_static < 0:
        raise SearchRefused("C_high and static noise must not be negative")
    background = estimate_edge_background(B)
    ns = (background - c_high - c_static) * f_lm
    if ns <= 0:
        raise SearchRefused(f"C_high + static noise is not below the baseline ({background:g})")
    model = ['Sextet']
    p = np.array([ns, 0, 0, 0, 0, 0, 0, 0])
    # Polarized Sextet (14): I, d, e, H, L, G, theta_k=90, phi_h=0, A=0, Am=0, a+, a-, GH, I13.
    p = np.concatenate((p, np.array([10, 0, 0, ALPHA_FE_FIELD, NAT_WIDTH, 0, 90, 0, 0, 0, 0, 0, 0, 3])))
    expressions = [f"p[0]*(1-{f_lm!r})/{f_lm!r}+{c_high!r}"]
    targets = np.array([4], dtype=int)
    # Onr, c²nr, linnr from Os, c²s, lins
    extra = {'Distri': [0], 'Cor': [0], 'Recon': [0], 'confu': _links_of([5, 6, 7], [1, 2, 3], [1.0, 1.0, 1.0]),
             'Expr': expressions, 'NExpr': targets, 'offset': c_static}
    p = apply_links(p, extra['confu'], expressions, targets)
    bounds = np.array([[-np.inf] * len(p), [np.inf] * len(p)], dtype=float)
    bounds[0][0] = 0
    bounds[0][8] = 0.001
    bounds[0][11], bounds[1][11] = ALPHA_FE_FIELD - DTHETA_FIELD_MARGIN, ALPHA_FE_FIELD + DTHETA_FIELD_MARGIN
    # Fix everything except Ns, c²s + T, H and A of the sextet (0, 2, 8, 11, 16)
    fix = np.setdiff1d(np.arange(len(p)), [0, 2, 8, 11, 16])
    return model, p, bounds, fix, extra


def instrumental(app, ref, mode=0, pool=None, request=None, dtheta_search=None):
    """
    Calculate or refine instrumental function.

    Args:
        app: The main application instance
        ref: Reference mode (0=find, 1=refine)
        mode: Calculation mode (0=single line, 1=model, 2=pure a-Fe)
        pool: Multiprocessing pool for parallel computation
        request: the spectra to fit (see search_data); by default the first
            spectrum shown, every point. With the model (mode 1) several
            spectra are fitted together, with ONE instrumental function.
        dtheta_search: CMS only -- refine the cosine smearing Δθ instead of
            G, with G held at dtheta_search['G']; for pure alpha-Fe (mode 2)
            also 'f_LM', 'C_high' and 'C_static' for the baseline
            (dtheta_alpha_fe_reference).

    Returns:
        dict: Results containing parameters, errors, chi-squared, and file paths
    """
    print(f"[Instrumental function] instrumental() called with ref={ref}, mode={mode}")

    # Get parameters from app
    JN0 = app.JN0
    x0 = app.x0
    MulCo = app.MulCo
    MulCoCMS = 0.28

    if request is None:
        request = single_spectrum_request(app)
    data = search_data(app, request)
    file = data['files'][0]
    # The points fitted -- outside the exclusion regions, every spectrum joined
    A, B, lengths = data['A_fit'], data['B_fit'], data['lengths_fit']

    CMS_ch = 0
    
    # Initialize parameters based on mode
    if ref == 0:
        x0 = -0.01
        MulCo = 2.2
        n = int(app.instrumental_number.text())
        print('Instrumental procedure start with', ref, mode, n)
        p0 = np.array([])
        
        if mode == 0 or mode == 2:
            p0 = np.array([float(0.001)] * (3 * (n >= 3) + n * (n < 3)) * 3)
            try:
                p0[0] = 0.2
                p0[1] = 0.055
                p0[2] = 0.8
            except:
                pass
            try:
                p0[3] = 0.11
                p0[4] = -0.13
                p0[5] = 0.44
            except:
                pass
            try:
                p0[6] = 0.555
                p0[7] = -0.07
                p0[8] = 0.4
            except:
                pass
        
        if n > 3 or mode == 1:
            p00c = np.array([float(0.001)] * ((n-3)*(mode==0 + mode==2) + n*(mode==1)) * 3)
            n0 = int(len(p00c)/3)
            for i in range(0, int(n0 // 2)):
                p00c[i * 3] = 0.3
                p00c[i * 3 + 1] = -1.5 + 3 * i / max(int(n0 // 2 - 1), 1)
                p00c[i * 3 + 2] = 1 / n0
            for i in range(int(n0 // 2), n0):
                p00c[i * 3] = 0.15
                p00c[i * 3 + 1] = -0.4 + 0.8 * (i - int(n0 // 2)) / max(int(n0 // 2 + n0 % 2 - 1), 1)
                p00c[i * 3 + 2] = 1 / n0
            p0 = np.concatenate((p0, p00c))
            print(p00c)
        
        print('Here is initial guess for INS:')
        print(p0)
    
    if ref == 1:
        # Check for CMS mode
        if app.MS_fit.isChecked():
            # CMS fits ONE number with the reference: G with the cosine
            # smearing held (the Δθ field) -- or, for a Δθ search, Δθ with G
            # held (dtheta_search['G']). The diameters' d/D is held either way,
            # and each spectrum is smeared from where its drive is at rest
            # (whole axes).
            g_cms = float(app.GCMS) if dtheta_search is None else float(dtheta_search['G'])
            dtheta = get_internal_dtheta(app)
            r_ratio = get_internal_r_ratio(app)
            ends = np.cumsum(data['lengths'] or [len(data['A'])])
            v_center = [drive_rest_velocity(data['A'][a:b]) for a, b in zip(np.r_[0, ends[:-1]], ends)]
            if data['lengths'] is None:
                v_center = v_center[0]
            if dtheta_search is None:
                p0 = np.array([g_cms])
            else:
                # Δθ = 0 is a flat point of every spectrum (the smearing grows as
                # Δθ^2 there), so a search cannot start from it
                p0 = np.array([dtheta if dtheta > 0 else DTHETA_SEARCH_START])
            print('Instrumental procedure for CMS start with', ref, mode,
                  'fitting', 'G' if dtheta_search is None else 'dtheta')
            print('Start: G =', g_cms, ' dtheta =', p0[0] if dtheta_search else dtheta, ' d/D =', r_ratio)
            CMS_ch = 1
        elif app.SMS_fit.isChecked():
            use_dat_metadata = bool(getattr(app, 'use_dat_instrumental_metadata', True))
            # Refinement is locked to SMS here, so the reference file's metadata
            # must not flip it to CMS (force_method='SMS').
            mp = resolve_instrumental_for_file(app, file, use_dat_metadata=use_dat_metadata, force_method='SMS')
            INS, MulCo, x0, note = mp['INS'], mp['MulCo'], mp['x0'], mp['note']
            if smst.ins_kind(INS) != smst.KIND_GAUSS:
                # a file carrying only #@INSth: nothing for a Gaussian sum to
                # continue from
                INS = get_legacy_sms_instrumental(app)
                note += f"; not a sum of Gaussians, refining the one in {INS_EXP_FILE}"
            print(f"[Instrumental function] {note}")
            p0 = np.copy(INS)
            n = int(len(INS)/3)
            print('Instrumental procedure start with', ref, mode, n)
            print('Here is initial guess for INS:')
            print(p0)
        else:
            print('No instrumental function refinement mode selected.')
            return

    # Normalize instrumental function parameters
    if CMS_ch == 0:
        SC = 0
        for i in range(0, int((len(p0)) / 3)):
            SC += p0[i * 3 + 2]**2
        for i in range(0, int((len(p0)) / 3)):
            p0[i * 3 + 2] = np.sqrt(p0[i * 3 + 2]**2 / SC)
        
        bounds0 = np.array([[-np.inf] * len(p0), [np.inf] * len(p0)])
        for i in range(0, int((len(p0)) / 3)):
            bounds0[0][i * 3] = -0.7
            bounds0[1][i * 3] = 0.7
            bounds0[0][i * 3 + 1] = -1.5
            bounds0[1][i * 3 + 1] = 1.5
    else:
        bounds0 = np.array([[-np.inf] * len(p0), [np.inf] * len(p0)])
        if dtheta_search is None:
            bounds0[0][0] = 0.001
            bounds0[1][0] = 1
        else:
            bounds0[0][0] = 0.0
            bounds0[1][0] = np.pi / 2

    if dtheta_search is not None and mode == 2:
        model, p, bounds, fix, extra = dtheta_alpha_fe_reference(data['B_list'][0], dtheta_search)
        extra['starts'] = [0]
    else:
        model, p, bounds, fix, extra = search_reference(app, mode, data, request, CMS_ch)
    Distri, Cor, Recon = extra['Distri'], extra['Cor'], extra['Recon']
    links = {'confu': extra['confu'], 'Expr': extra['Expr'], 'NExpr': extra['NExpr']}

    bounds = np.concatenate((bounds, bounds0), axis=1)
    mod_p_len = len(p)
    p = np.concatenate((p, p0))
    print(p)
    print(fix)
    _refuse_too_few_points(len(B), len(p) - len(np.unique(fix)), data['regions'])

    # ``lengths`` tells TI where each joined spectrum ends (None: one spectrum).
    # CMS: TI needs the Norm of the G it integrates with and of the current JN.
    cms_norm = cms_norm_following_g(pool, MulCoCMS)
    # counts a reference adds to the spectrum after the model, flat: the
    # detector's static noise of the alpha-Fe Δθ search
    offset = extra.get('offset', 0.0)

    def sms_smearing(x_exp, p, lengths, windows):
        # SMS: the Gaussians are being fitted, so their channel average is
        # prepared for every call (None with it off)
        return m5.source_smearing(pool, x_exp, JN, MulCo, p[mod_p_len:], 0, 0.0, 0.0, 0.0, lengths, x0=x0,
                                  windows=windows)

    if CMS_ch == 1:
        # every reference (single line, model, pure alpha-Fe) the same way: the
        # last entry of p is G -- or Δθ in a Δθ search
        def cms_source(p):
            return (p[-1], dtheta) if dtheta_search is None else (g_cms, p[-1])

        def INSSS(x_exp, p, lengths=lengths, windows=data['channel_windows_fit']):
            # G or Δθ is being fitted: the source -- its smearing (the cosine
            # smearing, the channel average) and, with it, its Norm, one per
            # spectrum -- is prepared for every call. Without smearing, the
            # plain Norm of G (cms_norm).
            g, th = cms_source(p)
            smearing = m5.source_smearing(pool, x_exp, JN, MulCoCMS, g, 1, th, v_center, r_ratio, lengths,
                                          windows=windows)
            if smearing is None:
                norm = cms_norm(JN, g)
            else:
                source = {'x0': 0, 'MulCo': MulCoCMS, 'INS': g, 'Met': 1}
                norm = (compute_norm(pool, JN, source, x_exp, smearing) if lengths is None else
                        [compute_norm(pool, JN, source, x_i, s_i) for x_i, s_i
                         in zip(np.split(np.asarray(x_exp, dtype=float), np.cumsum(lengths)[:-1]), smearing)])
            spectrum = m5.TI(x_exp, p[:mod_p_len], model, JN, pool, 0, MulCoCMS, g, Distri, Cor, Met=1,
                             Norm=norm, Recon=Recon, lengths=lengths, smearing=smearing)
            return spectrum + offset if offset else spectrum

    elif mode == 1:
        def INSSS(x_exp, p, lengths=lengths, windows=data['channel_windows_fit']):
            return m5.TI(x_exp, p[:mod_p_len], model, JN, pool, x0, MulCo, p[mod_p_len:], Distri, Cor, Recon=Recon, lengths=lengths,
                         smearing=sms_smearing(x_exp, p, lengths, windows))

    elif mode == 0:
        def INSSS(x_exp, p, lengths=lengths, windows=data['channel_windows_fit']):
            return m5.TI(x_exp, p[:mod_p_len], model, JN, pool, x0, MulCo, p[mod_p_len:], lengths=lengths,
                         smearing=sms_smearing(x_exp, p, lengths, windows))

    elif mode == 2:
        def INSSS(x_exp, p, lengths=lengths, windows=data['channel_windows_fit']):
            return m5.TI(x_exp, p[:mod_p_len], model, JN, pool, x0, MulCo, p[mod_p_len:], lengths=lengths,
                         smearing=sms_smearing(x_exp, p, lengths, windows))

    # Normalization function
    # to insure sum of amplitudes squared = 1 in case of SMS
    def INS_norm(p):
        SC = 0
        for i in range(0, int((len(p[mod_p_len:])) / 3)):
            SC += p[mod_p_len + i * 3 + 2]**2
        for i in range(0, int((len(p[mod_p_len:])) / 3)):
            p[mod_p_len + i * 3 + 2] = np.sqrt(p[mod_p_len + i * 3 + 2]**2 / SC)
        # scale the baseline (Ns) of every spectrum, then let what is linked to
        # them follow
        for start in extra['starts']:
            p[start] = p[start] * SC
        return apply_links(p, **links)
    
    JN = np.copy(JN0)
    JN = max(JN*2, 64)
    print(f"[Instrumental function] Starting minimization: JN={JN}, len(p)={len(p)}, len(fix)={len(fix)}")
    
    start_time = time.time()
    # Counts: every fit is the Poisson one, hi2 its reduced deviance (the
    # comparisons below use the deviance per point); the errors carry sqrt(chi2)
    # unless the user turned that off (Supp)
    counts = {'weights': 'P', 'chi2_correction': chi2_correction(app)}

    # Preliminary minimization
    print(f"[Instrumental function] Calling minimization procedure - preliminary step...")
    p, er, hi2, covariance_matrix, _ = mi.minimi_hi(INSSS, A, B, p, fix=fix, bounds=bounds, tau0=0.0001, MI=20, MI2=20, eps=10**-6, fixCH=1, **links, **counts)
    print(f"[Instrumental function] Preliminary minimization complete, hi2={hi2}")
    if CMS_ch == 0:
        p = INS_norm(p)
        x0t, MulCot = np.copy(x0), np.copy(MulCo)
        hi2t = deviance_per_point(B, INSSS(A, p))
        x0, MulCo = m5.limits(pool, int(JN), p[mod_p_len:])
        hi2 = deviance_per_point(B, INSSS(A, p))
        if hi2 - hi2t > 0.01:
            x0, MulCo = x0t, MulCot
            hi2 = np.copy(hi2t)
    print(f"[Instrumental function] parameters after preliminary minimization:")
    print(p)
    
    # Try to reduce number of lines in INS 
    # (only if ref == 0 and CMS_ch == 0)
    for Nc in range(0, 2*(1-ref)*(CMS_ch==0)):
        n_s = int((len(p[mod_p_len:])) / 3)
        if n_s > 3:
            print('Trying to reduce number of lines in INS')
            J = 0
            for j in range(0, n_s):
                I_ch = mod_p_len + J * 3 + 2
                pt = np.copy(p)
                pt = np.delete(pt, I_ch)
                pt = np.delete(pt, I_ch-1)
                pt = np.delete(pt, I_ch-2)
                boundst = np.copy(bounds[0])
                boundst = np.delete(boundst, I_ch)
                boundst = np.delete(boundst, I_ch - 1)
                boundst = np.delete(boundst, I_ch - 2)
                boundstt = np.copy(bounds[1])
                boundstt = np.delete(boundstt, I_ch)
                boundstt = np.delete(boundstt, I_ch - 1)
                boundstt = np.delete(boundstt, I_ch - 2)
                boundsttt = np.array([boundst, boundstt])
                pt = INS_norm(pt)
                
                pt, ert, hi2t, covariance_matrix_t, _ = mi.minimi_hi(INSSS, A, B, pt, fix=fix, bounds=boundsttt, tau0=0.0001, MI=20, MI2=10, eps=10**-6, fixCH=1, **links, **counts)

                x0t, MulCot = np.copy(x0), np.copy(MulCo)
                hi2tt = deviance_per_point(B, INSSS(A, pt))
                x0, MulCo = m5.limits(pool, int(JN), pt[mod_p_len:])
                hi2t = deviance_per_point(B, INSSS(A, pt))
                if hi2t - hi2tt > 0.01:
                    x0, MulCo = x0t, MulCot
                    hi2t = hi2tt
                
                if hi2t - hi2 < 0.01:
                    p = pt
                    bounds = boundsttt
                    p = INS_norm(p)
                    print('Chi squared:', hi2, hi2t)
                    hi2 = np.copy(hi2t)
                else:
                    x0, MulCo = x0t, MulCot
                    J += 1
        
        p, er, hi2, covariance_matrix, _ = mi.minimi_hi(INSSS, A, B, p, fix=fix, bounds=bounds, tau0=0.0001, MI=20, MI2=10, eps=10**-6, fixCH=1, **links, **counts)
        print(f"[Instrumental Function] chi-squared after reducing number of lines: {hi2}")
        p = INS_norm(p)
        print(f"[Instrumental Function] parameters after reducing number of lines:")
        print(p)

        x0t, MulCot = np.copy(x0), np.copy(MulCo)
        hi2t = deviance_per_point(B, INSSS(A, p))
        x0, MulCo = m5.limits(pool, int(JN), p[mod_p_len:])
        hi2 = deviance_per_point(B, INSSS(A, p))
        if hi2 - hi2t > 0.01:
            x0, MulCo = x0t, MulCot
            hi2 = hi2t
        print(f"[Instrumental function] x0: {x0}, MulCo: {MulCo}")
    
    JN = np.copy(JN0)
    
    # Final refinement
    for Nc in range(0, 3):
        p, er, hi2, covariance_matrix, chi2 = mi.minimi_hi(INSSS, A, B, p, fix=fix, bounds=bounds, tau0=0.0001, MI=20, MI2=20, eps=10**-6, fixCH=1, **links, **counts)
        if CMS_ch == 0:
            p = INS_norm(p)
            x0, MulCo = m5.limits(pool, int(JN), p[mod_p_len:])

    print(f"[Instrumental function] Final deviance: {hi2}, chi-squared: {chi2}")
    print(f"[Instrumental function] Final parameters after refinement:")
    print(p)
    print(f"[Instrumental function] x0: {x0}, MulCo: {MulCo}")
    
    print(f"[Instrumental function] took", time.time() - start_time, "seconds")
    
    p = np.array(p)
    print(p)
    if CMS_ch == 0:
        SC = 0
        for k in range(0, int((len(p[mod_p_len:])) / 3)):
            SC += p[mod_p_len + k * 3 + 2]**2
        print('Sum of INS:', SC)
        print('x0:', x0)
        print('MulCo:', MulCo)
    if CMS_ch == 1:
        g_out, dtheta_out = cms_source(p)
        print('G:', g_out, ' dtheta:', dtheta_out, ' d/D:', r_ratio)

    # Calculate fitted spectra for plotting: every point, the excluded ones too
    F = INSSS(data['A'], p, data['lengths'], data['channel_windows'])
    JN_save = np.copy(JN)
    JN = JN * 4
    F2 = INSSS(data['A'], p, data['lengths'], data['channel_windows'])
    JN = JN_save

    # Save instrumental function parameters
    INSp = p[mod_p_len:]
    
    if CMS_ch == 0:
        insexp_path = os.path.join(app.params_dir, 'INSexp.txt')
    else:
        insexp_path = os.path.join(app.params_dir, GCMS_FILE)

    if CMS_ch == 0:
        with open(insexp_path, "w") as f:
            for i in range(0, len(INSp)):
                f.write(str(INSp[i]) + ' ')

        instrumental_int_path = os.path.join(app.params_dir, 'INSint.txt')
        with open(instrumental_int_path, "w") as f:
            f.write(str(MulCo) + ' ')
            f.write(str(x0) + ' ')

        # THE THEORETICAL SHAPE IS *NOT* DELETED HERE any more.
        #
        # It used to be: presence of INSth.txt was what made the theoretical
        # shape "the current one", so the only way back to the Gaussians was to
        # remove it, and the conventional search did that on every run.
        #
        # Which description is used is now the user's SETTING (Supp -> "Choose
        # how to approximate instrumental function"), and both are kept side by
        # side precisely so switching costs nothing and switching back is free.
        # Deleting one of them here threw that away: with the Gaussian sum as
        # the default, one conventional search silently destroyed the
        # theoretical shape, after which selecting "Theory" fell back to the
        # Gaussians for ever and looked like the setting had stopped working.
        #
        # Use "Reset SMS instrumental function to default values" to restore
        # either description; it acts on the selected one and leaves the other
        # alone.
    else:
        # G and Δθ together -- the one fitted with the other it was found with
        # -- so they come back together at the next start; the diameters d and
        # D as they are
        write_gcms_file(app.params_dir, g_out, dtheta_out, *get_cms_diameters(app))

    # Return results (plotting will be done in main thread): Pearson's chi2 as
    # 'hi2', the reduced deviance the fit minimised as 'deviance'
    return {
        'p': p,
        'er': er,
        'hi2': chi2,
        'deviance': hi2,
        'chi2_spread': chi2_spread(len(B), len(p) - len(np.unique(fix))),
        'mod_p_len': mod_p_len,
        'x0': x0 if CMS_ch == 0 else None,
        'MulCo': MulCo if CMS_ch == 0 else None,
        'G': g_out if CMS_ch == 1 else None,
        'dtheta': dtheta_out if CMS_ch == 1 else None,
        'fitted': ('dtheta' if dtheta_search is not None else 'G') if CMS_ch == 1 else 'INS',
        # pure alpha-Fe's free field: off the alpha-Fe one, the axis scale is off
        'field': float(p[number_of_baseline_parameters + 3]) if dtheta_search is not None and mode == 2 else None,
        'baseline_offset': offset,
        'insexp_path': insexp_path,
        'mode': mode,
        'CMS_ch': CMS_ch,
        'A': data['A'],
        'B': data['B'],
        'F': F,
        'F2': F2,
        'file': os.path.basename(file),
        **_search_result_extras(data, request, model, fix, extra, covariance_matrix),
    }


def _refuse_too_few_points(n_points, n_free, regions):
    """Not more free values than fitted points: the search is not started."""
    from syncmoss.fitting_io import too_few_points   # it imports this module
    refusal = too_few_points(n_points, n_free, regions)
    if refusal:
        raise SearchRefused(refusal)


def _search_result_extras(data, request, model, fix, extra, covariance_matrix):
    """What both searches return besides the instrumental function: the
    spectra (for the plot) and the model fitted with it (for the results
    table, see syncmoss_main.on_instrumental_finished)."""
    return {
        'files': data['files'],
        'lengths': data['lengths'],
        'starts': extra['starts'],
        'exclusion_regions': data['regions'],
        'covariance_matrix': covariance_matrix,
        'fix': np.asarray(fix, dtype=int),
        'model': list(model),
        'request': request,
        'inputs': extra.get('inputs'),
    }


# ======================================================================
#  "Find instrumental function NEW" -- the theoretical SMS shape
# ======================================================================
#
# The legacy search above fits an EMPIRICAL sum of Gaussians: a flexible basis
# with no physics in it, whose tails fall off as exp(-v^2) where the real source
# tails fall off as v^-4, and whose parameters mean nothing individually.
#
# This search fits the simulated instrumental function of a 57FeBO3 synchrotron
# Moessbauer source instead (syncmoss.sms_theory): the exact hyperfine
# Hamiltonian -- the same one the 'Hamiltonian' model uses, checked against it to
# 2e-15 mm/s -- feeding the M1 scattering amplitude, the pure-nuclear structure
# factor of the (NNN)_rh reflection and exact two-beam dynamical diffraction.
# Four physical numbers vary:
#
#   theta  the position on the rocking curve       [urad]
#   B_s    the staggered hyperfine field           [T]   (the temperature knob)
#   dEQ    the quadrupole splitting of FeBO3       [mm/s]
#   shift  the central shift (isomer + second-order Doppler) [mm/s]
#
# Everything else (crystal thickness, mosaicity, setting accuracy,
# Lamb-Moessbauer factor, reflection order) is held at its measured value; those
# are exposed as THEORY_FIXED so they can be changed in one place.

# Parameters the search CAN vary, in the order they are appended to ``p``.
# Which of them a given pass actually releases is THEORY_PASSES; a field that no
# pass releases simply stays at its starting value.
#
#   mosaic_urad   THE incoherent broadening: the incidence-angle spread, i.e.
#                 the crystal slope error quadrature-summed with the beam
#                 divergence and the angular setting accuracy. It does not move
#                 any resonance energy -- it averages the DIFFRACTION over the
#                 rocking curve, which re-weights the four poles. That is why it
#                 matters most at theta = 0, where the reflectivity sits in the
#                 local minimum between the two rocking peaks: there it changes
#                 the shape, not just its smoothness (chi2 1.286 -> 1.060 on the
#                 theta = 0 subset, and nothing at all at 17 or 44 urad).
#                 Global fit: 14.49 +- 0.11 urad, against the nominal 5 urad
#                 mosaic + 3 urad setting = 5.8 urad in quadrature. A fit left
#                 to run further wants 58 urad, which the 17 measured rocking
#                 curves exclude (that would predict 102-175 urad widths against
#                 70-133 measured), so the bound matters.
#   dBs_rel_fwhm  relative spread of B_s from the +-1..5 mK temperature stability
#                 and the +-4 Oe field inhomogeneity. MEASURED AND REJECTED:
#                 released from the converged optimum it refines to 0.389 -- a
#                 39 % spread of B_s, eight times what that stability allows --
#                 and buys +0.0053 in chi2 against sqrt(2/42579) = 0.0069 for one
#                 sigma, while making the intensity agreement worse. A sharply
#                 determined value that buys nothing is a parameter absorbing
#                 model error. Kept at zero; sms_study/test_field_spread.py has
#                 the A/B.
#   gauss_fwhm    Gaussian energy imperfection [mm/s]: drive jitter and
#                 nonlinearity, drift of the velocity zero over a long count,
#                 vibration. RELEASED -- see THEORY_PASSES. The ideal source is a
#                 SQUARED Lorentzian of 0.644 natural widths
#                 (sms_theory.squared_lorentzian_limit), narrower than anything
#                 measured, so something must broaden it.
#
#                 An earlier version pinned this at zero on the strength of a
#                 test that found it 59 % redundant with mosaic_urad. That test
#                 was run with a free ADDITIVE baseline and with B_s free per
#                 spectrum -- both of which absorb a uniform broadening, leaving
#                 the Gaussian nothing to do. Re-measured with the baseline
#                 constrained to a pure scale and one B_s per temperature, the
#                 two are 100 % ADDITIVE and the Gaussian is the STRONGER of the
#                 pair (see the note on THEORY_PASSES below). It is released.
THEORY_FREE_FIELDS = ('theta_urad', 'B_s', 'dEQ', 'shift',
                      'mosaic_urad', 'dBs_rel_fwhm', 'gauss_fwhm', 'f_LM')

# B_s = 0.50 T is the middle of the range the ESRF source is actually operated
# over (0.19-2.4 T across the published temperature series), i.e. T ~ 75.93 C by
# the calibrated law.
#
# dEQ = -0.4216 +- 0.0038 mm/s (2026-09-29 global fit of the 83-spectrum ESRF
# series: 123 parameters, shape chi2 1.317, and the independent intensity
# cross-check agreeing to 0.91-1.05 across all nine temperatures).
#
# QUOTE THE ERROR AS +-0.03, NOT +-0.004. dEQ tracks how much freedom the model
# is given rather than converging on a value: -0.3228, then -0.4056, then
# -0.3900, now -0.4216, each time the source model changed. The +-0.0038 is the
# covariance of one fit; the spread ACROSS defensible fits is ten times that. So
# the laboratory value of Lyubutin et al. (2022), 2q = -0.3815 mm/s in this
# parametrisation, is consistent with this one -- do not report a disagreement.
#
# f_LM is the opposite and IS well determined: 0.7718, 0.7661, 0.7714, 0.7711
# across those same four models. It is pinned by the width of the saturated core
# (see the dynamical-saturation argument in sms_theory), which the model gets
# right, while dEQ trades against whatever is absorbing line asymmetry.
#
# mosaic_urad starts at ZERO: the angle deviation is off by default (see
# THEORY_PASSES), and setting_urad = 3 urad is applied regardless, so the source
# is never completely unsmeared. Released only at the rocking minimum, where the
# 83-spectrum fit puts it at 20-28 urad (it is a property of one measurement's
# setting, not a constant -- so this is a start, not a value).
#
# theta and B_s are the OPERATING POINT: spectrum 008 of the ESRF series
# (T = 75.825 C, the angle the source is actually used at), refitted under these
# very conventions -- setting_urad = 3, n_angle = 11 -- at chi2 = 0.97. Starting
# a search at a guessed point instead is what the B_s scan exists to repair.
#
# dEQ, gauss_fwhm and f_LM come from the GLOBAL fit, not from 008: they are
# properties of the crystal and the instrument, and one spectrum determines dEQ
# only to about +-0.04 (008 alone prefers -0.24).
THEORY_START = {'theta_urad': 87.3, 'B_s': 0.7898, 'dEQ': -0.4216,
                'shift': -0.2882, 'mosaic_urad': 0.0, 'dBs_rel_fwhm': 0.0,
                'gauss_fwhm': 0.1303, 'f_LM': 0.7711}

# Levenberg-Marquardt budget for the SCHEDULE passes. The final polish keeps
# the full budget; the intermediate passes do not need it and each iteration is
# expensive here -- every step changes the physical parameters, so the whole
# dynamical-diffraction shape is rebuilt (~0.25 s) instead of being read from
# the cache, which is why an ordinary fit is fast and this search is not.
THEORY_PASS_MI = 10

# B_s is scanned over this grid once, at the moment the schedule first releases
# it. The lower bound is a GENUINE local minimum -- a source collapsed to a
# single narrow line fits a smooth spectrum tolerably, and Levenberg-Marquardt
# cannot climb out of it. On the two alpha-Fe test spectra, which are the same
# source measured twice, a fit started at 0.50 T found B_s = 0.88 T on one and
# stuck at the 0.02 T bound on the other, for a chi2 of 1.75 against 2.24. One
# scan of nine cheap model evaluations removes that coin flip.
THEORY_BS_SCAN = (0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.10, 1.60, 2.30)

# Shift offsets tried at each scanned field, relative to the starting value.
# The velocity zero is the number a user is least able to supply -- it belongs
# to the drive calibration of one measurement -- so Find maps it instead of
# asking.
#
# The span matters more than the spacing. The map only chooses a STARTING
# point, which the next pass then fits properly, so a coarse grid is fine -- but
# one that cannot reach the answer is useless. Measured: started 0.69 mm/s away
# with a +-0.45 grid, every point came back at chi2 ~202 because none of them
# was right, and the map picked noise. +-0.9 covers the whole of
# THEORY_BOUNDS['shift'] at 0.15, which is the width of the line itself.
THEORY_SHIFT_SCAN = tuple(round(0.15 * k, 4)
                          for k in range(-6, 7) if k != 0)

# Starting field spread used when dBs_rel_fwhm is actually released: at exactly
# zero it sits on its lower bound with a vanishing derivative (a zero-width
# average collapses to a single quadrature node), so Levenberg-Marquardt could
# never move it off. 2 % is the order the published +-1..5 mK stability and
# +-4 Oe inhomogeneity give a few tenths of a degree above T_N.
THEORY_DBS_START = 0.02

# Box bounds. theta spans both sides of the Bragg peak; B_s stops well above any
# near-T_N value and well below a spectrum that would show resolved lines; dEQ
# covers either sign (its sign sets the asymmetry of the source line); shift is
# the source position on the velocity scale.
THEORY_BOUNDS = {
    # theta is a ROCKING-CURVE POSITION, and the curve is 70-133 urad wide with
    # its humps within +-50; the ESRF series spans 0 to 209 urad. The old
    # (-300, 600) let the fit leave the rocking curve altogether, where the
    # reflectivity is tiny but its NORMALISED shape is broad and featureless and
    # can imitate almost any smeared line. That is not hypothetical: refining
    # 008 from a sensible start ran theta to exactly -300, the bound, and stored
    # it. Statistically it costs nothing to forbid -- the runaway beat the
    # physical point by 0.04 in chi2, against 0.063 for one sigma.
    'theta_urad': (-120.0, 260.0),
    # 0.02 T is a TRAP, not a bound: a source collapsed to a single narrow line
    # describes a smooth spectrum tolerably and Levenberg-Marquardt cannot climb
    # back out. The smallest field in the measured series is 0.19 T.
    'B_s': (0.10, 3.00),
    'dEQ': (-1.50, 1.50),
    'shift': (-1.00, 1.00),
    'mosaic_urad': (0.0, 60.0),
    'dBs_rel_fwhm': (0.0, 0.60),
    'gauss_fwhm': (0.0, 0.60),
    # the nuclear amplitude scale: not far from the crystal's own value, which
    # is what the bounds enforce. Below ~0.4 the rocking curve collapses and the
    # fit is in a different regime altogether.
    'f_LM': (0.55, 0.95),
}

# Held fixed. n_angle / n_field are the quadrature orders of the mosaic and field
# averages, not physics: n_field > 1 costs nothing while dBs_rel_fwhm is 0,
# because a zero-width Gaussian average collapses to a single node.
THEORY_FIXED = {
    'thickness_um': smst.DEFAULT_THICKNESS_UM,
    'setting_urad': smst.DEFAULT_SETTING_URAD,
    'phi_m_deg': 0.0,
    'n_angle': 11,
    'n_field': 5,
    'n_gauss': smst.DEFAULT_N_GAUSS,
    'N_order': 1,
}

# Which physical parameters each pass releases, on top of the reference model's
# own free parameters (baseline Ns, absorber thickness T, and the texture A in
# the alpha-Fe mode). Freeing everything at once from a cold start walks straight
# into the theta / B_s correlation and stalls -- both change the width -- so the
# position and the angle are given to the fit first.
#
# THE ESCALATION ORDER. Only the GAUSSIAN imperfection is released by default.
# The angle deviation and the nuclear amplitude scale are held, in that order of
# priority, and are released only if the residual demands it (see
# THEORY_ESCALATION below and the ``free_fields`` argument).
#
# mosaic_urad IS NOT A DEFAULT, and the reason is measured rather than assumed.
# The angular average matters only at theta = 0, where the crystal sits in the
# local minimum between the two rocking humps and averaging mixes them in,
# changing the SHAPE. On either flank the rocking curve is smooth, so the same
# average only smooths the line -- which is exactly what gauss_fwhm already
# does, and the two become degenerate. Measured on six flank spectra with the
# Gaussian free (sms_study/test_spread_from_zero.py), removing the angle
# deviation entirely costs +0.0003 in chi2, and three of the six refine it to
# zero on their own. In real use the source is not operated at theta = 0, so the
# default is off.
#
# It also cannot be transplanted. Measured AT theta = 0 with B_s held at the
# value the temperature fixes, the deviation is 27.5-50.8 urad across the nine
# temperatures with individual errors of +-1-2 urad -- a 20-sigma scatter, so it
# is not one number, and it is 5-9x the nominal 5 (+) 3 = 5.8 urad. Pinning the
# theta = 0 value onto the flank costs +1.23 in chi2. Whatever it is absorbing
# at theta = 0, it is not beam divergence.
# dEQ IS HELD. It is the quadrupole coupling of FeBO3 -- one number for the
# crystal, not something a single spectrum may choose. Measured, one spectrum
# determines it to about half a sigma: on 008, moving it from -0.24 to -0.39
# costs 0.032 in chi2 against 0.063 for one sigma. Releasing it therefore does
# not measure dEQ, it just lets dEQ absorb whatever else is wrong -- and it was
# doing exactly that, drifting to -0.21 on a spectrum already fitted at 0.93.
# The value comes from the 83-spectrum global fit; release it with
# ``free_fields`` if a genuinely different crystal is ever used.
#
# theta IS HELD TOO, for the same reason and with better evidence. It is the
# rocking-curve position the experimenter SET; it is not the fit's to discover.
# Released against a single-line spectrum it is not measured but invented: on
# 008, starting from the right answer, it runs to whatever the lower bound is --
# -300 with the old bounds, -120 with the tightened ones -- taking B_s down to
# its bound with it, because far off the rocking curve the normalised shape is
# broad and featureless and imitates any smeared line. Its error comes back nan
# and corr(theta, B_s) = -0.46. It costs nothing to hold: theta fixed at the set
# 87.3 urad gives chi2 0.972 against 0.952 for the runaway, well inside the
# 0.063 that is one sigma here.
#
# So the schedule fits what a spectrum can actually say: the velocity zero, the
# field, and the incoherent broadening. theta and dEQ come from the experiment
# and the crystal. Release either with ``free_fields``, or let the escalation do
# it when the residual justifies it.
THEORY_PASSES = (
    ('shift',),
    ('shift', 'B_s'),
    ('shift', 'B_s', 'gauss_fwhm'),
    ('shift', 'B_s', 'gauss_fwhm'),
)

# If the default schedule leaves the residual above this, the search escalates:
# it re-runs releasing the extra fields in order, keeping a step only when it
# lowers the reduced chi2 by more than THEORY_ESCALATION_GAIN. The order is the
# physical one -- the angle deviation is an instrument property of THIS
# measurement, the amplitude scale a property of the crystal, so the cheaper and
# more local explanation is tried first.
#
# ORDER: the rocking angle first, then the incidence-angle deviation, then the
# quadrupole coupling, and the nuclear amplitude scale last. That is increasing
# reach -- theta belongs to this measurement, the deviation to this instrument,
# dEQ and the amplitude scale to the crystal itself, and a crystal constant
# should be the last thing a single spectrum is allowed to move.
THEORY_ESCALATION = ('theta_urad', 'mosaic_urad', 'dEQ', 'f_LM')
# A released parameter that ends ON a bound has not been fitted, it has run
# away -- and it can still show a chi2 gain while doing it (theta escapes the
# rocking curve entirely, where the normalised shape is featureless and fits
# anything). Such a step is rejected however much it "buys".
THEORY_ESCALATION_EDGE = 1e-3

# AT THE ROCKING MINIMUM the angle deviation stops being optional. theta = 0 is
# the local minimum between the two rocking humps, so an angular average mixes
# the humps in and changes the SHAPE; on either flank the curve is smooth and
# the same average only smooths the line, which gauss_fwhm already does (dropping
# it there costs +0.0003 in chi2 over six flank spectra). So the deviation
# starts at zero and is held -- except at theta = 0, where it starts at a small
# fitted value and is released with the rest.
#
# 27 urad is the LOW end of what the nine theta = 0 spectra want when B_s is
# held at the value their temperature fixes (27.5 to 50.8 urad, coldest first).
# A start, not a claim: those nine do not agree within their own +-1-2 urad
# errors, so this is not an instrument constant and the fit must move it.
THEORY_MOSAIC_AT_ZERO = 27.0
THETA_ZERO_TOL_URAD = 1.0
THEORY_ESCALATION_CHI2 = 1.30
THEORY_ESCALATION_GAIN = 0.02


def theory_start_from_app(app, ref):
    """Starting physical parameters: the stored ones when refining, else defaults.

    REFINE (ref 1 or 3) continues from the theoretical instrumental function
    currently in INSth.txt; FIND (ref 0 or 2) always starts from the built-in
    values. When refining and there is nothing stored, the defaults are used and
    a note says so (a conventional Gaussian sum carries no physical parameters
    to continue from).

    ``ref`` was compared against 1 alone until the theoretical search stopped
    being a separate set of menu entries. Theory-Refine is ref = 3, so that test
    sent Refine back to the defaults every time instead of continuing.
    """
    start = dict(THEORY_START)
    fixed = dict(THEORY_FIXED)
    if ref not in (1, 3):
        return start, fixed, 'built-in starting values'
    INS = read_accurate_instrumental(app)
    if INS is None or smst.ins_kind(INS) != smst.KIND_PHYSICAL:
        return start, fixed, (f'built-in starting values (no theoretical '
                              f'instrumental function stored in {INS_ACC_FILE})')
    stored = smst.decode_physical(INS)
    for k in THEORY_FREE_FIELDS:
        start[k] = float(stored[k])
    for k in list(fixed):
        fixed[k] = stored[k]
    return start, fixed, f'the theoretical instrumental function in {INS_ACC_FILE}'


def instrumental_theory(app, ref=0, mode=0, pool=None, n_rational=2,
                        free_fields=None, temperature_C=None, request=None):
    """
    Find (ref=0) or refine (ref=1) the THEORETICAL SMS instrumental function.

    Same reference absorbers as the legacy search -- mode 0 the ESRF single-line
    standard, mode 1 the model in the parameters table, mode 2 pure alpha-Fe --
    but the fitted shape is the simulated one, with the four physical parameters
    above in place of 3*n free Gaussian numbers. Same spectra too: *request*
    (see search_data), by default the first spectrum shown; with the model,
    several spectra fitted together with one instrumental function.

    On success INSth.txt holds the theoretical instrumental function and
    INSint.txt the matching integration constants; INSexp.txt is left alone.
    While "theory" is selected every later fit uses the theoretical shape, and
    every RAW->DAT conversion writes it as #@INSth (and no #@INSexp).

    ``temperature_C`` is the iron borate crystal temperature, when it was
    recorded. Temperature enters the physics only through B_s, so it is turned
    into a starting B_s by the calibrated law (sms_theory.Bs_from_temperature,
    good to ~10 %); B_s is then still fitted, since that law is a calibration of
    one crystal in one magnet. Pass it when you have it -- it is worth more than
    any of the default starting values.

    ``free_fields`` replaces the LAST pass's set of released physical parameters
    (names from THEORY_FREE_FIELDS), so the two incoherent broadenings can be
    released on data that warrants it without editing the module. The default
    schedule holds them at their measured values on purpose: on the alpha-Fe test
    spectrum a free mosaic runs straight to its upper bound (60 urad against the
    5 urad nominal) for a chi2 gain of 0.2, which is the fit using it as a
    generic smoothing knob -- most of that same gain comes instead from letting
    the alpha-Fe line width breathe, i.e. it was absorber-model error, not
    crystal physics. Releasing them turns the instrumental function back into the
    flexible empirical basis this procedure exists to replace.

    SMS only: a conventional radioactive source has a single-Gaussian CMS
    instrumental function and no iron borate crystal to compute.
    """
    if getattr(app, 'MS_fit', None) is not None and app.MS_fit.isChecked():
        raise ValueError(
            "The theoretical instrumental function describes a synchrotron "
            "Moessbauer source (57FeBO3 pure nuclear reflection). It does not "
            "apply to CMS; switch to SMS, or use the standard search.")

    print(f"[Instrumental function: theory] theoretical SMS shape, ref={ref}, mode={mode}")
    start_time = time.time()

    JN0 = app.JN0
    if request is None:
        request = single_spectrum_request(app)
    data = search_data(app, request)
    file = data['files'][0]
    # The points fitted -- outside the exclusion regions, every spectrum joined
    A, B, lengths = data['A_fit'], data['B_fit'], data['lengths_fit']

    # The reference absorber's own line width is released here (and only here):
    # the theoretical instrumental function has no spare freedom to absorb a
    # wrong one, where the empirical Gaussian sum silently does.
    # (not called 'extra': the escalation below uses that name for its loop)
    model, p_model, bounds_model, fix_base, reference = search_reference(
        app, mode, data, request, 0, free_absorber_width=(mode in (0, 2)))
    Distri, Cor, Recon = reference['Distri'], reference['Cor'], reference['Recon']
    links = {'confu': reference['confu'], 'Expr': reference['Expr'], 'NExpr': reference['NExpr']}
    mod_p_len = len(p_model)
    fix_base = np.asarray(fix_base, dtype=int)

    # ref 1 and 3 are Refine (continue from what is stored); 0 and 2 are Find
    # (start from the built-in values).
    refining = ref in (1, 3)
    # a stale flag would abort this run at once
    if getattr(app, 'fit_cancel', None) is not None:
        app.fit_cancel.clear()
    start, fixed, start_note = theory_start_from_app(app, ref)
    # What the Find dialog collected, if anything (see syncmoss_main).
    overrides = getattr(app, 'theory_find_overrides', None) or {}
    if overrides:
        start.update({k: float(v) for k, v in overrides.items()})
        start_note += (" with " + ", ".join(f"{k}={float(v):g}"
                                            for k, v in sorted(overrides.items())))
    if free_fields and 'dBs_rel_fwhm' in free_fields \
            and start['dBs_rel_fwhm'] <= 0:
        start['dBs_rel_fwhm'] = THEORY_DBS_START
    if temperature_C is not None:
        start['B_s'] = smst.Bs_from_temperature(float(temperature_C))
        start_note += (f", B_s from T = {float(temperature_C):.3f} C "
                       f"-> {start['B_s']:.4f} T")
    print(f"[Instrumental function: theory] starting from {start_note}")
    for k in THEORY_FREE_FIELDS:
        print(f"    {k:12s} = {start[k]:+.5f}")

    p0 = np.array([float(start[k]) for k in THEORY_FREE_FIELDS])
    bounds0 = np.array([[THEORY_BOUNDS[k][0] for k in THEORY_FREE_FIELDS],
                        [THEORY_BOUNDS[k][1] for k in THEORY_FREE_FIELDS]], dtype=float)

    bounds = np.concatenate((bounds_model, bounds0), axis=1)
    p = np.concatenate((p_model, p0))

    def make_ins(theory_p):
        kw = {k: float(theory_p[i]) for i, k in enumerate(THEORY_FREE_FIELDS)}
        kw.update(fixed)
        return smst.encode_physical(**kw)

    # x0, MulCo and JN are reassigned between passes; INSSS LATE-BINDS them so it
    # always integrates on the current grid (the pattern Calibration.py uses).
    JN = max(int(JN0) * 2, 64)
    x0, MulCo = m5.limits(pool, JN, make_ins(p0))
    print(f"[Instrumental function: theory] integration grid: x0={x0:.5f}, MulCo={MulCo:.5f}")

    def INSSS(x_exp, pp, lengths=lengths, windows=data['channel_windows_fit']):
        # COOPERATIVE INTERRUPT. "! INTERRUPT !" terminates and recreates the
        # multiprocessing pool, which stops an ordinary fit because an ordinary
        # fit spends its time IN the pool. This search does not: the cost is
        # rebuilding the dynamical shape (~1100 times), and that runs in the
        # search thread, so the old abort left it grinding on until it happened
        # to touch the pool again. Every model evaluation checks the flag, so
        # the answer comes back within one evaluation of the click.
        if search_cancelled(app):
            raise FitInterrupted()
        # the shape is being fitted: its channel average is prepared for every
        # call (None with it off)
        ins = make_ins(pp[mod_p_len:])
        smearing = m5.source_smearing(pool, x_exp, JN, MulCo, ins, 0, 0.0, 0.0, 0.0, lengths, x0=x0,
                                      windows=windows)
        return m5.TI(x_exp, pp[:mod_p_len], model, JN, pool, x0, MulCo,
                     ins, Distri, Cor, Recon=Recon,
                     lengths=lengths, smearing=smearing)

    def chi2_of(pp):
        # the deviance per point: what the passes minimise (weights='P')
        return deviance_per_point(B, INSSS(A, pp))

    # Counts: every pass is the Poisson fit, hi2 its reduced deviance and chi2
    # Pearson's; the errors carry sqrt(chi2) unless the user turned that off
    counts = {'weights': 'P', 'chi2_correction': chi2_correction(app)}

    def fix_for(released):
        """Absolute fix indices: the reference model's, plus every physical
        parameter this pass does not release."""
        held = [mod_p_len + i for i, k in enumerate(THEORY_FREE_FIELDS)
                if k not in released]
        if not held:
            return fix_base
        return np.unique(np.concatenate((fix_base, np.array(held, dtype=int))))

    def refresh_grid():
        """Re-centre the transmission-integral grid on the current shape, keeping
        the old one if that made the fit worse (as the legacy search does)."""
        nonlocal x0, MulCo
        hi_before = chi2_of(p)
        old = (x0, MulCo)
        try:
            x0, MulCo = m5.limits(pool, int(JN), make_ins(p[mod_p_len:]))
        except Exception as e:
            x0, MulCo = old
            print(f"    limits() failed ({e}); integration grid kept")
            return
        hi_after = chi2_of(p)
        if hi_after - hi_before > 0.01:
            x0, MulCo = old
            print(f"    grid change rejected (chi2 {hi_before:.4f} -> {hi_after:.4f})")
        else:
            print(f"    grid -> x0={x0:.5f}, MulCo={MulCo:.5f} "
                  f"(chi2 {hi_before:.4f} -> {hi_after:.4f})")

    er = np.array([np.nan] * len(p))
    covariance_matrix = None
    hi2 = chi2_of(p)
    chi2 = np.nan          # Pearson's, from the first pass on
    print(f"[Instrumental function: theory] chi2 at the starting point: {hi2:.4f}")

    passes = tuple(THEORY_PASSES) if free_fields is None else (
        tuple(THEORY_PASSES[:-1]) + (tuple(free_fields),))

    # theta = 0 is the one place the angle deviation is an observable, so there
    # it joins the schedule instead of waiting for the escalation.
    if free_fields is None and abs(float(start['theta_urad'])) <= THETA_ZERO_TOL_URAD:
        if abs(float(start['mosaic_urad'])) <= 0.0:
            start['mosaic_urad'] = THEORY_MOSAIC_AT_ZERO
            # p is already assembled at this point, so set it there, not in p0
            p[mod_p_len + THEORY_FREE_FIELDS.index('mosaic_urad')] = \
                THEORY_MOSAIC_AT_ZERO
        passes = tuple(pf + ('mosaic_urad',) if 'gauss_fwhm' in pf else pf
                       for pf in passes)
        print(f"[Instrumental function: theory] theta = 0 (the rocking "
              f"minimum): releasing the angle deviation, starting it at "
              f"{start['mosaic_urad']:.1f} urad")
    final_free = passes[-1] if passes else THEORY_FREE_FIELDS
    _refuse_too_few_points(len(B), len(p) - len(fix_for(final_free)), data['regions'])

    def scan_Bs():
        """Map the starting point over B_s AND shift, once, before either is
        released.

        Two dimensions rather than one because the velocity zero is the
        parameter a user is least able to supply: B_s at least follows from the
        temperature, while shift depends on the drive calibration of that
        particular measurement. Mapping it removes the need to ask.

        It is affordable because shift only TRANSLATES the source, which
        sms_theory._physical_table now exploits: the dynamical shape is computed
        once per field and every shift reuses it (0.05 ms against 115 ms). So
        the grid costs one shape per B_s, not one per point -- the loops are
        ordered field-outer for exactly that reason -- and the whole map is
        about as expensive as the old 1-D scan.

        The best point becomes the starting value. Nothing is fixed; the
        following passes still fit both.
        """
        i_B = mod_p_len + THEORY_FREE_FIELDS.index('B_s')
        i_s = mod_p_len + THEORY_FREE_FIELDS.index('shift')
        lo_B, hi_B = THEORY_BOUNDS['B_s']
        lo_s, hi_s = THEORY_BOUNDS['shift']
        s0 = float(p[i_s])
        shifts = [s0] + [s0 + d for d in THEORY_SHIFT_SCAN
                         if lo_s <= s0 + d <= hi_s]

        trial = np.array(p, dtype=float)
        best = (float(p[i_B]), s0)
        best_chi = chi2_of(p)
        n = 1
        for B in ([float(p[i_B])]
                  + [b for b in THEORY_BS_SCAN if lo_B <= b <= hi_B]):
            trial[i_B] = B
            row = []
            for s in shifts:
                trial[i_s] = s
                c = chi2_of(trial)
                row.append(c)
                n += 1
                if c < best_chi:
                    best, best_chi = (B, s), c
            print(f"    B_s {B:5.2f}: best over shift {min(row):.4f} "
                  f"at {shifts[int(np.argmin(row))]:+.4f}")
        print(f"    start map: {n} points over {len(shifts)} shifts x "
              f"{len(set([float(p[i_B])] + list(THEORY_BS_SCAN)))} fields")
        if (best[0], best[1]) != (float(p[i_B]), s0):
            print(f"    start moved: B_s {p[i_B]:.4f} -> {best[0]:.4f} T, "
                  f"shift {s0:+.4f} -> {best[1]:+.4f} mm/s "
                  f"(chi2 -> {best_chi:.4f})")
            p[i_B], p[i_s] = best[0], best[1]

    def run_passes(p_start, quiet=False, scan=True):
        """The whole annealing schedule from one starting point."""
        nonlocal p, er, hi2, covariance_matrix, chi2
        p = np.array(p_start, dtype=float)
        # THE MAP COMES FIRST, before any pass. It used to run at the moment
        # B_s was released, i.e. after pass 1 had already fitted the shift --
        # which is useless when pass 1 is the thing that fails. Measured:
        # started 0.69 mm/s off in shift, pass 1 stalled at chi2 205 and every
        # point of the map then came back at ~202, so the map ranked noise. Run
        # first it sees the real surface and gives pass 1 somewhere sane to
        # begin.
        if scan:
            scan_Bs()
        for n_pass, pass_free in enumerate(passes, start=1):
            p, er, hi2, covariance_matrix, chi2 = mi.minimi_hi(
                INSSS, A, B, p, fix=fix_for(pass_free), bounds=bounds,
                tau0=0.0001, MI=THEORY_PASS_MI, MI2=THEORY_PASS_MI,
                eps=10 ** -6, fixCH=1, **links, **counts)
            if not quiet:
                print(f"[Instrumental function: theory] pass {n_pass} "
                      f"(free: {', '.join(pass_free)}): chi2 = {hi2:.4f}")
                for i, k in enumerate(THEORY_FREE_FIELDS):
                    held = '' if k in pass_free else '   (held)'
                    print(f"    {k:12s} = {p[mod_p_len + i]:+.5f}{held}")
            refresh_grid()
        return np.array(p), np.array(er), hi2, covariance_matrix, chi2

    # The B_s scan is a FIND tool. Find starts from built-in values that may be
    # a long way from this source, and one cheap 1-D map over the field is what
    # keeps it out of the 0.10 T collapse. REFINE already starts from a fitted
    # parameter set for this very spectrum, so a scan there is at best ten
    # wasted model evaluations and at worst harmful: it ranks candidates at the
    # START point rather than after fitting, so it can walk a converged answer
    # away from its own minimum. Refine goes straight to the schedule.
    # An interrupt keeps the BEST POINT REACHED SO FAR rather than throwing the
    # run away: the schedule improves monotonically, so whatever pass had
    # finished is a better instrumental function than the one it started from,
    # and the user can refine again from it.
    interrupted = False
    try:
        run_passes(p, scan=not refining)
    except FitInterrupted:
        interrupted = True
        print("[Instrumental function: theory] INTERRUPTED; keeping the best "
              "point reached so far")

    # B_s at its lower bound is not a fit, it is a trap: a source collapsed to a
    # single narrow line describes a smooth spectrum tolerably and LM cannot
    # climb back out, while the real minimum sits near 0.9 T with a chi2 half a
    # unit lower. The scan alone does not always avoid it, because it ranks
    # candidates at the START point rather than after fitting. So if the answer
    # came back at the bound, pay for one restart from a genuinely wide source
    # and keep whichever is better.
    i_B = mod_p_len + THEORY_FREE_FIELDS.index('B_s')
    lo_B = THEORY_BOUNDS['B_s'][0]
    if p[i_B] < lo_B * 1.5 or p[i_B] < 0.05:
        print(f"[Instrumental function: theory] B_s came back at its lower bound "
              f"({p[i_B]:.4f} T); restarting from a wide source")
        keep = (np.array(p), np.array(er), hi2, covariance_matrix, chi2)
        p2 = np.array(keep[0])
        p2[i_B] = 0.90
        # no scan on the restart either: p2 already carries the deliberate wide
        # starting field this recovery exists to try
        r = run_passes(p2, quiet=True, scan=False)
        if r[2] < keep[2]:
            print(f"    restart wins: chi2 {keep[2]:.4f} -> {r[2]:.4f}, "
                  f"B_s {keep[0][i_B]:.4f} -> {r[0][i_B]:.4f} T")
        else:
            p, er, hi2, covariance_matrix, chi2 = keep
            print(f"    restart rejected (chi2 {r[2]:.4f} vs {keep[2]:.4f})")

    # ESCALATION. The default schedule holds the angle deviation and the nuclear
    # amplitude scale: away from theta = 0 the first is degenerate with
    # gauss_fwhm (measured: removing it costs +0.0003 in chi2), and the second is
    # a property of the crystal that the 83-spectrum study already measured. If
    # the residual says otherwise, release them one at a time -- the cheaper,
    # more local explanation first -- and keep a step only when it actually pays.
    # An explicit ``free_fields`` overrides the schedule, so escalation is skipped
    # there: the caller has already said what should be free.
    if free_fields is None and hi2 > THEORY_ESCALATION_CHI2 and not interrupted:
        for extra in THEORY_ESCALATION:
            if extra in final_free:
                continue
            trial_free = tuple(final_free) + (extra,)
            print(f"[Instrumental function: theory] chi2 = {hi2:.4f} exceeds "
                  f"{THEORY_ESCALATION_CHI2}; trying with {extra} released")
            r = mi.minimi_hi(INSSS, A, B, np.array(p),
                             fix=fix_for(trial_free), bounds=bounds,
                             tau0=0.0001, MI=20, MI2=20, eps=10 ** -6, fixCH=1,
                             **links, **counts)
            gain = hi2 - r[2]
            val = r[0][mod_p_len + THEORY_FREE_FIELDS.index(extra)]
            lo_x, hi_x = THEORY_BOUNDS[extra]
            span = max(hi_x - lo_x, 1e-30)
            at_edge = (min(abs(val - lo_x), abs(val - hi_x)) / span
                       < THEORY_ESCALATION_EDGE)
            if at_edge:
                print(f"    rejected: {extra} ran to its bound "
                      f"({val:+.4f}); that is not a fit, whatever the chi2 "
                      f"({hi2:.4f} -> {r[2]:.4f})")
            elif gain > THEORY_ESCALATION_GAIN:
                print(f"    kept: chi2 {hi2:.4f} -> {r[2]:.4f}, "
                      f"{extra} = {val:+.4f}")
                p, er, hi2, covariance_matrix, chi2 = r
                final_free = trial_free
            else:
                print(f"    rejected: chi2 {hi2:.4f} -> {r[2]:.4f}, gain "
                      f"{gain:+.4f} below {THEORY_ESCALATION_GAIN}")
            if hi2 <= THEORY_ESCALATION_CHI2:
                break
        refresh_grid()

    # Final polish on the displayed integration grid, with the SAME parameters
    # free as the last pass -- not all of them, or a field the schedule
    # deliberately held would be released here without ever being annealed.
    JN = int(JN0)
    if not interrupted:
        try:
            p, er, hi2, covariance_matrix, chi2 = mi.minimi_hi(
                INSSS, A, B, p, fix=fix_for(final_free), bounds=bounds,
                tau0=0.0001, MI=20, MI2=20, eps=10 ** -6, fixCH=1, **links, **counts)
        except FitInterrupted:
            interrupted = True
            print("[Instrumental function: theory] INTERRUPTED during the "
                  "final polish; keeping the annealed point")
    if interrupted:
        if getattr(app, 'fit_cancel', None) is not None:
            app.fit_cancel.clear()
        app.set_status("Instrumental-function search interrupted; the best "
                       "point reached was kept", "orange")

    INS = make_ins(p[mod_p_len:])
    theory = {k: float(p[mod_p_len + i]) for i, k in enumerate(THEORY_FREE_FIELDS)}
    theory_err = {k: (float(er[mod_p_len + i]) if k in final_free else np.nan)
                  for i, k in enumerate(THEORY_FREE_FIELDS)}

    fwhm, centre, area = smst.ins_metrics(INS)
    print(f"[Instrumental function: theory] final deviance = {hi2:.4f}, chi2 = {chi2:.4f} "
          f"({time.time() - start_time:.1f} s)")
    print("[Instrumental function: theory] physical parameters:")
    for k in THEORY_FREE_FIELDS:
        if k in final_free:
            print(f"    {k:12s} = {theory[k]:+.5f} +- {theory_err[k]:.5f}")
        else:
            print(f"    {k:12s} = {theory[k]:+.5f}   (held fixed)")
    print("    held at their measured values: "
          + ", ".join(f"{k}={v}" for k, v in fixed.items()))
    print(f"    source FWHM   = {fwhm:.4f} mm/s = {fwhm / NAT_WIDTH:.2f} natural widths")
    print(f"    source centre = {centre:+.4f} mm/s   (first moment "
          f"{smst.ins_centroid(INS):+.4f} mm/s)")
    print(f"    x0 = {x0:.5f}, MulCo = {MulCo:.5f}")

    # theta and B_s both set the width, so report how correlated they came out
    corr = None
    if covariance_matrix is not None:
        try:
            held = set(np.asarray(fix_for(final_free), dtype=int).tolist())
            free_idx = [i for i in range(len(p)) if i not in held]
            it = free_idx.index(mod_p_len + THEORY_FREE_FIELDS.index('theta_urad'))
            ib = free_idx.index(mod_p_len + THEORY_FREE_FIELDS.index('B_s'))
            cv = np.asarray(covariance_matrix, dtype=float)
            corr = float(cv[it, ib] / np.sqrt(cv[it, it] * cv[ib, ib]))
            print(f"    correlation(theta, B_s) = {corr:+.3f}   (both set the "
                  f"width; |corr| near 1 means this spectrum does not separate them)")
        except Exception:
            corr = None

    # The fast closed-form equivalent, for reference: same E^-4 tails, no
    # dynamical-diffraction evaluation. Reported, not stored.
    rational = None
    try:
        rational, r_rms, r_max = smst.physical_to_rational(INS, n_terms=n_rational)
        print(f"[Instrumental function: theory] {n_rational}-term rational reduction: "
              f"rms {100 * r_rms:.2f} %, max {100 * r_max:.2f} % of the peak")
        print("    " + " ".join("%.6g" % v for v in smst.decode_rational(rational)))
    except Exception as e:
        print(f"[Instrumental function: theory] rational reduction failed: {e}")

    # The conventional stand-in that goes into INSexp.txt / #@INSexp, so the
    # Gaussian-sum description a reader without #@INSth sees still describes
    # THIS source. Its rms is the error such a reader inherits (and its tails are
    # Gaussian, where the real ones go as v^-4 -- that is the whole point).
    n_gauss = 3
    try:
        # "Set number of lines to reconstruct the instrumental function", clamped:
        # more than a handful of Gaussians on a shape this smooth is unstable and
        # buys nothing, and this is only a fallback representation.
        n_gauss = min(max(int(app.instrumental_number.text()), 1), 6)
    except Exception:
        pass
    gauss, g_rms, g_max = None, np.nan, np.nan
    try:
        gauss, g_rms, g_max = smst.physical_to_gaussians(INS, n_terms=n_gauss)
        print(f"[Instrumental function: theory] {n_gauss}-Gaussian conventional stand-in "
              f"for INSexp.txt: rms {100 * g_rms:.2f} %, max {100 * g_max:.2f} % "
              f"of the peak")
    except Exception as e:
        print(f"[Instrumental function: theory] could not build the Gaussian stand-in "
              f"({e}); INSexp.txt is left as it was")

    # every point, the excluded ones too
    F = INSSS(data['A'], p, data['lengths'], data['channel_windows'])
    JN_save = int(JN)
    JN = JN * HIRES_INTEGRATION_FACTOR
    F2 = INSSS(data['A'], p, data['lengths'], data['channel_windows'])
    JN = JN_save

    # Convergence of the transmission integral. The integration grid is uniform
    # in EE with E = MulCo*v + x0*MulCo + log((1+EE)/(1-EE)), which was chosen
    # for a compact, smooth sum of Gaussians. A theoretical source that is wide
    # AND structured -- two resolved peaks with a deep valley, which is what low
    # temperature near the Bragg peak gives -- needs many more points: measured
    # on this model, JN = 32 reaches 0.1 % of the dip depth at the usual
    # operating points (the same as the Gaussian sum), but the B_s ~ 2 T,
    # theta < 20 urad corner still has ~1 % error at JN = 512. Silently returning
    # an under-integrated fit would look like a bad instrumental function, so
    # say it out loud. Spectrum by spectrum: the counts of joined spectra differ.
    integ_err = np.nan
    ends = np.cumsum(data['lengths'] or [len(F)])[:-1]
    for F_k, F2_k in zip(np.split(F, ends), np.split(F2, ends)):
        span = float(np.max(F_k) - np.min(F_k))
        if span > 0:
            integ_err = np.nanmax([integ_err, float(np.max(np.abs(F2_k - F_k)) / span)])
    print(f"[Instrumental function: theory] integration check: the same model at "
          f"JN*{HIRES_INTEGRATION_FACTOR} differs by {100 * integ_err:.3f} % "
          f"of the dip depth (JN = {JN})")
    if np.isfinite(integ_err) and integ_err > 0.01:
        print(f"[Instrumental function: theory] WARNING: the transmission integral "
              f"is NOT converged at JN = {JN}. This source is wide and "
              f"structured; raise 'number of points for full transmission "
              f"integral' (Supp menu) until this falls below ~0.1 %, or the fit "
              f"is reporting quadrature error as instrumental-function error.")

    write_accurate_instrumental(app, INS)
    insexp_path = os.path.join(app.params_dir, 'INSexp.txt')
    # THE GAUSSIAN DESCRIPTION IS *NOT* OVERWRITTEN here any more.
    #
    # This used to write the best Gaussian-sum stand-in for the shape just
    # found, so that a reader which only knows #@INSexp still saw the same
    # source. That was reasonable when only one description was "current", and
    # it is destructive now: it replaced a Gaussian sum the user had fitted with
    # a derived stand-in, which is the mirror image of the conventional search
    # deleting INSth.txt. Both descriptions are kept independently so that
    # switching between them costs nothing and neither can be lost by running
    # the other search.
    #
    # A .dat converted afterwards carries only the description in use
    # (build_dat_metadata_lines), so neither store's state leaks into it as a
    # second opinion.
    if gauss is not None:
        print(f"[Instrumental function: theory] {len(gauss) // 3}-Gaussian "
              f"stand-in computed but NOT written: {insexp_path} holds the "
              f"user's own Gaussian description and is left alone")
    instrumental_int_path = os.path.join(app.params_dir, 'INSint.txt')
    with open(instrumental_int_path, "w") as f:
        f.write(str(MulCo) + ' ')
        f.write(str(x0) + ' ')
    print(f"[Instrumental function: theory] {smst.describe_ins(INS)}")

    # Pearson's chi2 as 'hi2' (nan when no pass finished), the reduced deviance
    # the fit minimised as 'deviance'
    return {
        'p': p,
        'er': er,
        'hi2': chi2,
        'deviance': hi2,
        'chi2_spread': chi2_spread(len(B), len(p) - len(fix_for(final_free))),
        'mod_p_len': mod_p_len,
        'x0': x0,
        'MulCo': MulCo,
        'G': None,
        'insexp_path': insexp_path,
        'mode': mode,
        'CMS_ch': 0,
        'A': data['A'],
        'B': data['B'],
        'F': F,
        'F2': F2,
        'file': os.path.basename(file),
        **_search_result_extras(data, request, model, fix_base, reference, covariance_matrix),
        'theory': theory,
        'theory_err': theory_err,
        'theory_fixed': fixed,
        'INS': INS,
        'rational': rational,
        'gaussian': gauss,
        'gaussian_rms': g_rms,
        'fwhm': fwhm,
        'centre': centre,
        'corr_theta_Bs': corr,
        'integration_error': integ_err,
    }
