# -*- coding: utf-8 -*-
"""
model_calibration.py -- Calibrate -> "Start calibration from model": the
velocity axis of a drive from the raw spectrum of a reference absorber whose
model is set in the parameters table.

Calibration.py's procedure with its alpha-Fe reference replaced by the table's
model. Calibration.py's are the phase of the recording from the two
half-sweeps, the drive curves (Calibration.sine_drive, triangle_drive), the
parabolic count distortion (Calibration.distortion_start), the final global
fit by the Poisson likelihood, the folding, the fold offset and
Calibration.dat. What the user gives takes the place of what Calibration.py
searches for: the approximate velocity range (the drive's amplitude and
centre, which Calibration.py guesses from pairs of alpha-Fe lines on the
deepest dips), the sweep direction and the waveform (which Calibration.py
chooses by chi-square).

The steps:

1. the raw counts and the phase of the recording (Calibration);
2. the drive from the range, the direction and the waveform -- what the
   preview draws (preview);
3. the drive's amplitude and centre fitted to the counts, the model as the
   table holds it (its Ns at the counts' level and free): where the final fit
   starts. Nothing is read off particular dips -- the model may be any set of
   lines, overlapping, of nearly equal depths, with parameters free in ranges
   -- the whole spectrum against the whole model decides;
4. the distortion's start from the two half-sweeps (Calibration);
5. the final fit: the table's free parameters, the drive and the distortion
   together, the table's fixed ones held (the reference's centre shift,
   quadrupole splitting and field are the user's to fix; a Recon's weights
   stay the table's);
6. folding, the fold offset and Calibration.dat in Calibration.py's format.

Step 3 is local, as every fit here is: the range given must be near enough
for the model's lines to overlap the spectrum's -- what the preview shows.

The zero, as in Calibration.py. The drive's shift is a parameter of the fit,
the reference's centre shift held: the axis is placed so that the reference
shows the table's value. Then, for an SMS, Calibration.py's gauge: the folded
axis takes the first moment c of the instrumental function
(sms_theory.ins_centroid), and the window moves the function by -c
(instrumental_io.recentre_instrumental_after_calibration). Moving the source
by d and moving the axis by d are the same transformation of the transmission
integral, so the pair leaves every fit unchanged; what it fixes is the
convention -- the source's centre of gravity at zero, so the next
instrumental-function search and the next calibration agree on where zero is.
A CMS line is centred by construction: there is nothing to move.

The model is computed as a fit computes it: models.TI with the window's JN,
its instrumental function (CMS or SMS), its SMS polarization. The source is
prepared here for a raw sweep as Calibration.py prepares it: the CMS cosine
smearing about the middle of the range, and with the window's channel average
on, every raw channel averaged over the velocities the drive being fitted runs
through in it (Calibration._raw_drive, models.channel_widths).

Everything but Reference is free of the program's model: SYNCisot's
calibration (isot_calibration, branch syncisot) takes the same steps with a
Reference of its own.
"""
import numpy as np

import syncmoss.Calibration as cal
import syncmoss.minimi_lib as mi
import syncmoss.models as m5
import syncmoss.sms_theory as smst
from syncmoss.constants import NAT_WIDTH
from syncmoss.fitting_io import create_subspectra, fixed_parameters, start_vector
from syncmoss.instrumental_io import compute_norm
from syncmoss.models import FitInterrupted
from syncmoss.models_positions import mod_pos
from syncmoss.spectrum_io import ns_for_background

# The waveforms, as Calibration numbers them (method; Calibration.dat writes
# 'sin' and 'lin')
SINE, TRIANGLE = 0, 1
WAVEFORM_NAMES = {SINE: 'sine', TRIANGLE: 'triangle'}

# The drive's parameters (3) and the distortion's (5), after the table's in
# the final fit's vector
_DRIVE, _DISTORTION = 3, 5

# The source classes (models.TImod's Met)
CMS, SMS = 1, 0

# Two lines count as resolved -- each tells the scale apart -- when they lie
# farther apart than the narrowest line: the natural source line on the
# natural absorber line
RESOLUTION = 2 * NAT_WIDTH


def raw_counts(path):
    """The counts of a raw spectrum, channel by channel (Calibration's reader:
    .mca, .cmca, .ws5, .w98, .moe, .m1, .mcs)."""
    return cal._load_raw_counts(path)


def drive_curve(waveform, n_ch):
    """``velocity(channels, drive)`` of the waveform over *n_ch* channels."""
    if waveform == SINE:
        return lambda x, p: cal.sine_drive(x, p, n_ch)
    return lambda x, p: cal.triangle_drive(x, p, n_ch)


def drive_from(waveform, n_ch, phase, amplitude, centre):
    """The drive's three parameters for a velocity *amplitude* about *centre*
    (mm/s): *amplitude* signed, positive when the recording starts at the
    maximum (the window's 'up-down', Calibration's Vel_start 1); *phase*, the
    channels between the drive and the recording
    (Calibration._detect_phase_offset), entering as Calibration's coarse
    search takes it."""
    if waveform == SINE:
        # sine_drive's peak is p[0] * n_ch/pi * sin(pi/n_ch)
        return np.array([amplitude * np.pi / (n_ch * np.sin(np.pi / n_ch)), np.pi / n_ch * phase, centre])
    # a ramp from centre + amplitude to centre - amplitude over half the channels
    step = 4.0 * amplitude / n_ch
    return np.array([centre + amplitude, centre + amplitude - step * phase / 2, step])


def start_drive(waveform, n_ch, phase, velocity_range, vel_start):
    """The drive the user gives: the velocity runs over *velocity_range*,
    ``(lowest, highest)`` mm/s; *vel_start* 1 starts the recording at the
    maximum, 0 at the minimum."""
    low, high = velocity_range
    amplitude = 0.5 * (high - low)
    return drive_from(waveform, n_ch, phase, amplitude if vel_start == 1 else -amplitude, 0.5 * (high + low))


def amplitude_of(waveform, drive, n_ch):
    """The drive's velocity amplitude around its centre, signed: positive when
    the recording starts at the maximum (*vel_start* 1)."""
    if waveform == SINE:
        return float(drive[0]) * n_ch / np.pi * np.sin(np.pi / n_ch)
    return float(drive[2]) * n_ch / 4


def centre_of(waveform, drive, n_ch):
    """The velocity the drive swings around, mm/s (the sine's source shift,
    the middle of the triangle's first ramp)."""
    if waveform == SINE:
        return float(drive[2])
    return float(drive[0]) - float(drive[2]) * n_ch / 4


def half_sweeps(waveform, n_ch):
    """Masks of the two half-sweeps the distortion takes, as Calibration's final
    models split them: the first half of the channels for a sine; a
    triangle's first ramp, its turning channel included."""
    channels = np.arange(n_ch, dtype=float)
    first = channels < int(n_ch / 2) if waveform == SINE else channels <= int(n_ch / 2)
    return first.astype(float), (~first).astype(float)


def distortion(channels, d, first, second):
    """The parabolic count distortion of the two half-sweeps (Calibration's
    final models): d = centre, curvature, offset of the first; centre,
    curvature of the second."""
    return (d[1] * (d[0] - channels) ** 2 + d[2]) * first + (d[4] * (d[3] - channels) ** 2) * second


class Reference:
    """The reference absorber: the table's model as a fit takes it
    (fitting_io.read_fit_inputs), and what computes its counts on a raw axis
    as a fit does (models.TI) -- the window's instrumental function
    (resolve_instrumental_for_file's: CMS or SMS), JN, the pool, the SMS
    polarization and whether every channel is averaged over the velocities
    the drive runs through in it (the window's channel average, as
    Calibration.py takes it)."""

    def __init__(self, inputs, instrument, JN, pool, pol, channel_average=False):
        self.inputs = inputs
        self.instrument = instrument
        self.JN = int(JN)
        self.pool = pool
        self.pol = pol
        self.channel_average = channel_average
        # the source's Norm where it is the same at every velocity (no
        # smearing: no cosine smearing, no channel average) -- Calibration.py's
        # Norm, prepared once
        self.norm = compute_norm(pool, self.JN, instrument)

    def source(self, v, average=True):
        """``(Norm, smearing)`` of models.TI for the raw axis *v*, as
        Calibration.py prepares them: a CMS cosine smearing starts where the
        drive is at rest, the middle of its range, and -- with the channel
        average, unless *average* is False -- every channel is as wide as the
        drive fitted to *v* makes it (Calibration._raw_drive,
        models.channel_widths)."""
        mp = self.instrument
        widths = m5.channel_widths(v, cal._raw_drive(v)) if self.channel_average and average else None
        smearing = m5.source_smearing(self.pool, v, self.JN, mp['MulCo'], mp['INS'], mp['Met'], mp.get('dtheta', 0.0),
                                      0.5 * (float(np.min(v)) + float(np.max(v))), mp.get('r_ratio', 0.0),
                                      channel_widths=widths, x0=mp['x0'])
        if smearing is None:
            return self.norm, None
        return compute_norm(self.pool, self.JN, mp, v, smearing), smearing

    def counts(self, v, p, source):
        """The counts of the model with parameters *p* at the velocities *v*,
        *source* prepared for them (Reference.source)."""
        norm, smearing = source
        inputs, mp = self.inputs, self.instrument
        return np.asarray(m5.TI(v, p, inputs['model'], self.JN, self.pool, mp['x0'], mp['MulCo'], mp['INS'],
                                inputs['Distri'], inputs['Cor'], Met=mp['Met'], Norm=norm, pol=self.pol,
                                Recon=inputs['Recon'], smearing=smearing), dtype=float)

    def line_positions(self, p):
        """The model's line positions, mm/s, one each, sorted: every
        component's, as the plot marks them (models_positions.mod_pos); a
        distributed component's at its own parameters' values."""
        inputs = self.inputs
        Ps, Psm, _Distri, _Cor, _Di, _Co = create_subspectra(inputs['model'], inputs['Distri'], inputs['Cor'], p)
        positions = []
        for ps, names in zip(Ps, Psm):
            own = [name for name in names if name not in ('Distr', 'Corr', 'Recon')]
            for lines in mod_pos(ps, own, self.instrument['INS'], Met=self.instrument['Met']):
                positions.extend(float(x) for x in lines)
        return np.unique(np.round(positions, 12))

    def resolved_lines(self, p):
        """How many of the model's lines lie more than RESOLUTION apart: the
        scale of the axis needs two."""
        positions = self.line_positions(p)
        if positions.size == 0:
            return 0
        return 1 + int(np.sum(np.diff(positions) > RESOLUTION))

    def instrumental_shift(self):
        """What Calibration.py adds to a calibrated axis (step 11): the first
        moment of an SMS instrumental function (sms_theory's ins_centroid),
        the shift the source gives every line; 0 for a CMS, whose line is
        centred by construction."""
        if int(self.instrument['Met']) != SMS:
            return 0.0
        return float(smst.ins_centroid(np.atleast_1d(np.asarray(self.instrument['INS'], dtype=float))))


def counts_level(counts):
    """Where the counts are off the lines, as Calibration starts its baseline:
    the maximum less two standard deviations."""
    top = float(np.max(counts))
    return top - 2 * np.sqrt(top)


def refusal(reference, p):
    """Why the table's model cannot be a reference, or None."""
    model = reference.inputs['model']
    if not model:
        return "set the reference absorber's model in the table"
    if 'Nbaseline' in model:
        return "the reference is one spectrum: remove the Nbaseline rows"
    if reference.resolved_lines(p) < 2:
        return ("the model has fewer than two resolved lines: the velocity scale needs two lines "
                "of known positions")
    return None


def _start(counts, reference):
    """The table's start (fitting_io.start_vector: its links and Expressions
    applied), its Ns at the raw counts' level as Calibration starts it -- Ns +
    Nnr at counts_level (ns_for_background) -- unless Ns is a link."""
    inputs = reference.inputs
    p = np.array(inputs['p'], dtype=float)
    if 0 not in inputs['con1']:
        p[0] = ns_for_background(counts_level(counts), p, inputs['con1'], inputs['con2'], inputs['con3'])
    return start_vector(dict(inputs, p=p))


def _halves(counts):
    """The two half-sweeps of the raw counts, of equal length (Calibration)."""
    n_ch = counts.size
    half1 = counts[:int(n_ch / 2)]
    half2 = counts[int(n_ch / 2):]
    if len(half2) > len(half1):
        half2 = half2[1:]
    return half1, half2


def preview(counts, reference, waveform, velocity_range, vel_start):
    """What the user's settings imply, before any fit: ``(channels, velocity,
    model)`` -- the axis of the drive as given and the model's counts on it,
    the table's values with Ns at the counts' level."""
    counts = np.asarray(counts, dtype=float)
    n_ch = counts.size
    channels = np.arange(n_ch, dtype=float)
    half1, half2 = _halves(counts)
    drive = start_drive(waveform, n_ch, cal._detect_phase_offset(half1, half2), velocity_range, vel_start)
    velocity = drive_curve(waveform, n_ch)(channels, drive)
    p0, _confu = _start(counts, reference)
    return channels, velocity, reference.counts(velocity, p0, reference.source(velocity))


def calibrate(counts, reference, waveform, velocity_range, vel_start, cancel=None, log=print):
    """The calibration of the raw *counts* against *reference*: steps 1-5 of
    the module's notes; *velocity_range* is ``(lowest, highest)`` mm/s.
    Returns a dict: 'velocity' (channel by channel), 'drive' (its three
    parameters), 'parameters' (the reference's, fitted), 'deviance' (the final
    fit's, per degree of freedom), 'fit' (the counts of the final model),
    'waveform'. Raises FitInterrupted when *cancel* (an Event) is set; *log*
    gets the progress."""
    counts = np.asarray(counts, dtype=float)
    n_ch = counts.size
    channels = np.arange(n_ch, dtype=float)
    inputs = reference.inputs
    fix = fixed_parameters(inputs)
    bounds = np.asarray(inputs['bounds'], dtype=float)
    Expr, NExpr = inputs['Expr'], inputs['NExpr']
    velocity_of = drive_curve(waveform, n_ch)

    def check():
        if cancel is not None and cancel.is_set():
            raise FitInterrupted()

    # 1-2: the phase, the drive as given
    half1, half2 = _halves(counts)
    phase = cal._detect_phase_offset(half1, half2)
    given = start_drive(waveform, n_ch, phase, velocity_range, vel_start)
    p0, confu = _start(counts, reference)
    L = p0.size
    log(f"[Calibration] phase {phase} channels; {WAVEFORM_NAMES[waveform]}, "
        f"{velocity_range[0]:g} to {velocity_range[1]:g} mm/s")

    # 3: the drive's amplitude and centre fitted, the model as the table holds
    # it but its Ns (free unless it is a link): q = table, amplitude, centre.
    # No channel average here: this only places the final fit's start, and a
    # channel's box moves no line
    def on_drive(_x, q):
        check()
        v = velocity_of(channels, drive_from(waveform, n_ch, phase, q[L], q[L + 1]))
        return reference.counts(v, q[:L], reference.source(v, average=False))

    amplitude = amplitude_of(waveform, given, n_ch)
    held = np.array([i for i in range(L) if i != 0 or 0 in inputs['con1']], dtype=int)
    sign_bounds = [0.0, np.inf] if amplitude > 0 else [-np.inf, 0.0]
    stage = mi.minimi_hi(
        on_drive, channels, counts, np.concatenate((p0, [amplitude, centre_of(waveform, given, n_ch)])),
        fix=held, confu=confu,
        bounds=np.concatenate((bounds, [[sign_bounds[0], -np.inf], [sign_bounds[1], np.inf]]), axis=1),
        Expr=Expr, NExpr=NExpr, MI=20, MI2=10, weights='P')
    drive = drive_from(waveform, n_ch, phase, stage[0][L], stage[0][L + 1])
    p_start = np.array(stage[0][:L])
    log(f"[Calibration] amplitude {stage[0][L]:+.4f} mm/s about {stage[0][L + 1]:+.4f} mm/s, "
        f"deviance {stage[2]:.3f}")

    # 4-5: the distortion's start; the final fit of the table's free
    # parameters, the drive and the distortion together
    first, second = half_sweeps(waveform, n_ch)
    start = np.concatenate((p_start, drive, cal.distortion_start(half1, half2, channels, n_ch)))

    def final_counts(vectors):
        """The final model of several vectors -- a Jacobian's columns -- with
        one source per drive among them: the columns of every parameter but
        the drive's share the point's drive, so its source (fitting_io's
        batch_eval groups the Recon variants the same way). Nothing is kept
        from one call to the next."""
        out = [None] * len(vectors)
        groups = {}
        for j, q in enumerate(vectors):
            groups.setdefault(np.asarray(q[L:L + _DRIVE], dtype=float).tobytes(), []).append(j)
        for indices in groups.values():
            check()
            v = velocity_of(channels, vectors[indices[0]][L:L + _DRIVE])
            source = reference.source(v)
            for j in indices:
                q = vectors[j]
                out[j] = reference.counts(v, q[:L], source) + distortion(channels, q[L + _DRIVE:], first, second)
        return out

    def final_model(_x, q):
        return final_counts([q])[0]

    free_tail = np.array([[-np.inf] * (_DRIVE + _DISTORTION), [np.inf] * (_DRIVE + _DISTORTION)])
    q, _errors, deviance, _covariance, _chi2 = mi.minimi_hi(
        final_model, channels, counts, start, fix=fix, confu=confu,
        bounds=np.concatenate((bounds, free_tail), axis=1), Expr=Expr, NExpr=NExpr,
        MI=20, MI2=20, eps=10 ** -6, weights='P', batch_eval=final_counts)
    log(f"[Calibration] final fit: deviance {deviance:.3f}")
    return {'velocity': velocity_of(channels, q[L:L + _DRIVE]), 'drive': np.array(q[L:L + _DRIVE]),
            'parameters': np.array(q[:L]), 'deviance': float(deviance),
            'fit': np.asarray(final_model(channels, q), dtype=float), 'waveform': waveform}


def fold(counts, fit, velocity, drive, waveform):
    """A raw spectrum and its fit folded as Calibration folds them, the two
    visits of every velocity summed: ``(velocity, counts, fit, n1, n2)``, the
    last two the raw channels of the fold window."""
    if waveform == SINE:
        v_folded, data_folded, fit_folded, _residual, n1, n2 = cal._fold_sinusoidal(velocity, counts, fit, drive[2])
    else:
        v_folded, data_folded, fit_folded, _residual, n1, n2 = cal._fold_triangular(velocity, counts, fit, drive)
    return v_folded, data_folded, fit_folded, n1, n2


def fold_and_write(counts, result, out_dir, shift=0.0):
    """Fold the two visits of every velocity (Calibration's folds), find the
    fold offset and write Calibration.dat into *out_dir* in Calibration.py's
    format, the folded velocities moved by *shift* -- Calibration.py's gauge
    (Reference.instrumental_shift): the axis takes the SMS instrumental
    function's first moment, and the caller re-centres the function
    (instrumental_io.recentre_instrumental_after_calibration). Returns
    ``(velocity, counts, fit)`` folded, and the fold offset."""
    counts = np.asarray(counts, dtype=float)
    v_axis, drive = result['velocity'], result['drive']
    v_folded, data_folded, fit_folded, n1, n2 = fold(counts, result['fit'][:counts.size], v_axis, drive,
                                                     result['waveform'])
    v_folded = v_folded + shift
    fold_offset = cal._fold_offset(v_axis, result['waveform'], drive)
    cal._write_calibration_dat(out_dir, result['waveform'], n1, n2, v_folded, data_folded, fold_offset)
    return (v_folded, data_folded, fit_folded), fold_offset
