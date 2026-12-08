"""Incident-beam polarization readout of the polarized ("thick") models.

Covers the two knobs added on top of the fully-polarized SMS assumption:

  (1) the ``sms_pol`` argument of ``TImod`` (the ``pol`` argument of ``TI``,
      GUI-editable via Supp -> "Set SMS polarization", default 0.98) -- the SMS beam
      may be partially polarized. The transmission is read out of the density
      matrix ``rho = diag((1+p)/2, (1-p)/2)``, so the spectrum must be the linear
      mix ``(1+p)/2 * [read (1,1)] + (1-p)/2 * [read (2,2)]``. p = 1 reproduces
      the original (1,1)-only readout.

  (2) A conventional radioactive source (CMS, ``Met == 1``) is unpolarized:
      ``rho = I/2`` -> half the trace of the transmission matrix, a FIXED 1:1
      mixture that ignores ``sms_pol`` entirely. This equals an SMS beam at
      p = 0, which is what makes thick models valid for a CMS source.

Pure NumPy/Numba path (``TImod`` called directly, single process) -- no Qt and
no multiprocessing pool; ``sms_pol`` is passed straight to the call.
"""
import numpy as np
import pytest

import syncmoss.models as m5

_E = np.linspace(-10.0, 10.0, 96)

# Anisotropic, genuinely thick components (off-axis orientation so the two
# polarization eigenchannels differ, i.e. [expm(-Sigma)]_11 != _22).
_THICK_CASES = {
    "Doublet":     [20.0, 0.0, 1.0, 0.098, 0.15, 50.0, 30.0, 1.0, 1.0],
    # Sextet: A=1 (single crystal) and Am=1 (fully magnetised, right after A) -> the
    # resolved sigma+- Faraday term is active, so the two polarization eigenchannels differ.
    "Sextet":      [20.0, 0.0, 0.0, 33.0, 0.098, 0.15, 50.0, 30.0, 1.0, 1.0, 0.0, 0.0, 0.0, 3.0],
    # Hamiltonian: a magnetised mosaic (A, Am, Ah are the last three columns);
    # (1, 1, 1) would be the single crystal, this is a partially ordered mosaic.
    # Its texture axis (theta_k, phi_h; columns 12, 13) is at h, the default of SMS.
    "Hamiltonian": [20.0, 0.0, 0.4, 33.0, 0.098, 0.15, 0.0, 20.0, 30.0, 40.0, 25.0, 35.0,
                    90.0, 0.0, 0.8, 0.7, 0.6],
}


def _compute(model, params, mett, pol, monkeypatch):
    """Per-energy absorber transmission C_a(E) for one thick component.

    ``mett`` selects the source (0 = SMS, 1 = CMS); ``pol`` is the SMS linear
    polarization degree, passed to ``TImod`` as ``sms_pol`` for this call.
    """
    return np.asarray(
        m5.TImod(_E, np.array(params, float), np.array([model]), _E, 0.0, 1.0,
                 np.array([]), [], [], Met=-1, Mett=mett, sms_pol=pol),
        dtype=float,
    )


@pytest.mark.parametrize("model", sorted(_THICK_CASES))
def test_sms_default_polarization_reads_11_element(model, monkeypatch):
    """p = 1 must reproduce the original (1,1)-only SMS readout."""
    params = _THICK_CASES[model]
    # Both entry points must default to the SHARED constant, not a stray literal.
    import inspect
    from syncmoss.constants import SMS_POL_DEFAULT
    assert SMS_POL_DEFAULT == 0.98, "realistic-beam default changed"
    assert inspect.signature(m5.TImod).parameters["sms_pol"].default == SMS_POL_DEFAULT
    assert inspect.signature(m5.TI).parameters["pol"].default == SMS_POL_DEFAULT
    # ... and computing at p = 1 is a plain (1,1) readout, in (0, 1].
    y = _compute(model, params, mett=0, pol=1.0, monkeypatch=monkeypatch)
    assert np.all(np.isfinite(y))
    assert np.all(y > 0.0) and np.all(y <= 1.0 + 1e-9)


@pytest.mark.parametrize("model", sorted(_THICK_CASES))
def test_sms_partial_polarization_is_density_matrix_mix(model, monkeypatch):
    """C_a(p) == (1+p)/2 * C_a(read 11) + (1-p)/2 * C_a(read 22)."""
    params = _THICK_CASES[model]
    y_read11 = _compute(model, params, mett=0, pol=1.0, monkeypatch=monkeypatch)   # rho = diag(1,0)
    y_read22 = _compute(model, params, mett=0, pol=-1.0, monkeypatch=monkeypatch)  # rho = diag(0,1)
    # Off-axis anisotropy: the two eigenchannels really do differ.
    assert np.max(np.abs(y_read11 - y_read22)) > 1e-3
    for p in (0.0, 0.3, 0.7, 0.98):
        y = _compute(model, params, mett=0, pol=p, monkeypatch=monkeypatch)
        expected = 0.5 * (1.0 + p) * y_read11 + 0.5 * (1.0 - p) * y_read22
        assert np.allclose(y, expected, rtol=1e-9, atol=1e-11), (
            f"{model}: partial-polarization readout is not the density-matrix mix at p={p}"
        )


@pytest.mark.parametrize("model", sorted(_THICK_CASES))
def test_cms_is_fixed_half_trace(model, monkeypatch):
    """CMS (Met==1) reads half the trace, equals SMS at p=0, and ignores the knob."""
    params = _THICK_CASES[model]
    y_sms_unpol = _compute(model, params, mett=0, pol=0.0, monkeypatch=monkeypatch)   # SMS p=0
    y_cms = _compute(model, params, mett=1, pol=1.0, monkeypatch=monkeypatch)         # CMS, knob "fully polarized"
    y_cms_other = _compute(model, params, mett=1, pol=0.3, monkeypatch=monkeypatch)   # CMS, other knob value

    assert np.all(np.isfinite(y_cms))
    assert np.all(y_cms > 0.0) and np.all(y_cms <= 1.0 + 1e-9)
    # CMS is a fixed 1:1 mixture -> unaffected by SMS_LINEAR_POLARIZATION.
    assert np.allclose(y_cms, y_cms_other, rtol=1e-12, atol=1e-13), f"{model}: CMS must ignore the SMS knob"
    # ... and it equals the unpolarized SMS limit (both are the half-trace of the
    # SAME Sigma). For the Hamiltonian that holds because its axis is at h here:
    # CMS reads alpha_k from a zero half a turn about h away from the SMS one, and
    # a half turn of the sample about h (e2 and k reversed) is not seen. Before
    # 2026-12-08 CMS left alpha_k out and differed.
    assert np.allclose(y_cms, y_sms_unpol, rtol=1e-9, atol=1e-11), f"{model}: CMS != SMS(p=0)"
    # ... and genuinely differs from the fully-polarized SMS readout.
    y_sms_pol = _compute(model, params, mett=0, pol=1.0, monkeypatch=monkeypatch)
    assert np.max(np.abs(y_cms - y_sms_pol)) > 1e-3, f"{model}: CMS should differ from fully-polarized SMS"


def test_cms_readout_independent_of_azimuth(monkeypatch):
    """For the matrix-based thick models an unpolarized (CMS) source cannot sense
    the azimuth phi_h: the half-trace depends only on the polar angle theta_k.

    (This is the azimuthal-immateriality of an unpolarized source. Hamiltonian is
    different: under CMS, with the axis along the beam, its (theta, phi) are the
    beam direction k in the crystal frame, so BOTH angles are physical; what
    drops out is alpha_k, together with phi_h -- see
    test_cms_hamilton_alone_sees_alfak_only_with_phih.)"""
    # Sextet: columns 6, 7 are theta_k, phi_h.
    base = list(_THICK_CASES["Sextet"])
    ref = _compute("Sextet", base, mett=1, pol=1.0, monkeypatch=monkeypatch)
    for phi_h in (0.0, 90.0, 200.0, -45.0):
        p = list(base)
        p[7] = phi_h
        y = _compute("Sextet", p, mett=1, pol=1.0, monkeypatch=monkeypatch)
        assert np.allclose(y, ref, rtol=1e-9, atol=1e-11), (
            f"CMS readout must not depend on the azimuth phi_h (deviated at phi_h={phi_h})"
        )


def test_cms_hamilton_alone_sees_alfak_only_with_phih(monkeypatch):
    """An unpolarized (CMS) source does not see the sample turned about the beam.
    One Hamiltonian row alone therefore sees alpha_k (column 11) and phi_h (13)
    only as alpha_k + phi_h -- turning its axis about the beam is turning the
    crystal about the axis -- and with the axis along the beam neither of them;
    theta, phi (9, 10) do count. Under SMS alpha_k alone is a genuine observable
    (it mixes the two polarization channels through the thick sample)."""
    base = list(_THICK_CASES["Hamiltonian"])         # its axis at h: across the beam
    along = base[:12] + [0.0, 0.0] + base[14:]        # the same row, axis along the beam
    cms_ref = _compute("Hamiltonian", base, mett=1, pol=1.0, monkeypatch=monkeypatch)
    along_ref = _compute("Hamiltonian", along, mett=1, pol=1.0, monkeypatch=monkeypatch)
    sms_ref = _compute("Hamiltonian", base, mett=0, pol=1.0, monkeypatch=monkeypatch)
    cms_moved = sms_moved = False
    for d in (90.0, 123.0, -60.0):
        turned, axis_turned, along_turned = list(base), list(base), list(along)
        turned[11] += d
        axis_turned[13] += d
        along_turned[11] += d
        y_cms = _compute("Hamiltonian", turned, mett=1, pol=1.0, monkeypatch=monkeypatch)
        y_axis = _compute("Hamiltonian", axis_turned, mett=1, pol=1.0, monkeypatch=monkeypatch)
        assert np.allclose(y_cms, y_axis, rtol=1e-12, atol=1e-13), f"alpha_k + {d} != phi_h + {d}"
        y_along = _compute("Hamiltonian", along_turned, mett=1, pol=1.0, monkeypatch=monkeypatch)
        assert np.allclose(y_along, along_ref, rtol=1e-12, atol=1e-13), (
            f"axis along the beam: alpha_k must do nothing (deviated at alpha_k + {d})"
        )
        cms_moved |= not np.allclose(y_cms, cms_ref, rtol=1e-9, atol=1e-11)
        y_sms = _compute("Hamiltonian", turned, mett=0, pol=1.0, monkeypatch=monkeypatch)
        sms_moved |= not np.allclose(y_sms, sms_ref, rtol=1e-9, atol=1e-11)
    assert cms_moved, "axis across the beam: alpha_k + phi_h turns the crystal about it and counts"
    assert sms_moved, "SMS Hamiltonian should depend on alpha_k (a genuine observable)"
    phi_moved = list(along)
    phi_moved[10] += 30.0
    y_phi = _compute("Hamiltonian", phi_moved, mett=1, pol=1.0, monkeypatch=monkeypatch)
    assert not np.allclose(y_phi, along_ref, rtol=1e-9, atol=1e-11), "theta, phi (the beam in the EFG frame) count"


def _compute_multi(model_list, params, mett, pol, monkeypatch):
    """Per-energy transmission for a multi-component stack (model given as a list,
    so 'Layer' markers are honoured)."""
    return np.asarray(
        m5.TImod(_E, np.array(params, float), np.array(model_list), _E, 0.0, 1.0,
                 np.array([]), [], [], Met=-1, Mett=mett, sms_pol=pol),
        dtype=float,
    )


# Two genuinely thick, anisotropic components to stack (I=20, A=1 -> strong
# non-commutativity between the two 2x2 amplitude operators). The Sextet also has
# Am=1 (magnetised single crystal, right after A), so its sigma+- Faraday term is present.
_DOUBLET = [20.0, 0.0, 1.0, 0.098, 0.15, 50.0, 30.0, 1.0, 1.0]
_SEXTET = [20.0, 0.0, 0.0, 33.0, 0.098, 0.15, 50.0, 30.0, 1.0, 1.0, 0.0, 0.0, 0.0, 3.0]


def test_same_layer_order_is_invisible(monkeypatch):
    """Within ONE layer the cross-section matrices ADD, and addition commutes, so
    the component order inside a layer never changes the spectrum -- for SMS or
    CMS. (No 'Layer' marker between the two components.)"""
    for mett in (0, 1):
        y_ds = _compute_multi(["Doublet", "Sextet"], _DOUBLET + _SEXTET, mett, 1.0, monkeypatch)
        y_sd = _compute_multi(["Sextet", "Doublet"], _SEXTET + _DOUBLET, mett, 1.0, monkeypatch)
        assert np.allclose(y_ds, y_sd, rtol=1e-11, atol=1e-13), (
            f"same-layer component order must not matter (mett={mett})"
        )


def test_layer_order_visible_to_sms_not_cms(monkeypatch):
    """Across a 'Layer' boundary the beam AMPLITUDE is propagated (expm(-Smat/2)
    per layer, non-commuting), so a POLARIZED (SMS) source sees the layer order,
    while an UNPOLARIZED (CMS) source cannot (its half-trace is cyclic-invariant).
    This is the whole point of the amplitude-formalism readout."""
    ab = ["Doublet", "Layer", "Sextet"]
    ba = ["Sextet", "Layer", "Doublet"]
    p_ab = _DOUBLET + _SEXTET
    p_ba = _SEXTET + _DOUBLET

    # SMS: order is physical -> the two stackings differ.
    y_ab_sms = _compute_multi(ab, p_ab, mett=0, pol=1.0, monkeypatch=monkeypatch)
    y_ba_sms = _compute_multi(ba, p_ba, mett=0, pol=1.0, monkeypatch=monkeypatch)
    assert np.all(np.isfinite(y_ab_sms)) and np.all((0 < y_ab_sms) & (y_ab_sms <= 1 + 1e-9))
    assert np.max(np.abs(y_ab_sms - y_ba_sms)) > 1e-3, (
        "SMS: swapping two thick layers must change the spectrum (order is physical)"
    )

    # CMS: unpolarized source is blind to the order (fixed rho = I/2).
    y_ab_cms = _compute_multi(ab, p_ab, mett=1, pol=1.0, monkeypatch=monkeypatch)
    y_ba_cms = _compute_multi(ba, p_ba, mett=1, pol=1.0, monkeypatch=monkeypatch)
    assert np.allclose(y_ab_cms, y_ba_cms, rtol=1e-9, atol=1e-11), (
        "CMS: an unpolarized source cannot see the layer order (half-trace is cyclic)"
    )


def test_scalar_model_unaffected_by_polarization(monkeypatch):
    """An isotropic model (Singlet) has no polarization matrix, so the knob and
    the CMS branch leave it untouched (regression guard for the readout change).
    Singlet is the only component with no polarized form after the merge."""
    params = [1.0, 0.0, 0.098, 0.1]  # Singlet: T, delta, L, G
    y_ref = _compute("Singlet", params, mett=0, pol=1.0, monkeypatch=monkeypatch)
    for mett, pol in ((0, 0.0), (0, 0.5), (1, 1.0)):
        y = _compute("Singlet", params, mett=mett, pol=pol, monkeypatch=monkeypatch)
        assert np.array_equal(y, y_ref), "isotropic model must not depend on polarization/source readout"
