"""Backward-compatibility helpers for the model merge (thin + polarized "thick"
-> a single polarized model per component type).

Historically each fittable component came in two flavours: a scalar ("thin")
model with a line-asymmetry parameter ``A``, and a polarized ("thick") twin in
which that asymmetry was replaced by the orientation angles ``theta_k, phi_h``
plus a uniaxial (fiber) texture order parameter ``A``. The two have now been
merged: the plain names (``Doublet``, ``Sextet``, ...) ARE the polarized model,
and the ``_(thick)`` suffix is gone.

This module exists for ONE job: opening a model file (``.mdl``) that was saved
before the merge and turning each pre-merge component row into the new polarized
layout (:func:`upgrade_mdl_row`), plus mapping any ``_(thick)`` model name to its
current plain name (:func:`normalize_legacy_model_name`). Everything else in the
codebase now stores the polarized layout natively -- the built-in ``Be`` /
``KB_nano`` presets ship in ``Be.txt`` / ``KB.txt`` as 9-value polarized doublets,
and the internal calibration / instrumental-function fits build the polarized
arrays directly -- so no runtime conversion shim is used anywhere else.

The upgrade applies the SAME transform the presets/data files were converted with:

  * insert ``theta_k = 90`` and ``phi_h = 0`` where the scalar asymmetry used to
    be, and
  * replace the scalar asymmetry ``A`` with the texture order parameter
    ``A_new = f(A)`` (see :func:`a_scalar_to_texture`);
  * the Faraday-active models (``Sextet``, ``MDGD``, ``Relax_2S``) additionally
    gain a magnetic polar-order parameter ``Am = 0`` immediately after ``A``
    (unmagnetised, so the sigma+- lines keep their Faraday-averaged form, matching
    pre-Am files);
  * the two Hamiltonian components were merged into the mosaic textured
    ``Hamiltonian`` (see :data:`_HAMILTONIAN_UPGRADES`): ``Hamilton_pc``
    (9 params, random powder) and ``Hamilton_mc`` (single crystal, 11 params
    before it gained ``alpha_k``, 12 after) are renamed and padded out to the
    17-parameter layout with the order parameters that reproduce them exactly;
    the 15-parameter ``Hamiltonian`` of before its texture axis was free gains
    that axis, ``theta_k, phi_h``, between ``alpha_k`` and ``A, Am, Ah``, set to
    the axis its angles were read from (h for SMS, the beam k for CMS);
  * ``ASM`` additionally gained a trailing cycloid-plane angle ``omega`` (both from
    the pre-merge scalar layout AND from the pre-omega polarized layout). It is
    appended set to ``omega_0(theta_k, phi_h)`` -- the angle that reproduces the
    old (plane-contains-h) geometry, up to the exact full-period symmetrization
    that the new ASM applies (see :func:`_asm_omega0` and ``models.TImod``);
  * ``ASM``'s anharmonicity ``m`` became ``P(m)`` (2026-11, see
    :func:`asm_p_of_m`): a row that does not carry ``ASM_P_NAME`` in the name
    field of that slot holds ``m``, whose value and bounds are converted exactly.

The asymmetry->texture map ``f`` is the cubic through the three points the old
scalar defaults map onto in the new parametrisation:
``A = 0 -> -0.25``, ``A = 0.5 -> 0`` (random powder / scalar limit), ``A = 1 -> 1``
(single crystal). It is deliberately approximate -- there is no exact conversion
between a line-intensity asymmetry and a texture order parameter -- but it is
chosen to be monotonic on ``[0, 1]`` and to keep the new ``A`` inside ``[-0.25, 1]``
(so it never leaves the valid texture range ``[-0.5, 1]``).

NOTE: inserting two parameters shifts the global parameter indices of every
component after an upgraded one, so cross-component constraint references
(``=[X,Y]`` / ``p[X]``) in a pre-merge ``.mdl`` are NOT re-indexed. This is the
one acknowledged imperfection of the legacy path.
"""
from __future__ import annotations

import math

from syncmoss.constants import default_axis_angles


def a_scalar_to_texture(a):
    """Map an old scalar line-asymmetry ``A`` to the new texture order parameter.

    Cubic through (0, -0.25), (0.5, 0), (1, 1); monotonic on [0, 1] with range
    exactly [-0.25, 1]. See the module docstring.
    """
    return 0.5 * a ** 3 + 0.75 * a * a - 0.25


# For each model merged into its polarized twin: the OLD scalar parameter count
# and the index of the OLD scalar asymmetry ``A`` within that component (the slot
# where ``theta_k, phi_h`` are inserted and ``A`` is transformed).
# ``am`` marks the Faraday-active models (Sextet, MDGD, Relax_2S) that gained a
# magnetic polar-order parameter ``Am`` (= 0, unmagnetised) right after ``A``.
# For those, ``poly`` is the pre-Am polarized count (theta_k/phi_h/A but no Am)
# and ``a_idx`` the index of ``A`` in that layout, so a pre-Am file can have Am
# inserted in the right place too.
_MERGED = {
    'Doublet':     {'old': 7,  'asym': 5},
    'Sextet':      {'old': 11, 'asym': 6,  'am': True, 'poly': 13, 'a_idx': 8},
    'MDGD':        {'old': 14, 'asym': 10, 'am': True, 'poly': 16, 'a_idx': 12},
    'Relax_MS':    {'old': 9,  'asym': 5},
    'Relax_2S':    {'old': 11, 'asym': 8,  'am': True, 'poly': 13, 'a_idx': 10},
    # ASM gained a trailing cycloid-plane angle omega. ``trail`` marks the append;
    # ``trail_poly`` is the pre-omega polarized count and ``th_idx``/``ph_idx`` the
    # theta_k/phi_h slots in that layout, used to seed omega = omega_0(th, ph).
    'ASM':         {'old': 12, 'asym': 9, 'trail': True, 'trail_poly': 14,
                    'th_idx': 9, 'ph_idx': 10},
}

# The single-crystal ('Hamilton_mc') and powder ('Hamilton_pc') Hamiltonians were
# merged into ONE mosaic textured component, 'Hamiltonian' (17 params = the 12 of
# Hamilton_mc, the texture axis theta_k, phi_h, and the order parameters A, Am,
# Ah). Both old names map to it, and the row is filled in with the values that
# reproduce the old model exactly -- (1, 1, 1) is the single crystal, (0, 0, 0)
# the random powder (both equalities are exact, see models.Ham_mosaic) -- and the
# axis is the one the old angles were read from (h for SMS, the beam k for CMS:
# constants.default_axis_angles, so the loader says which source is selected).
# The four old layouts have distinct parameter counts, so the count alone
# identifies the source:
#
#   9  -> 'Hamilton_pc'  : theta/phi/alpha_k = 0 (a powder ignores the reference
#                          orientation), the axis, A = Am = Ah = 0;
#   11 -> 'Hamilton_mc' before it gained alpha_k: alpha_k = 0, the axis, (1, 1, 1);
#   12 -> 'Hamilton_mc' as published in the current layout: the axis, (1, 1, 1);
#   15 -> 'Hamiltonian' before its texture axis was free: the axis goes in
#         between alpha_k and its own A, Am, Ah.
#
# {count: (orientation values it lacked, their bounds, A/Am/Ah -- None: its own)};
# every slot filled in is fitted-fixed.
# (built below, once the shared bounds constants exist)

# Pre-merge model names that are simply RENAMED to their current component.
_RENAMED = {
    'Hamilton_mc': 'Hamiltonian',
    'Hamilton_pc': 'Hamiltonian',
}

# Default bounds/fix for the parameters the upgrade introduces, mirroring the
# defaults ParametersTable.auto_fill_params gives a freshly selected model.
_THETA_K_BOUNDS = ('-180', '180')
_PHI_H_BOUNDS = ('-360', '360')
_A_TEX_BOUNDS = ('-0.5', '1')
_A_M_BOUNDS = ('-1', '1')
_A_H_BOUNDS = ('0', '1')
_ALPHA_K_BOUNDS = ('-360', '360')
_OMEGA_BOUNDS = ('-360', '360')
# Hamiltonian reference-orientation angles (theta, phi of the lab reference axis
# in the EFG frame) -- same ranges as the other polar/azimuthal pairs.
_TET_R_BOUNDS = ('-180', '180')
_PHI_R_BOUNDS = ('-360', '360')

_HAMILTONIAN_UPGRADES = {
    9:  ([0, 0, 0], [_TET_R_BOUNDS, _PHI_R_BOUNDS, _ALPHA_K_BOUNDS], [0, 0, 0]),
    11: ([0], [_ALPHA_K_BOUNDS], [1, 1, 1]),
    12: ([], [], [1, 1, 1]),
    15: ([], [], None),
}
_HAMILTONIAN_ORIENTATION_SLOTS = 12     # T ... alpha_k: the slots of Hamilton_mc
_HAMILTONIAN_ORDER_BOUNDS = (_A_TEX_BOUNDS, _A_M_BOUNDS, _A_H_BOUNDS)


def _fixed_group(value, bounds):
    """One .mdl parameter group the upgrade fills in: the value, its bounds, fixed."""
    return [_fmt(value), bounds[0], bounds[1], '', 'True']


def _fmt(x):
    """Format a float back into a model-file field without noise."""
    return '%.10g' % float(x)


def _asm_omega0(theta_deg, phi_deg):
    """Cycloid-plane angle ``omega`` that reproduces the pre-omega ASM geometry.

    The old ASM built the cycloid's second in-plane axis as the transverse-to-u
    part of the radiation h = x, which corresponds to
    ``omega_0 = atan2(-sin(phi_h), cos(theta_k) * cos(phi_h))``. In the degenerate
    case u || h (theta_k = 90, phi_h = 0 or 180) the old code fell back to e = y,
    i.e. ``omega_0 = 90 deg``. See the ``ASM`` branch of ``models.TImod``.
    """
    thr = math.radians(theta_deg)
    phr = math.radians(phi_deg)
    y = -math.sin(phr)
    x = math.cos(thr) * math.cos(phr)
    if abs(x) < 1e-9 and abs(y) < 1e-9:
        return 90.0
    return math.degrees(math.atan2(y, x))


def _append_trailing(model_name, info, groups):
    """Append any trailing parameter a model gained after the polarized merge.

    Currently only ``ASM``, which gained the cycloid-plane angle ``omega`` at the
    very end. ``omega`` is seeded to ``omega_0(theta_k, phi_h)`` so the upgraded
    row reproduces the old (plane-contains-h) geometry as closely as the exact
    full-period symmetrization the new ASM applies allows. A non-numeric angle
    (a constraint / expression reference) falls back to the degenerate 90 deg.
    """
    if not info.get('trail'):
        return groups
    if model_name == 'ASM':
        try:
            om = _asm_omega0(float(groups[info['th_idx']][0]),
                             float(groups[info['ph_idx']][0]))
        except (ValueError, TypeError, IndexError):
            om = 90.0
        groups = groups + [[_fmt(om), _OMEGA_BOUNDS[0], _OMEGA_BOUNDS[1], '', 'True']]
    return groups


ASM_P_SLOT = 8            # ASM's anharmonicity: P(m) since 2026-11, m before
ASM_P_NAME = 'P(m)'       # written in the name field of that slot: a row without it holds m


def asm_p_of_m(m):
    """ASM's P(m) = sign(m) L / (L + ln 16), L = -ln(1 - |m|) -- 0 the harmonic
    cycloid, +/-1 the collinear limits; back: m = sign(P) (1 - 16**(-|P|/(1 - |P|)))
    (models.ASM_modulus)."""
    a = min(abs(m), 1.0)
    if a == 1.0:
        return math.copysign(1.0, m)
    L = -math.log1p(-a)
    return math.copysign(L / (L + math.log(16.0)), m)


def _asm_p_slot(row_data):
    """An ASM row (flat fields) with its slot ASM_P_SLOT holding m -- no
    ASM_P_NAME in its name field -- gets P(m) in the value and both bounds and
    the name. A link or an expression text stays as it is."""
    k = ASM_P_SLOT * 5
    if len(row_data) < k + 5 or row_data[k + 3] == ASM_P_NAME or str(row_data[k]).strip() == '':
        return row_data
    fields = list(row_data)
    for j in (k, k + 1, k + 2):
        try:
            fields[j] = repr(asm_p_of_m(float(fields[j])))
        except (ValueError, TypeError):
            pass
    fields[k + 3] = ASM_P_NAME
    return fields


def normalize_legacy_model_name(name):
    """Map a pre-merge model name to its current name.

    The polarized models used to carry a ``_(thick)`` suffix; that suffix is gone
    now (the plain name IS the polarized model), and the two old Hamiltonian
    components (``Hamilton_mc``, ``Hamilton_pc``) are both the textured
    ``Hamiltonian`` (:func:`upgrade_mdl_row` pads their rows out to it). Any other
    name is returned unchanged. A trailing ``\\r`` from CR/LF files is also
    stripped.
    """
    name = str(name).strip()
    if name.endswith('_(thick)'):
        name = name[:-len('_(thick)')]
    return _RENAMED.get(name, name)


def upgrade_mdl_row(model_name, row_data, cms=False):
    """Upgrade one OLD-format ``.mdl`` parameter row to the new model layout.

    ``row_data`` is the flat list of string fields for one table row: groups of
    five ``[value, lower, upper, name, fix]``. Model rows in a ``.mdl`` are padded
    with empty groups out to the table's column count, so the number of *real*
    parameters is the count of leading groups with a non-empty value field.

    If the real parameter count matches the model's OLD scalar count, the row is
    upgraded to the polarized layout: ``theta_k = 90`` and ``phi_h = 0`` are
    inserted where the scalar asymmetry was, that asymmetry is remapped to the
    texture order parameter, and the Faraday-active models gain ``Am = 0`` right
    after ``A``. If instead the count matches a Faraday model's PRE-Am polarized
    count, only ``Am = 0`` is inserted after ``A``. Otherwise (row already in the
    new layout, or model not part of the merge) it is returned unchanged, so this
    is safe to call unconditionally while loading.

    A ``Hamiltonian`` row is instead recognised by its parameter count (9, 11 or
    12 = the two old Hamiltonian layouts, 15 = the Hamiltonian before its texture
    axis was free) and filled in to 17 with the axis and the order parameters
    that reproduce the old model exactly; see :data:`_HAMILTONIAN_UPGRADES`.
    ``cms`` says which source the file is opened under: the old angles were read
    from h under SMS and from the beam k under CMS.

    An ``ASM`` row whose anharmonicity slot is not marked ``ASM_P_NAME`` holds
    ``m`` (any layout before 2026-11): it is converted to ``P(m)``.

    ``model_name`` must already be normalised (see
    :func:`normalize_legacy_model_name`).
    """
    row_data = _upgrade_layout(model_name, row_data, cms)
    return _asm_p_slot(row_data) if model_name == 'ASM' else row_data


def _upgrade_layout(model_name, row_data, cms=False):
    """upgrade_mdl_row's change of the layout: the slots a component gained."""
    info = _MERGED.get(model_name)
    if info is None and model_name != 'Hamiltonian':
        return row_data

    n_groups = len(row_data) // 5
    groups = [list(row_data[i * 5:i * 5 + 5]) for i in range(n_groups)]

    # Real parameters are the leading groups with a non-empty value; the rest is
    # column padding written by the table.
    real = 0
    while real < n_groups and str(groups[real][0]).strip() != '':
        real += 1
    real_groups = groups[:real]

    if model_name == 'Hamiltonian':
        # One of the old Hamiltonians (identified by its parameter count): fill in
        # the slots that turn it into the textured model with a free axis without
        # changing the spectrum -- the orientation angles it lacked, the axis,
        # then A, Am, Ah (its own, if it had them). Unknown count (already 17, or
        # unexpected) -> unchanged.
        upgrade = _HAMILTONIAN_UPGRADES.get(real)
        if upgrade is None:
            return row_data
        pad, pad_bounds, order = upgrade
        orientation = real_groups[:_HAMILTONIAN_ORIENTATION_SLOTS] + [
            _fixed_group(v, b) for v, b in zip(pad, pad_bounds)]
        axis = [_fixed_group(v, b) for v, b in zip(default_axis_angles(cms),
                                                   (_THETA_K_BOUNDS, _PHI_H_BOUNDS))]
        if order is None:
            texture = real_groups[_HAMILTONIAN_ORIENTATION_SLOTS:real]
        else:
            texture = [_fixed_group(v, b) for v, b in zip(order, _HAMILTONIAN_ORDER_BOUNDS)]
        upgraded = orientation + axis + texture
        return [field for g in upgraded for field in g]
    asym = info['asym']
    am_group = ['0', _A_M_BOUNDS[0], _A_M_BOUNDS[1], '', 'True']

    if real == info['old']:
        # Pre-merge SCALAR row -> full polarized layout.
        a_group = real_groups[asym]
        a_value, a_fix = a_group[0], a_group[4]
        # Best effort: only recompute a plain numeric asymmetry. A constraint /
        # expression reference (``=[..]`` / ``p[..]``) is left untouched.
        try:
            a_value = _fmt(a_scalar_to_texture(float(a_group[0])))
        except (ValueError, TypeError):
            pass
        theta = ['90', _THETA_K_BOUNDS[0], _THETA_K_BOUNDS[1], '', 'True']
        phi = ['0', _PHI_H_BOUNDS[0], _PHI_H_BOUNDS[1], '', 'True']
        new_a = [a_value, _A_TEX_BOUNDS[0], _A_TEX_BOUNDS[1], '', a_fix]
        # The Faraday-active models (Sextet, MDGD, Relax_2S) gain a magnetic
        # polar-order parameter Am = 0 immediately AFTER A (unmagnetised ->
        # Faraday-averaged sigma, i.e. the pre-Am behaviour).
        am = [am_group] if info.get('am') else []
        upgraded = real_groups[:asym] + [theta, phi, new_a] + am + real_groups[asym + 1:]
        # ASM: append the trailing cycloid-plane angle omega (= omega_0 for the
        # theta_k/phi_h just inserted -> 90 deg for the degenerate default).
        upgraded = _append_trailing(model_name, info, upgraded)
        return [field for g in upgraded for field in g]

    if info.get('am') and real == info['poly']:
        # Pre-Am POLARIZED row (already has theta_k/phi_h/A, but no Am): just
        # insert Am = 0 right after A; everything else keeps its place.
        a_idx = info['a_idx']
        upgraded = real_groups[:a_idx + 1] + [am_group] + real_groups[a_idx + 1:]
        return [field for g in upgraded for field in g]

    if info.get('trail') and real == info['trail_poly']:
        # Pre-omega POLARIZED ASM row (has theta_k/phi_h/A but no omega): append
        # omega = omega_0(theta_k, phi_h); everything else keeps its place.
        upgraded = _append_trailing(model_name, info, real_groups)
        return [field for g in upgraded for field in g]

    return row_data                        # already new layout (or unexpected)
