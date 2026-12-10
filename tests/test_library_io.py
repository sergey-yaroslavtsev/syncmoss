"""Unit tests for the model-library I/O helpers (pure, no Qt)."""
import os

import pytest

from syncmoss.constants import number_of_baseline_parameters as NB
from syncmoss.Library_io import (
    parse_library_model_file,
    compute_versioned_title_if_needed,
    library_model_sort_key,
    component_values,
    count_matching,
    hyperfine_parameters,
)


def _write(path, text):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def _row(values):
    """A .mdl parameter row: value, lower, upper, name, fix for each column."""
    return '\t'.join(f"{value}\t\t\t\tFalse" for value in values)


def _sextet(delta, field):
    return [0.5, delta, 0, field, 0.098, 0.1, 90, 0, 0, 0, 0, 0, 0, 3]


def _two_sextets_and_a_linked_doublet(tmp_path):
    """Sextet A (δ 0.26, H 49), Sextet B (δ 0.8, H 46) and a Doublet whose δ
    is twice A's: a link to flat index NB + 1."""
    path = tmp_path / "Two sextets.mdl"
    _write(path, '\n'.join([
        "baseline\tSextet\tSextet\tDoublet",
        "red\tred\tblue\tcyan",
        _row([10000] + [0] * (NB - 1)),
        _row(_sextet(0.26, 49)),
        _row(_sextet(0.8, 46)),
        _row([0.2, f"=[{NB + 1},2]", 0.5, 0.098, 0.1, 90, 0, 0, 1]),
    ]) + '\n')
    return parse_library_model_file(str(path))


def test_parse_library_model_file_metadata_and_models(tmp_path):
    mdl = tmp_path / "Hematite_sample.mdl"
    _write(
        mdl,
        "#@Chemical composition Fe2O3\n"
        "#@Temperature (K) 300\n"
        "#@Comment a test sample\n"
        "baseline\tSextet\n",
    )
    result = parse_library_model_file(str(mdl))

    assert result["title"] == "Hematite_sample"
    assert result["file_name"] == "Hematite_sample.mdl"
    assert result["metadata"]["Chemical composition"] == "Fe2O3"
    assert result["metadata"]["Temperature (K)"] == "300"
    assert "a test sample" in result["comments"]
    assert "Sextet" in result["models"]


def test_compute_versioned_title_no_collision(tmp_path):
    title, idx = compute_versioned_title_if_needed(str(tmp_path), "Sample")
    assert title == "Sample"
    assert idx is None


def test_compute_versioned_title_with_collisions(tmp_path):
    _write(tmp_path / "Sample.mdl", "x")
    title, idx = compute_versioned_title_if_needed(str(tmp_path), "Sample")
    assert title == "Sample (2)"
    assert idx == 2

    _write(tmp_path / "Sample (2).mdl", "x")
    title, idx = compute_versioned_title_if_needed(str(tmp_path), "Sample")
    assert title == "Sample (3)"
    assert idx == 3


def test_compute_versioned_title_empty_title(tmp_path):
    title, idx = compute_versioned_title_if_needed(str(tmp_path), "")
    assert title == ""
    assert idx is None


def test_library_model_sort_key_orders_versions():
    names = ["test (3)", "beta", "test", "test (2)", "alpha"]
    ordered = sorted(names, key=library_model_sort_key)
    assert ordered == ["alpha", "beta", "test", "test (2)", "test (3)"]


def test_library_model_sort_key_ignores_extension():
    # Extension should not affect ordering of the base title.
    assert library_model_sort_key("alpha.mdl")[0] == "alpha"


# --- the search by hyperfine parameters ---------------------------------------

@pytest.mark.parametrize("model, names", [
    ('Singlet', ['δ, mm/s']),
    ('Doublet', ['δ, mm/s', 'ε, mm/s']),
    ('Sextet', ['δ, mm/s', 'ε, mm/s', 'H, T']),
    ('MDGD', ['δ, mm/s', 'ε, mm/s', 'H, T']),
    ('Relax_MS', ['δ, mm/s', 'ε, mm/s', 'H, T']),
    ('Relax_2S', ['δ1, mm/s', 'ε1, mm/s', 'H1, T', 'δ2, mm/s', 'ε2, mm/s', 'H2, T']),
    ('Hamiltonian', ['δ, mm/s', 'Q, mm/s', 'H, T', 'η']),
    ('ASM', ['δ, mm/s', 'εm, mm/s', 'εl, mm/s', 'His, T', 'Han, T']),
    ('SCDW', ['δ, mm/s', 'ε, mm/s', 'H0, T']),
    ('Variables', []),
])
def test_hyperfine_parameters_of_each_model(model, names):
    """The shift, the quadrupole splitting and the field, whatever the model
    calls them -- not a width (GH), an angle (θH), a correlation (DδH, KδH) or
    a field harmonic (h1)."""
    assert [name for _, name in hyperfine_parameters(model)] == names


def test_hyperfine_columns_are_the_table_columns():
    assert hyperfine_parameters('Sextet') == [(1, 'δ, mm/s'), (2, 'ε, mm/s'), (3, 'H, T')]


def test_every_condition_holds_for_one_component(tmp_path):
    info = _two_sextets_and_a_linked_doublet(tmp_path)
    delta, field = 1, 3
    assert count_matching(info, 'Sextet', {}) == 2
    assert count_matching(info, 'Sextet', {field: (10, 2)}) == 0
    assert count_matching(info, 'Sextet', {field: (48, 2)}) == 2          # 46 and 50 are in
    assert count_matching(info, 'Sextet', {field: (48, 1.5)}) == 1
    assert count_matching(info, 'Sextet', {field: (49, 0)}) == 1           # no deviation: that value
    # A has δ 0.26 and H 49, B has H 46 and δ 0.8
    assert count_matching(info, 'Sextet', {delta: (0.26, 0), field: (46, 0)}) == 0
    assert count_matching(info, 'Sextet', {delta: (0.26, 0), field: (49, 0)}) == 1


def test_the_bounds_hold_as_typed(tmp_path):
    """0.7 + 0.1 is 0.7999999999999999 in binary floating point, so a plain
    comparison would leave δ = 0.8 out of 0.7 ± 0.1."""
    info = _two_sextets_and_a_linked_doublet(tmp_path)
    assert abs(0.8 - 0.7) > 0.1                       # what a plain comparison sees
    assert count_matching(info, 'Sextet', {1: (0.7, 0.1)}) == 1
    assert count_matching(info, 'Sextet', {1: (0.9, 0.1)}) == 1
    assert count_matching(info, 'Sextet', {1: (0.9, 0.09)}) == 0


def test_a_link_is_followed_to_its_source(tmp_path):
    info = _two_sextets_and_a_linked_doublet(tmp_path)
    assert component_values(info)[3][1] == 2 * 0.26
    assert count_matching(info, 'Doublet', {1: (0.52, 0)}) == 1
    assert count_matching(info, 'Doublet', {1: (0.26, 0)}) == 0
