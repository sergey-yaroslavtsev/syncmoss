"""The simultaneous one-model fit in the window.

One model, all the spectra of the path box at once: every free parameter shared,
an independent ``=(X)`` one with a value per spectrum, every spectrum its own
baseline. Checked here: the =(X) field, when Fit / Show model work this way (and
when they refuse), how a result is shown (results table, main plot, result
window), what "Take result" and "Save result" do with it, every spectrum fitted
alone after it ("Continue with individual fit": its window and its Save result
as), and a real fit.

Most tests use a made-up result -- what is tested is the window, not the
physics; the real fit is marked slow.
"""
import os
import re
import shutil
import time

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import QMessageBox

import syncmoss.syncmoss_main as sm
from syncmoss import fitting_io, model_io, one_model
from syncmoss.constants import number_of_baseline_parameters as NB
from syncmoss.fit_quality import STEP, fit_quality
from syncmoss.models import FIT_CANCEL, FitInterrupted
from syncmoss.spectrum_io import calculate_backgrounds

from conftest import redirect_params_dir_to_tmp, SerialPool

pytestmark = [pytest.mark.gui]

SEXTET = 14
DELTA = NB + 1           # the Sextet's delta in row 1


def _value_input(pt, row, col):
    return pt.row_widgets[row].layout().itemAt(col + 1).widget().layout().itemAt(1).widget()


def _fix_box(pt, row, col):
    return pt.row_widgets[row].layout().itemAt(col + 1).widget().layout().itemAt(0).layout().itemAt(1).widget()


def _spectra(app, tmp_path, n):
    """*n* copies of the bundled spectrum in the path box, with N1 = 10, 20, ..."""
    paths = []
    for k in range(n):
        path = str(tmp_path / f"spectrum_{k + 1}.dat")
        shutil.copy2(app.calibration_path, path)
        paths.append(path)
    app.process_path.setPlainText(repr([(path, 10.0 * (k + 1)) for k, path in enumerate(paths)]))
    return paths


def _sextet_with_independent_delta(app):
    """Row 1: a Sextet whose delta is independent, =(0.05)."""
    pt = app.params_table
    pt.select_model(1, 'Sextet')
    model_io._set_row_param(pt.row_widgets[1], 1, '=(0.05)', '-1', '1', 'False')


def _fake_fit(app, steps=None):
    """A finished one-model fit of the table over the path box, made up: every
    free parameter moved a little, the curves are flat lines. Returns the
    result dict as the fitting thread hands it over; with *steps*, each
    spectrum's, it has its Fit quality."""
    template = one_model.read_template(app)
    spectra = one_model.spectra_of(app.parse_process_entries())
    inputs = one_model.expand(template, spectra, [1000.0 + 100 * k for k in range(len(spectra))])
    p = inputs['p'].copy()
    fixed = (set(inputs['fix'].tolist()) | set(inputs['con1'].astype(int).tolist())
             | set(inputs['NExpr'].tolist()))
    free = [i for i in range(len(p)) if i not in fixed]
    p[free] += 0.001 * (np.array(free) + 1)
    for target, source, factor in zip(inputs['con1'], inputs['con2'], inputs['con3']):
        p[int(target)] = p[int(source)] * factor
    errors = np.full(len(p), np.nan)
    errors[free] = 0.01
    drawn = sum(1 for m in template['model'] if m not in ('Expression', 'Distr', 'Corr', 'Recon'))
    A = np.linspace(-10.0, 10.0, 64)
    curves = [1000.0 + 100 * k - 5 * np.exp(-A ** 2) for k in range(len(spectra))]
    result = {
        'success': True, 'parameters': p, 'errors': errors, 'chi2': 1.05, 'chi2_spread': 0.05,
        'covariance_matrix': np.eye(len(free)) * 1e-4, 'fix': np.array(sorted(fixed)),
        'model': inputs['model'], 'is_simultaneous': True,
        'A_list': [A] * len(spectra), 'B_list': curves, 'SPC_f_list': [c * 0.999 for c in curves],
        'FS_list': [[c * 0.998] * drawn for c in curves],
        'FS_pos_list': [[[[]]] * drawn for _ in curves],
        'hires_diff_list': [None] * len(spectra),
        'Distri_substituted': list(inputs['Distri']), 'Cor_substituted': list(inputs['Cor']),
        'Recon': list(inputs['Recon']), 'instrumental_note': '',
    }
    if steps is not None:
        result['fit_quality'] = fit_quality(
            [(A, B, m, np.full(len(A), 1000.0 + 100 * k), np.ones(len(A), bool))
             for k, (B, m) in enumerate(zip(result['B_list'], result['SPC_f_list']))],
            1.05, 1.0, len(free), steps=steps)
    result['one_model'] = one_model.OneModelResult(template, spectra, inputs, result)
    return result


def _finish_fake_fit(app, steps=None):
    """Snapshot the table as a fit start does, then hand over a made-up result."""
    app._fit_links_snapshot = app.params_table.get_link_snapshot()
    app._fit_model_snapshot = model_io.model_file_rows(app)
    result = _fake_fit(app, steps)
    app.on_one_model_fit_done(result)
    return result['one_model']


def _fake_individual(fit):
    """Every spectrum of the made-up one-model result *fit* fitted alone, made
    up too (_fake_individual_fits)."""
    return one_model.IndividualResult(fit, _fake_individual_fits(fit))


def _fake_individual_fits(fit):
    """What fitting each spectrum of *fit* alone could give: its free values
    moved a little more, its own χ² 1.0 + 0.1 k."""
    results = []
    for k in range(fit.count()):
        A, B, curve, components, positions, hires = fit.curves(k)
        p, errors = fit.values(k), fit.errors_of(k)
        free = np.flatnonzero(~np.isnan(errors))
        p[free] += 0.0005
        results.append({
            'success': True, 'parameters': p, 'errors': errors, 'chi2': 1.0 + 0.1 * k,
            'chi2_spread': 0.05, 'deviance': 1.0 + 0.1 * k,
            'covariance_matrix': np.eye(len(free)) * 1e-4, 'A': A, 'B': B, 'SPC_f': curve,
            'FS': components, 'FS_pos': positions, 'hires_diff': hires,
            'Distri_substituted': fit.distri(k), 'Cor_substituted': fit.cor(k),
            'Recon': fit.recon(k), 'exclusion_regions': ()})
    return results


# --- the independent value field --------------------------------------------------

def test_the_field_takes_an_independent_value(physics_app):
    pt = physics_app.params_table
    pt.select_model(1, 'Doublet')
    field = _value_input(pt, 1, 1)
    validator = field.validator()
    for text in ('=()', '=(0.5)', '=(-3)', '=(', '=(1.', '=(1.)', '=(.5)', '=(-.)'):
        assert validator.validate(text, len(text))[0] != QValidator.State.Invalid, text
    for text in ('=(a)', '=(1)2', '=((1))'):
        assert validator.validate(text, len(text))[0] == QValidator.State.Invalid, text


def test_a_finished_independent_value_is_light_green(physics_app):
    pt = physics_app.params_table
    pt.select_model(1, 'Doublet')
    field = _value_input(pt, 1, 1)
    field.setText('=(0.5)')
    assert 'lightgreen' in field.styleSheet() and 'color: black' in field.styleSheet()
    field.setText('=()')
    assert field.styleSheet() == ''
    field.setText('=[9,1]')
    assert 'darkorange' in field.styleSheet()


def _menu_texts(pt, field):
    menu = pt.value_context_menu(field)
    try:
        return [(a.text(), a.isEnabled()) for a in menu.actions()]
    finally:
        menu.deleteLater()


def test_make_it_independent_is_offered_with_several_spectra_and_no_nbaseline(physics_app, tmp_path):
    app = physics_app
    pt = app.params_table
    pt.select_model(1, 'Sextet')
    field = _value_input(pt, 1, 1)
    independent = "make it independent (own value in every spectrum)"

    app.process_path.setPlainText(repr([app.calibration_path]))
    assert [t for t, _ in _menu_texts(pt, field)] == ["link to another parameter"]

    _spectra(app, tmp_path, 2)
    assert (independent, True) in _menu_texts(pt, field)
    assert independent not in [t for t, _ in _menu_texts(pt, _value_input(pt, 0, 0))]  # baseline

    pt.select_model(2, 'Distr')                      # its 'par' is structural (locked)
    assert (independent, False) in _menu_texts(pt, _value_input(pt, 2, 0))

    pt.select_model(3, 'Nbaseline')
    assert independent not in [t for t, _ in _menu_texts(pt, field)]


def test_make_it_independent_puts_empty_brackets_with_the_cursor_inside(physics_app):
    pt = physics_app.params_table
    pt.select_model(1, 'Doublet')
    field = _value_input(pt, 1, 2)
    before = field.text()
    pt.start_independent_value(field)
    assert field.text() == '=()' and field.cursorPosition() == 2   # nothing pre-filled
    field.insert('0.7')
    assert field.text() == '=(0.7)'
    field.undo()
    field.undo()
    assert field.text() == before


def test_read_model_reads_x_and_the_table_knows_the_independent_slots(physics_app):
    app = physics_app
    _sextet_with_independent_delta(app)
    p = model_io.read_model(app)[1]
    assert p[DELTA] == 0.05
    assert app.params_table.get_independent_slots() == [DELTA]
    assert app.params_table.get_link_snapshot()[DELTA] == '=(0.05)'


@pytest.mark.parametrize('text', ['=()', '=(.)', '=(-.)'])
def test_an_unfinished_independent_value_blocks_the_start(physics_app, text):
    app = physics_app
    pt = app.params_table
    pt.select_model(1, 'Doublet')
    _value_input(pt, 1, 1).setText(text)
    assert [s['reason'] for s in pt.get_empty_parameter_slots()] == ['unfinished independent']
    assert app.check_user_expressions("Fit") is False
    assert "without its start value" in app.log.toPlainText()


def test_the_start_value_must_be_inside_the_bounds(physics_app):
    pt = physics_app.params_table
    pt.select_model(1, 'Sextet')
    model_io._set_row_param(pt.row_widgets[1], 1, '=(5)', '-1', '1', 'False')
    outside = pt.get_out_of_bounds_parameters()
    assert [(s['row'], s['col'], s['upper']) for s in outside] == [(1, 1, '1')]


# --- when Fit / Show model work this way -------------------------------------------

@pytest.mark.parametrize("independent, mode, nbaseline, spectra, expected", [
    (True, 0, False, 2, (True, None)),
    (False, sm.ONE_MODEL, False, 2, (True, None)),
    (False, 0, False, 2, (False, None)),                 # a sequence
    (True, 0, False, 1, (False, None)),                  # one spectrum: X is a value
    (True, 0, True, 2, (False, 'refused')),
    (False, sm.ONE_MODEL, True, 2, (False, 'refused')),
    (False, 1, True, 2, (False, None)),                  # an Nbaseline fit
])
def test_one_model_request(physics_app, independent, mode, nbaseline, spectra, expected):
    app = physics_app
    pt = app.params_table
    pt.select_model(1, 'Sextet')
    if independent:
        _value_input(pt, 1, 1).setText('=(0.05)')
    if nbaseline:
        pt.select_model(2, 'Nbaseline')
        pt.select_model(3, 'Sextet')
    app.set_sequence_fitting_type(mode)
    wanted, reason = app.one_model_request(['a.dat', 'b.dat'][:spectra])
    assert wanted is expected[0]
    assert (reason is not None) == (expected[1] == 'refused')


def test_the_menu_shows_the_mode_on_the_button(physics_app):
    app = physics_app
    assert app.seq_fit_btn.text() == "Multispectra settings\n(sequence - initial)"
    app.set_sequence_fitting_type(1)
    assert app.seq_fit_btn.text() == "Multispectra settings\n(sequence - result)"
    app.set_sequence_fitting_type(sm.ONE_MODEL)
    assert app.seq_fit_btn.text() == "Multispectra settings\n(simultaneous - one model)"


def test_the_instrumental_search_with_independent_values_is_a_one_model_search(physics_app,
                                                                               tmp_path):
    """Several spectra: the model is expanded as for the one-model fit (the
    search itself: tests/test_instrumental_joint.py)."""
    app = physics_app
    _spectra(app, tmp_path, 2)
    _sextet_with_independent_delta(app)
    app.path_list = [app.calibration_path]
    request = app._instrumental_search_request(1)
    assert request['kind'] == 'one_model' and len(request['spectra']) == 2


# --- a result ----------------------------------------------------------------------

def test_a_result_fills_the_whole_expanded_model_and_shows_two_spectra(physics_app, tmp_path):
    app = physics_app
    _spectra(app, tmp_path, 3)
    _sextet_with_independent_delta(app)
    fit = _finish_fake_fit(app)

    rt = app.results_table
    assert rt.one_model is fit
    assert rt.current_model_list == ['baseline', 'Sextet', 'Nbaseline', 'Sextet', 'Nbaseline', 'Sextet']
    assert rt.interactive_table.rowCount() == 3 * 6
    data = app.last_plot_data
    assert len(data['A_list']) == 2
    assert data['labels'] == [fit.label(0), fit.label(2)] and data['labels'][1].startswith('3 of 3')
    assert app.inprogress is False
    window = app.result_window
    assert window is not None and window.slider.maximum() == 3


def test_take_result_writes_the_model_the_fit_started_from(physics_app, tmp_path):
    app = physics_app
    _spectra(app, tmp_path, 3)
    _sextet_with_independent_delta(app)
    fit = _finish_fake_fit(app)
    pt = app.params_table
    _value_input(pt, 1, 1).setText('=(0.2)')            # edited after the fit
    _value_input(pt, 1, 0).setText('7')

    app.take_result()
    assert pt.get_model_list() == ['baseline', 'Sextet']  # one spectrum's model
    assert _value_input(pt, 1, 1).text() == '=(0.05)'     # the X the fit started from
    assert float(_value_input(pt, 1, 0).text()) == pytest.approx(fit.values(0)[NB], abs=1e-4)
    assert float(_value_input(pt, 0, 0).text()) == pytest.approx(fit.values(0)[0], abs=1e-4)


def test_take_result_of_a_single_fit_keeps_the_brackets_around_the_fitted_value(physics_app):
    app = physics_app
    _sextet_with_independent_delta(app)
    pt = app.params_table
    p = model_io.read_model(app)[1]
    _, fix = model_io.read_bounds_and_fix(app, len(p))
    p[DELTA] = 0.123456
    errors = np.full(len(p), 0.01)
    errors[fix] = np.nan
    rt = app.results_table
    rt.fill_table(p, pt.get_model_list(), pt.get_current_colors(), pt.get_parameter_names(),
                  np.eye(int(np.sum(~np.isnan(errors)))) * 1e-4, errors, fix, pt.get_expression_texts())
    rt.current_links = pt.get_link_snapshot()
    app.take_result()
    assert _value_input(pt, 1, 1).text() == '=(0.123456)'           # every digit ...
    assert _value_input(pt, 1, 1).displayText() == '=(0.123)'       # ... shown rounded


def test_a_click_on_a_spectrum_not_shown_offers_the_result_window(physics_app, tmp_path, monkeypatch):
    app = physics_app
    _spectra(app, tmp_path, 3)
    _sextet_with_independent_delta(app)
    fit = _finish_fake_fit(app)
    window = app.result_window
    window.show_result(fit, 0)
    asked = []

    def answer(*args, **kwargs):
        asked.append(args[2])
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", answer)
    app.replot_result(3 * 3)                             # spectrum 2's Sextet (row 9)
    assert len(asked) == 1 and "2 of 3" in asked[0] and "not shown" in asked[0]
    assert window.spectrum() == 1


def test_a_click_on_a_shown_spectrum_brings_its_component_up(physics_app, tmp_path, monkeypatch):
    app = physics_app
    _spectra(app, tmp_path, 3)
    _sextet_with_independent_delta(app)
    _finish_fake_fit(app)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: pytest.fail("no question"))
    app.replot_result(3 * 5)                             # spectrum 3's Sextet: shown
    assert app.last_plot_data['z_order'] is not None
    assert "Brought 'Sextet' to top" in app.log.toPlainText()


def test_the_result_window_shows_every_spectrum_with_its_own_part(physics_app, tmp_path):
    app = physics_app
    _spectra(app, tmp_path, 3)
    _sextet_with_independent_delta(app)
    fit = _finish_fake_fit(app)
    window = app.result_window
    for k in range(3):
        window.slider.setValue(k + 1)
        assert window.spectrum_label.text() == fit.label(k)
        assert window.parameters_line.text() == f"N = {k + 1}   N1 = {10 * (k + 1):g}"
        assert window.parameters_line.isReadOnly()
        table = window.table
        assert table.current_model_list == ['baseline', 'Sextet']
        assert table.interactive_table.rowCount() == 6
        assert np.array_equal(table.current_parameters, fit.values(k))
    assert window.figure.axes and window.figure.axes[0].texts
    # one spectrum's block of the joint covariance is no correlation matrix
    assert not window.table.tabs.isTabVisible(1)


def test_the_result_window_shows_a_spectrum_s_formula_as_the_whole_model_has_it(physics_app,
                                                                                tmp_path):
    """Spectrum 2's Expression with the slot of its own (independent) delta and
    its N1 in place -- the formula of the fitted model -- evaluated with the
    whole fit."""
    app = physics_app
    _spectra(app, tmp_path, 3)
    _sextet_with_independent_delta(app)
    pt = app.params_table
    pt.select_model(2, 'Expression')
    model_io._set_row_param(pt.row_widgets[2], 0, f'p[{DELTA}]*N1', '', '', 'False')
    fit = _finish_fake_fit(app)
    window = app.result_window
    window.slider.setValue(2)
    table = window.table
    delta_2 = (NB + SEXTET + 1) + DELTA                   # spectrum 2's copy of delta
    rows = [3 * 2 + row for row in range(3)]              # the Expression's three rows
    cells = [table._cell_text(table.interactive_table, row, 1) for row in rows]
    assert cells == [f'p[{delta_2}]*(20.0)', f"{fit.p[delta_2] * 20.0:.3f}", "±0.200"]
    assert fit.template_view()['texts'][2] == f'p[{DELTA}]*N1'    # Take result: as typed


def test_every_spectrum_s_step_ends_its_fit_quality(physics_app, tmp_path):
    """The result window: the spectrum's own Step under its rows, a value
    without ideal or 1σ; the main window: every spectrum's, in order."""
    app = physics_app
    _spectra(app, tmp_path, 3)
    _sextet_with_independent_delta(app)
    _finish_fake_fit(app, steps=[1.5, 42.25, 3.0])
    window = app.result_window
    for k, text in enumerate(['1.500', '42.250', '3.000']):
        window.slider.setValue(k + 1)
        table = window.table.quality_table
        last = table.rowCount() - 1
        assert [table.item(last, c).text() for c in range(6)] == [STEP, '', text, '', '', '']
    main = app.results_table.quality_table
    assert [main.item(r, 2).text() for r in range(main.rowCount())
            if main.item(r, 0) is not None and main.item(r, 0).text() == STEP] == ['1.500', '42.250', '3.000']


def _pump_until(condition, timeout=60.0):
    """Run the window's events until *condition()*: a saving thread waits for
    the window to draw each spectrum's table."""
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        QCoreApplication.processEvents()
        time.sleep(0.01)


def test_save_writes_a_line_per_spectrum_and_the_model_the_fit_started_from(physics_app, tmp_path):
    """In a thread of its own: Save returns at once, the window busy -- Fit
    and a second Save wait -- until every spectrum is written; then the
    model, and the time it took. Each line: after the fit's χ², the
    spectrum's own χ² and its step."""
    app = physics_app
    paths = _spectra(app, tmp_path, 3)
    _sextet_with_independent_delta(app)
    fit = _finish_fake_fit(app, steps=[1.5, 42.25, 3.0])
    out = tmp_path / "out"
    out.mkdir()
    app.save_path.setText(str(out / "series"))
    app.dir_path = str(tmp_path)    # its picture of each figure, not the package's (another worker's)

    app.save_result_pressed()
    thread = app.one_model_save_thread
    # it waits for the window to draw spectrum 1's table: running, the app busy
    assert thread.isRunning() and app.inprogress
    app.save_result_pressed()
    assert "Save result is not available right now: Saving the result" in app.log.toPlainText()
    assert app._reject_if_busy('Fitting')
    _pump_until(lambda: not app.inprogress)
    assert thread.wait(5000)
    assert "Saving the result took" in app.log.toPlainText()

    with open(out / "series_param.txt", encoding='utf-8') as f:
        lines = f.read().splitlines()
    assert len(lines) == 1 + 3
    assert lines[0].startswith('#File\tN\tN1')
    assert [line.split('\t')[0] for line in lines[1:]] == [os.path.basename(p) for p in paths]
    names = lines[0].split('\t')
    at = names.index('χ²')
    assert names[at:] == ['χ²', 'χ² spectrum', 'step']
    for k, line in enumerate(lines[1:]):
        cells = line.split('\t')
        assert float(cells[at + 1]) == fit.spectrum_chi2_of(k) and float(cells[at + 2]) == [1.5, 42.25, 3.0][k]
    for k, path in enumerate(paths):
        base = out / os.path.splitext(os.path.basename(path))[0]
        for suffix in ('_graf.txt', '_combo.png', '.svg'):
            assert os.path.exists(str(base) + suffix), suffix
    with open(out / "series_result_table_PNG.html", encoding='utf-8') as f:
        html = f.read()
    assert len(re.findall(r'<h3>', html)) == 3 and 'N1 = 30' in html
    assert os.path.exists(out / "series_inputs.txt")
    with open(out / "series_result_model.mdl", encoding='utf-8') as f:
        assert '=(0.05)' in f.read()


def test_interrupt_stops_the_saving_between_two_spectra(physics_app, tmp_path):
    """The spectrum being written is finished, the next one is not, nor the
    model; the page is closed and the app free again."""
    app = physics_app
    _spectra(app, tmp_path, 2)
    _sextet_with_independent_delta(app)
    _finish_fake_fit(app)
    out = tmp_path / "out"
    out.mkdir()
    app.save_path.setText(str(out / "series"))
    app.dir_path = str(tmp_path)    # its picture of each figure, not the package's (another worker's)
    try:
        app.save_result_pressed()
        _pump_until(lambda: "spectrum 1 of 2" in app.log.toPlainText())
        app.interrupt()                      # spectrum 1 is being written
        thread = app.one_model_save_thread
        _pump_until(lambda: not app._interrupting and not thread.isRunning())
        for _ in range(5):                   # its 'done', if still queued
            QCoreApplication.processEvents()
    finally:
        FIT_CANCEL.clear()

    assert (out / "spectrum_1_combo.png").exists()
    assert not (out / "spectrum_2_combo.png").exists()
    assert not (out / "series_result_model.mdl").exists()
    with open(out / "series_param.txt", encoding='utf-8') as f:
        assert len(f.read().splitlines()) == 1 + 1
    page = (out / "series_result_table_PNG.html").read_text(encoding='utf-8')
    assert page.count('<h3>') == 1 and page.rstrip().endswith('</html>')
    assert app.inprogress is False


# --- each spectrum fitted alone ("Continue with individual fit") ------------------------

def test_the_individual_fits_have_a_window_that_closes_with_the_simultaneous_one(physics_app,
                                                                                tmp_path):
    """Their own window, beside the simultaneous one (which keeps its result):
    each spectrum's own fit, with its correlation matrix and a Save. Closing
    the simultaneous window closes it; showing the result again shows both;
    another result closes it."""
    app = physics_app
    _spectra(app, tmp_path, 3)
    _sextet_with_independent_delta(app)
    fit = _finish_fake_fit(app)
    simultaneous = app.result_window
    assert not simultaneous.individual_button.isHidden() and simultaneous.save_button.isHidden()
    fit.individual = _fake_individual(fit)
    simultaneous.individual_button.click()       # done before: shown, not fitted again
    window = app.individual_window
    assert window is not simultaneous and window.isVisible() and window.result is fit.individual
    assert window.individual_button.isHidden() and not window.save_button.isHidden()
    assert window.table.tabs.isTabVisible(1)     # a fit of its own: its correlation matrix
    window.slider.setValue(2)
    assert window.spectrum_label.text() == "2 of 3 · spectrum_2.dat"
    assert window.parameters_line.text() == "N = 2   N1 = 20"
    assert np.array_equal(window.table.current_parameters, fit.individual.values(1))
    assert simultaneous.isVisible() and simultaneous.result is fit

    simultaneous.close()
    assert not window.isVisible()
    app.start_individual_fit(fit)
    assert simultaneous.isVisible() and simultaneous.result is fit and window.isVisible()
    _finish_fake_fit(app)
    assert simultaneous.isVisible() and not window.isVisible()


@pytest.mark.parametrize('third, status', [
    ('interrupted', "Individual fit stopped: 2 of 3 spectra fitted alone"),
    ('failed', "Individual fit: 2 of 3 spectra fitted alone; failed:\n"
               "  - spectrum_3.dat: Fitting failed: no convergence\n"),
])
def test_the_spectra_fitted_alone_before_an_interrupt_or_a_failure(physics_app, tmp_path,
                                                                  monkeypatch, third, status):
    """Spectrum 3 interrupted or failed: the two fitted are shown, the app is
    free again. Interrupted, the one-model result keeps none (the button fits
    them all again); failed, it keeps them (that one's message: its first
    line)."""
    app = physics_app
    _spectra(app, tmp_path, 3)
    _sextet_with_independent_delta(app)
    fit = _finish_fake_fit(app)
    fits = _fake_individual_fits(fit)

    def fit_individually(window, simultaneous, k, pool):
        if k < 2:
            return fits[k]
        if third == 'interrupted':
            raise FitInterrupted("Interrupted")
        return {'success': False, 'message': "Fitting failed: no convergence\nTraceback (...)"}

    monkeypatch.setattr(one_model, 'fit_individually', fit_individually)
    monkeypatch.setattr(sm.IndividualFitThread, 'start', lambda thread: thread.run())
    app.result_window.individual_button.click()
    assert status in app.log.toPlainText() and 'Traceback' not in app.log.toPlainText()
    assert app.individual_window.result.count() == 2 and app.inprogress is False
    assert (fit.individual is None) == (third == 'interrupted')


def test_the_individual_fits_are_saved_under_names_of_their_own(physics_app, tmp_path, monkeypatch):
    """Their Save result as asks for a base name -- its dialog opens at the
    save path, in the nearest folder that exists -- and, in its thread, busy,
    writes every file with '_individual' added: each spectrum's own χ² and
    model; nothing of the simultaneous result, and the save path stays. The
    simultaneous Save then adds each spectrum's χ² fitted alone."""
    app = physics_app
    _spectra(app, tmp_path, 2)
    _sextet_with_independent_delta(app)
    fit = _finish_fake_fit(app, steps=[1.5, 42.25])
    fit.individual = _fake_individual(fit)
    app.show_individual_window(fit.individual)
    out = tmp_path / "out"
    out.mkdir()
    save_path = str(out / "result" / "series")         # its folder not made yet
    app.save_path.setText(save_path)
    app.dir_path = str(tmp_path)    # its picture of each figure, not the package's (another worker's)
    asked = []
    monkeypatch.setattr(sm.QFileDialog, 'getSaveFileName',
                        lambda parent, title, start, *args, **kwargs: asked.append(start) or ('', ''))

    app.individual_window.save_button.click()            # canceled
    assert asked == [str(out / "series")]
    assert not app.inprogress and os.listdir(out) == []
    assert app.log.toPlainText() == "Saving canceled"

    monkeypatch.setattr(sm.QFileDialog, 'getSaveFileName', lambda *args, **kwargs: (str(out / "free.txt"), ''))
    app.individual_window.save_button.click()
    assert app.inprogress
    _pump_until(lambda: not app.inprogress)
    assert app.one_model_save_thread.wait(5000)
    assert "Results saved successfully (free_individual_param.txt, ...)" in app.log.toPlainText()
    assert sorted(os.listdir(out)) == sorted(
        ['free_individual_param.txt', 'free_individual_result_table_PNG.html',
         'free_individual_inputs.txt']
        + [f"spectrum_{k}_individual{suffix}" for k in (1, 2)
           for suffix in ('.svg', '_combo.png', '_graf.txt', '_result_model.mdl')])
    assert app.save_path.text() == save_path
    lines = (out / "free_individual_param.txt").read_text(encoding='utf-8').splitlines()
    names = lines[0].split('\t')
    assert len(lines) == 1 + 2 and names[-1] == 'χ²'
    assert [float(line.split('\t')[-1]) for line in lines[1:]] == pytest.approx([1.0, 1.1])
    model = (out / "spectrum_2_individual_result_model.mdl").read_text(encoding='utf-8')
    assert '=(0.05)' not in model and '=(' in model      # its own delta, fitted

    app.save_result_pressed()
    _pump_until(lambda: not app.inprogress)
    assert app.one_model_save_thread.wait(5000)
    lines = (out / "result" / "series_param.txt").read_text(encoding='utf-8').splitlines()
    names = lines[0].split('\t')
    assert names[names.index('χ²'):] == ['χ²', 'χ² spectrum', 'step', 'χ² individual']
    assert [float(line.split('\t')[-1]) for line in lines[1:]] == pytest.approx([1.0, 1.1])


def test_the_result_crosses_from_the_fitting_thread_intact(physics_app, tmp_path, monkeypatch):
    """A real thread: the result -- arrays and the OneModelResult -- reaches the
    window through the queued 'done' signal as it was made."""
    from PySide6.QtCore import QCoreApplication
    app = physics_app
    _spectra(app, tmp_path, 2)
    _sextet_with_independent_delta(app)
    app._fit_links_snapshot = app.params_table.get_link_snapshot()
    app._fit_model_snapshot = model_io.model_file_rows(app)
    prepared = _fake_fit(app)
    monkeypatch.setattr(one_model, 'fit', lambda *a, **k: prepared)
    thread = sm.OneModelFitThread(app, None, None, None)
    thread.done.connect(app.on_one_model_fit_done)
    app.inprogress = True
    thread.start()
    assert thread.wait(10000)
    for _ in range(5):
        QCoreApplication.processEvents()
    assert app.results_table.one_model is prepared['one_model']
    assert app.inprogress is False


def test_an_interrupted_one_model_fit_releases_the_window(physics_app, tmp_path, monkeypatch):
    app = physics_app
    _spectra(app, tmp_path, 2)
    _sextet_with_independent_delta(app)
    app.initialize_parameters()

    def interrupted(*args, **kwargs):
        raise FitInterrupted("Interrupted")

    monkeypatch.setattr(one_model, 'fit', interrupted)
    monkeypatch.setattr(sm.OneModelFitThread, 'start', lambda thread: thread.run())
    monkeypatch.setattr(app, 'confirm_instrumental_methods', lambda *a: True)
    app.inprogress = True
    app.start_one_model_fit()
    assert app.inprogress is False
    assert "Interrupted" in app.log.toPlainText()


# --- with real curves -----------------------------------------------------------------

@pytest.mark.parametrize('cms', [False, True])
def test_show_model_draws_the_first_and_the_last_spectrum(physics_app, tmp_path, monkeypatch, cms):
    """Each spectrum's baseline starts at its own counts, Ns + Nnr -- in CMS
    with Nnr = 0.67 Ns (the link =[0,0.67]): the first one's Ns as Show writes
    it into the table, the last one's as Show model estimates it."""
    app = physics_app
    redirect_params_dir_to_tmp(app, tmp_path)
    if cms:
        app.MS_fit.setChecked(True)
        app.on_ms_sms_changed(app.MS_fit)
    paths = _spectra(app, tmp_path, 3)
    _sextet_with_independent_delta(app)
    app.jn0_input.setText("16")
    app.pool = SerialPool()
    monkeypatch.setattr(sm.ShowModelThread, 'start', lambda thread: thread.run())

    app.show_pressed()
    app.showM_pressed()
    data = app.last_plot_data
    assert data['has_nbaseline'] and data['model'] == ['Sextet', 'Nbaseline', 'Sextet']
    assert data['labels'][0].startswith('1 of 3') and data['labels'][1].startswith('3 of 3')
    assert app.results_table.interactive_table.rowCount() == 0
    assert "red" not in app.log.styleSheet().lower(), app.log.toPlainText()
    p = data['p_flat']
    L = len(p) // 2
    first, last = calculate_backgrounds([paths[0], paths[-1]], app.calibration_path)
    # the table holds Ns in whole counts: half a count, carried by Nnr too
    assert p[0] + p[4] == pytest.approx(first, abs=0.5 * (1 + p[4] / p[0]))
    assert p[L] + p[L + 4] == pytest.approx(last)
    if cms:
        assert p[L + 4] == pytest.approx(0.67 * p[L])


@pytest.mark.parametrize('cms', [False, True])
def test_show_model_of_a_sequence_draws_the_first_and_the_last_spectrum(physics_app, tmp_path,
                                                                       monkeypatch, cms):
    """No =(X), a sequence mode: the table's model on the first and the last
    spectrum, each with its own baseline and N values -- where the sequence
    starts every spectrum from (in CMS with Nnr = 0.67 Ns too)."""
    app = physics_app
    redirect_params_dir_to_tmp(app, tmp_path)
    if cms:
        app.MS_fit.setChecked(True)
        app.on_ms_sms_changed(app.MS_fit)
    paths = _spectra(app, tmp_path, 3)
    app.params_table.select_model(1, 'Sextet')
    app.set_sequence_fitting_type(0)
    app.jn0_input.setText("16")
    app.pool = SerialPool()
    monkeypatch.setattr(sm.ShowModelThread, 'start', lambda thread: thread.run())

    app.showM_pressed()
    data = app.last_plot_data
    assert data['has_nbaseline'] and data['model'] == ['Sextet', 'Nbaseline', 'Sextet']
    assert data['labels'][0].startswith('1 of 3') and data['labels'][1].startswith('3 of 3')
    assert len(app.figure.axes) == 2
    assert "red" not in app.log.styleSheet().lower(), app.log.toPlainText()

    # the sequence starts the last spectrum with the Ns Show model drew
    started = {}
    monkeypatch.setattr(fitting_io, 'fit_model',
                        lambda _app, inputs, files, pool: started.update(p=inputs['p'].copy()) or {})
    fitting_io.fit_single_spectrum(app, paths[-1], app.pool,
                                   background=calculate_backgrounds(paths[-1:], app.calibration_path)[0])
    assert started['p'][0] == pytest.approx(data['p_flat'][len(data['p_flat']) // 2])


def test_a_linked_ns_is_never_estimated(physics_app, tmp_path, monkeypatch):
    """Ns linked to an Expression of the spectrum's N1 (N1*100): Show leaves the
    link in the table, Show model gives each spectrum its own value, and a
    sequence starts the last spectrum at its value -- none of them at an
    estimate from the counts."""
    app = physics_app
    redirect_params_dir_to_tmp(app, tmp_path)
    paths = _spectra(app, tmp_path, 3)                   # N1 = 10, 20, 30
    pt = app.params_table
    pt.select_model(1, 'Sextet')
    pt.select_model(2, 'Expression')
    model_io._set_row_param(pt.row_widgets[2], 0, 'N1*100', '', '', 'False')
    link = f'=[{NB + SEXTET},1]'                          # the Expression's slot
    _value_input(pt, 0, 0).setText(link)
    app.set_sequence_fitting_type(0)
    app.jn0_input.setText("16")
    app.pool = SerialPool()
    monkeypatch.setattr(sm.ShowModelThread, 'start', lambda thread: thread.run())

    app.show_pressed()
    assert _value_input(pt, 0, 0).text() == link
    app.showM_pressed()
    p = app.last_plot_data['p_flat']
    assert (p[0], p[len(p) // 2]) == pytest.approx((1000.0, 3000.0))
    assert "red" not in app.log.styleSheet().lower(), app.log.toPlainText()

    starts = []

    def start_only(func, x, y, p0, **kwargs):           # a "fit" that stays at its start
        starts.append(np.array(p0, dtype=float))
        fixed = {int(i) for i in np.ravel(kwargs['fix'])}
        free = [i for i in range(len(p0)) if i not in fixed]
        errors = np.full(len(p0), np.nan)
        errors[free] = 0.01
        return np.array(p0, dtype=float), errors, 1.0, np.eye(len(free)) * 1e-4, 1.0

    monkeypatch.setattr(fitting_io.mi, 'minimi_hi', start_only)
    fitting_io.fit_single_spectrum(app, paths[-1], app.pool,
                                   background=calculate_backgrounds(paths[-1:], app.calibration_path)[0],
                                   spectrum_parameters=one_model.spectra_of(app.parse_process_entries())[-1])
    assert starts[0][0] == pytest.approx(3000.0)


def test_a_one_model_fit_gives_every_spectrum_a_step_an_nbaseline_fit_none(physics_app, tmp_path,
                                                                           monkeypatch):
    """Real curves, the minimiser staying at the start: every spectrum of a
    one-model fit gets its step -- the same with the derivatives by
    differences as with the exact ones; a fit of one of the spectra, or of
    both with Nbaseline, gets none."""
    from test_exclusion_fit import _capture_minimiser
    app = physics_app
    paths = _spectra(app, tmp_path, 2)
    _sextet_with_independent_delta(app)
    app.jn0_input.setText("16")
    app.initialize_parameters()
    _capture_minimiser(monkeypatch)
    template = one_model.read_template(app)
    spectra = one_model.spectra_of(app.parse_process_entries())

    exact = one_model.fit(app, template, spectra, SerialPool())
    assert exact['success'], exact.get('message')
    steps = [exact['one_model'].step_of(k) for k in range(2)]
    assert all(step > 0 for step in steps)
    with monkeypatch.context() as patch:
        patch.setattr(fitting_io.md, 'uncovered', lambda model: ['by differences'])
        differences = one_model.fit(app, template, spectra, SerialPool())
    assert [differences['one_model'].step_of(k) for k in range(2)] == pytest.approx(steps, rel=1e-4)

    single = fitting_io.fit_single_spectrum(app, paths[0], SerialPool())
    pt = app.params_table
    pt.select_model(2, 'Nbaseline')
    pt.select_model(3, 'Sextet')
    nbaseline = fitting_io.fit_single_spectrum(app, paths[0], SerialPool())
    assert single['success'] and nbaseline['success'] and len(nbaseline['fit_quality']) == 2
    for quality in single['fit_quality'] + nbaseline['fit_quality']:
        assert 'step' not in quality and STEP not in [row[0] for row in quality['rows']]


def test_continue_with_individual_fit_fits_each_spectrum_alone_from_its_values(physics_app, tmp_path,
                                                                              monkeypatch):
    """Real curves, the minimiser staying at the start: the button fits every
    spectrum alone -- busy, as a fit -- in the template's layout, the shared T
    free, its N1 in the formula with the template's own slots, from its
    values in the simultaneous fit (its baseline too: not estimated again).
    Pressed again, it shows them without fitting again."""
    from test_exclusion_fit import _capture_minimiser
    app = physics_app
    _spectra(app, tmp_path, 2)
    _sextet_with_independent_delta(app)
    pt = app.params_table
    pt.select_model(2, 'Expression')
    model_io._set_row_param(pt.row_widgets[2], 0, f'p[{DELTA}]*N1', '', '', 'False')
    app.jn0_input.setText("16")
    app.initialize_parameters()
    calls = _capture_minimiser(monkeypatch)
    app._fit_links_snapshot = pt.get_link_snapshot()
    app._fit_model_snapshot = model_io.model_file_rows(app)
    joint = one_model.fit(app, one_model.read_template(app),
                          one_model.spectra_of(app.parse_process_entries()), SerialPool())
    fit = joint['one_model']
    L = fit.L
    fit.p[L + DELTA], fit.p[L] = 0.0625, 1234.5       # spectrum 2's own delta and Ns, as fitted
    app.on_one_model_fit_done(joint)
    monkeypatch.setattr(app, 'pool', SerialPool())
    monkeypatch.setattr(sm.IndividualFitThread, 'start', lambda thread: thread.run())
    started = len(calls)

    app.result_window.individual_button.click()
    alone = calls[started:]
    assert len(alone) == 2 and all(len(call['p0']) == L for call in alone)
    assert [call['Expr'] for call in alone] == [[f'p[{DELTA}]*(10.0)'], [f'p[{DELTA}]*(20.0)']]
    p0 = alone[1]['p0']
    assert (p0[DELTA], p0[0], p0[NB]) == (0.0625, 1234.5, fit.values(1)[NB])
    assert NB not in set(np.ravel(alone[1]['fix']).tolist())      # the shared T: free
    assert fit.individual.count() == 2 and app.individual_window.result is fit.individual
    assert app.result_window.result is fit and app.results_table.one_model is fit
    assert "Individual fit completed: 2 of 2 spectra fitted alone" in app.log.toPlainText()
    assert app.inprogress is False
    app.result_window.individual_button.click()
    assert len(calls) == started + 2


@pytest.mark.slow
def test_two_identical_spectra_fit_like_one_of_them(physics_app, tmp_path):
    """The same spectrum twice: the one-model fit gives each copy the delta a
    fit of the spectrum alone gives, and the shared T is that fit's T -- the
    joint result is each copy's own, so neither gains a step fitted alone."""
    app = physics_app
    redirect_params_dir_to_tmp(app, tmp_path)
    paths = _spectra(app, tmp_path, 2)
    _sextet_with_independent_delta(app)
    pt = app.params_table
    for col in range(2, SEXTET):                         # T and delta (and Ns) free only
        _fix_box(pt, 1, col).setChecked(True)
    app.jn0_input.setText("16")
    app.initialize_parameters()
    pool = SerialPool()

    template = one_model.read_template(app)
    spectra = one_model.spectra_of(app.parse_process_entries())
    joint = one_model.fit(app, template, spectra, pool)
    assert joint['success'], joint.get('message')
    fit = joint['one_model']

    single = fitting_io.fit_single_spectrum(app, paths[0], pool)
    assert single['success'], single.get('message')
    alone = single['parameters']

    assert abs(alone[DELTA] - 0.05) > 0.01 and alone[NB] > 2       # the fit did move
    for k in (0, 1):
        assert fit.values(k)[DELTA] == pytest.approx(alone[DELTA], abs=1e-4)  # error ~2e-3
        assert fit.values(k)[NB] == pytest.approx(alone[NB], rel=1e-3)     # shared T
        assert fit.values(k)[0] == pytest.approx(alone[0], rel=1e-4)       # own Ns
        assert fit.step_of(k) < 1e-2
    assert fit.chi2 == pytest.approx(single['chi2'], rel=0.01)
