"""The Library browser: its search by hyperfine parameters, and the picture of
the selected model.

Picking a submodel opens its hyperfine parameters under it (name | value | ±);
the list keeps the models with at least the set number of such components
whose parameters lie within value ± deviation (Library_io.count_matching).

The picture (library_preview) is the model of the file -- read as the table
reads it once the file is loaded (model_io.file_model_rows, model_from_rows)
-- on PREVIEW_POINTS velocities within ± the range set under it, with one
Gaussian source line, prepared once (preview_source). Enter in the browser
finishes a typed value; it does not load the model.
"""
import os

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QLineEdit, QListWidget, QPushButton, QSpinBox,
                               QTableWidget)

import syncmoss.models as m5
from syncmoss import Library_window
from syncmoss.constants import NAT_WIDTH, SMS_POL_DEFAULT
from syncmoss.constants import number_of_baseline_parameters as NB
from syncmoss.library_preview import (DEFAULT_RANGE, PREVIEW_FWHM, PREVIEW_JN, PREVIEW_POINTS,
                                      preview_curve, preview_ins, preview_source)
from syncmoss.model_io import file_model_rows, load_model_from_path, model_from_rows, read_model
from syncmoss.parameters_table import MODEL_OPTIONS
from syncmoss.result_window import _Canvas

from conftest import SerialPool

# one worker for the module: the picture's source is prepared once (source)
pytestmark = [pytest.mark.gui, pytest.mark.xdist_group("library_window")]

TESTS = os.path.dirname(os.path.abspath(__file__))
SHIPPED_LIBRARY = os.path.join(os.path.dirname(TESTS), 'syncmoss', 'Library')


def _row(values):
    """A .mdl parameter row: value, lower, upper, name, fix for each column."""
    return '\t'.join(f"{value}\t\t\t\tFalse" for value in values)


def _sextet(delta, field):
    return _row([0.5, delta, 0, field, 0.098, 0.1, 90, 0, 0, 0, 0, 0, 0, 3])


BASELINE = [10000] + [0] * (NB - 1)
SIDERITE = [0.5, 1.23, 0.9, 0.098, 0.1, 90, 0, 0, 1]

LIBRARY = {
    "Hematite.mdl": ["baseline\tSextet", "red\tred", _sextet(0.37, 51.8)],
    "Magnetite.mdl": ["baseline\tSextet\tSextet", "red\tred\tblue", _sextet(0.26, 49), _sextet(0.67, 46)],
    "Siderite.mdl": ["baseline\tDoublet", "red\tred", _row(SIDERITE)],
}


def _write_model(path, names, rows):
    """A .mdl file: the names, their colors, the baseline and *rows*."""
    lines = ['\t'.join(names), '\t'.join(['red'] * len(names)), _row(BASELINE)] + rows
    path.write_text('\n'.join(lines) + '\n', encoding="utf-8")
    return str(path)


def _library(tmp_path):
    library = tmp_path / "Library"
    library.mkdir()
    for name, lines in LIBRARY.items():
        text = '\n'.join(lines[:2] + [_row(BASELINE)] + lines[2:]) + '\n'
        (library / name).write_text(text, encoding="utf-8")
    return library


class _Window:
    """What the browser reads of the main window: busy, so no picture, unless a
    test gives it a pool."""

    def __init__(self, library_dir):
        self.library_dir = str(library_dir)
        self.messages = []
        self.inprogress = True

    def set_status(self, message, color=None):
        self.messages.append(message)


@pytest.fixture(scope="module")
def source():
    """The source of every picture, prepared as the browser prepares it."""
    return preview_source(SerialPool())


def test_hyperfine_search(qapp, tmp_path, monkeypatch):
    library = _library(tmp_path)
    seen = {}

    def fake_exec(dialog):
        combo = dialog.findChild(QComboBox)
        count = dialog.findChild(QSpinBox)
        listing = dialog.findChild(QListWidget)
        [table] = [t for t in dialog.findChildren(QTableWidget) if t.columnCount() == 3]

        def shown():
            return [listing.item(i).text() for i in range(listing.count())]

        seen['any'] = (shown(), table.isHidden())
        combo.setCurrentText('Sextet')
        seen['rows'] = [table.item(r, 0).text() for r in range(table.rowCount())]
        seen['visible'] = not table.isHidden()
        seen['sextets'] = shown()
        field = seen['rows'].index('H, T')
        table.item(field, 1).setText('48')
        table.item(field, 2).setText('2.5')                    # 45.5 .. 50.5 T
        seen['H 48 ± 2.5'] = shown()
        count.setValue(2)
        seen['two of them'] = shown()
        table.item(field, 2).setText('1')                      # 47 .. 49 T: one Sextet left
        seen['two, narrower'] = shown()
        combo.setCurrentText('Doublet')
        seen['doublet rows'] = [table.item(r, 0).text() for r in range(table.rowCount())]
        combo.setCurrentText('(any)')
        seen['any again'] = (shown(), table.isHidden())
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(QDialog, "exec", fake_exec)
    Library_window.open_library_model_dialog(_Window(library), None, 1, model_options=MODEL_OPTIONS)

    every = ["Hematite.mdl", "Magnetite.mdl", "Siderite.mdl"]
    assert seen['any'] == (every, True)
    assert seen['rows'] == ['δ, mm/s', 'ε, mm/s', 'H, T'] and seen['visible']
    assert seen['sextets'] == ["Hematite.mdl", "Magnetite.mdl"]
    assert seen['H 48 ± 2.5'] == ["Magnetite.mdl"]            # 49 and 46 T; not 51.8 T
    assert seen['two of them'] == ["Magnetite.mdl"]
    assert seen['two, narrower'] == []
    assert seen['doublet rows'] == ['δ, mm/s', 'ε, mm/s']      # the conditions went with the Sextet
    assert seen['any again'] == (every, True)


# ------------------------------------------------------------- the picture

def test_the_source_line_is_one_gaussian_of_the_fwhm_at_zero(source):
    w, position, a = preview_ins()
    sigma = w ** 2 + NAT_WIDTH / 2                    # TI's sum of Gaussians (models.TImod)

    def line(v):
        return a ** 2 * np.exp(-(v - position) ** 2 / (2 * sigma ** 2)) / sigma / np.sqrt(2 * np.pi)

    assert line(PREVIEW_FWHM / 2) / line(0) == pytest.approx(0.5)
    assert line(-PREVIEW_FWHM / 2) / line(0) == pytest.approx(0.5)
    # unit area, all of it inside the grid models.limits found for it (an SMS Norm is 1)
    assert a ** 2 == 1 and source['Norm'] == pytest.approx(1, rel=1e-6)


def _same(a, b):
    """read_model's tuples equal, part by part (arrays: values and type)."""
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return (isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == b.dtype
                and np.array_equal(a, b, equal_nan=True))
    return a == b


def test_a_file_reads_as_the_table_it_loads_into(physics_app, tmp_path):
    """The picture's model is the one Load model gives (each load takes
    seconds, so a few files): a shipped one with a link, one of the time a
    row had 17 columns (Distr, Expression, a Variables row shorter than now)
    and a Hamiltonian from before its texture axis was free, whose axis comes
    from the mode it is opened in -- that one in SMS and in CMS."""
    legacy = _write_model(tmp_path / "old Hamiltonian.mdl", ['baseline', 'Hamilton_mc'],
                          [_row([1, 0.3, 1.2, 30, 0.098, 0.1, 0.2, 40, 10, 30, 20, 15])])
    files = [os.path.join(SHIPPED_LIBRARY, 'Magnetite.mdl'), os.path.join(TESTS, 'data', 'Distr_distr.mdl')]
    differ, legacy_p = [], {}
    for cms, paths in ((False, files + [legacy]), (True, [legacy])):
        (physics_app.MS_fit if cms else physics_app.SMS_fit).setChecked(True)
        for path in paths:
            load_model_from_path(physics_app, path)
            from_file = model_from_rows(file_model_rows(path, cms))
            if not _same(from_file, read_model(physics_app, substitute_names=False)):
                differ.append((os.path.basename(path), 'CMS' if cms else 'SMS'))
        legacy_p[cms] = from_file[1]
    assert differ == []
    # the old row was upgraded (17 slots), its axis θk the mode's: h for SMS, the beam for CMS
    theta_k = NB + 12
    assert len(legacy_p[False]) == NB + 17 and (legacy_p[False][theta_k], legacy_p[True][theta_k]) == (90, 0)


@pytest.mark.parametrize("cms", [False, True], ids=['SMS', 'CMS'])
def test_the_picture_is_the_model_of_the_file(tmp_path, source, cms):
    """Links and an Expression applied (a Doublet with half the Sextet's T, its
    δ an Expression of the Sextet's); the Sextet a single crystal, which an
    SMS beam (polarized) and a CMS one (not) see apart."""
    sextet_at, doublet_at = NB, NB + 14
    expression_at = doublet_at + 9
    path = _write_model(tmp_path / "linked.mdl", ['baseline', 'Sextet', 'Doublet', 'Expression'], [
        _row([0.5, 0.2, 0, 33, 0.098, 0.1, 30, 0, 1, 0, 0, 0, 0, 3]),
        _row([f'=[{sextet_at},0.5]', f'=[{expression_at},1]', 0.8, 0.098, 0.1, 90, 0, 0, 1]),
        _row([f'p[{sextet_at + 1}]+1'])])
    p = np.array(BASELINE + [0.5, 0.2, 0, 33, 0.098, 0.1, 30, 0, 1, 0, 0, 0, 0, 3]
                 + [0.25, 0.2 + 1, 0.8, 0.098, 0.1, 90, 0, 0, 1] + [0.2 + 1], dtype=float)
    velocity_range = 6.0
    x, y = preview_curve(path, velocity_range, SerialPool(), source, cms, SMS_POL_DEFAULT)
    assert np.array_equal(x, np.linspace(-velocity_range, velocity_range, PREVIEW_POINTS))

    def model_at(pol):
        return np.asarray(m5.TI(x, p, ['Sextet', 'Doublet', 'Expression'], PREVIEW_JN, SerialPool(), source['x0'],
                                source['MulCo'], source['INS'], [], [], Met=0, Norm=source['Norm'], pol=pol,
                                Recon=[]), dtype=float)

    np.testing.assert_allclose(y, model_at(0.0 if cms else SMS_POL_DEFAULT), rtol=1e-12)
    assert not np.allclose(y, BASELINE[0])                              # lines there
    assert not np.allclose(model_at(0.0), model_at(SMS_POL_DEFAULT))    # the beam matters here


def test_a_model_of_several_spectra_has_no_picture(tmp_path, source):
    path = _write_model(tmp_path / "two spectra.mdl", ['baseline', 'Singlet', 'Nbaseline', 'Singlet'],
                        [_row([0.5, 0, 0.098, 0.1]), _row(BASELINE), _row([0.5, 0, 0.098, 0.1])])
    with pytest.raises(ValueError, match="several spectra"):
        preview_curve(path, DEFAULT_RANGE, SerialPool(), source, False, SMS_POL_DEFAULT)


def test_the_browser_draws_the_selected_model(qapp, tmp_path, monkeypatch, source):
    """The picture of the selected file at ± the range set under it; its
    source prepared once; none while a calculation runs or for a range that
    is no positive number."""
    prepared = []
    monkeypatch.setattr(Library_window, 'preview_source', lambda pool: prepared.append(pool) or source)
    window = _Window(_library(tmp_path))
    window.pool, window.inprogress = SerialPool(), False
    seen = {}

    def fake_exec(dialog):
        canvas = dialog.findChild(_Canvas)
        listing = dialog.findChild(QListWidget)
        [range_input] = [e for e in dialog.findChildren(QLineEdit) if e.toolTip().startswith("Velocity range")]

        def picture():
            [ax] = canvas.figure.axes
            return [line.get_xydata() for line in ax.lines], [text.get_text() for text in ax.texts]

        def set_range(text):
            range_input.setText(text)
            range_input.editingFinished.emit()

        seen['range shown'] = range_input.text()
        seen['Hematite'] = picture()
        set_range('4')
        seen['Hematite, ± 4'] = picture()
        listing.setCurrentRow(2)
        seen['Siderite, ± 4'] = picture()
        set_range('-1')
        seen['negative'] = picture()
        window.inprogress = True
        set_range('4')
        seen['busy'] = picture()
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(QDialog, "exec", fake_exec)
    Library_window.open_library_model_dialog(window, None, 1, model_options=MODEL_OPTIONS)

    def model(component, values, velocity_range):
        x = np.linspace(-velocity_range, velocity_range, PREVIEW_POINTS)
        return x, np.asarray(m5.TI(x, np.array(BASELINE + values, dtype=float), [component], PREVIEW_JN,
                                   SerialPool(), source['x0'], source['MulCo'], source['INS'], [], [], Met=0,
                                   Norm=source['Norm'], pol=SMS_POL_DEFAULT, Recon=[]), dtype=float)

    assert seen['range shown'] == f"{DEFAULT_RANGE:g}" and len(prepared) == 1
    hematite = [0.5, 0.37, 0, 51.8, 0.098, 0.1, 90, 0, 0, 0, 0, 0, 0, 3]
    for key, component, values, velocity_range in (('Hematite', 'Sextet', hematite, DEFAULT_RANGE),
                                                    ('Hematite, ± 4', 'Sextet', hematite, 4.0),
                                                    ('Siderite, ± 4', 'Doublet', SIDERITE, 4.0)):
        [xy], texts = seen[key]
        x, y = model(component, values, velocity_range)
        assert texts == [] and np.array_equal(xy[:, 0], x), key
        np.testing.assert_allclose(xy[:, 1], y, rtol=1e-12, err_msg=key)
    assert seen['negative'] == ([], ["± mm/s: a number above 0"])
    assert seen['busy'] == ([], ["No picture while a calculation runs"])


def test_enter_finishes_a_value_and_loads_nothing(qapp, tmp_path, monkeypatch, source):
    """Enter in the velocity range redraws, in a hyperfine value searches, on
    the list does nothing: the browser stays open and no button is shown as
    the one Enter presses (a click on OK loads the model). The picture is
    under the filters, its range under it."""
    import shiboken6
    monkeypatch.setattr(Library_window, 'preview_source', lambda pool: source)
    window = _Window(_library(tmp_path))
    window.pool, window.inprogress = SerialPool(), False
    shown, accepted, seen = [], [], {}

    def fake_exec(dialog):
        shown.append(dialog)
        dialog.accepted.connect(lambda: accepted.append(True))
        dialog.show()
        seen['default'] = [button.text() for button in dialog.findChildren(QPushButton) if button.isDefault()]
        canvas = dialog.findChild(_Canvas)
        listing = dialog.findChild(QListWidget)
        combo = dialog.findChild(QComboBox)
        [table] = [t for t in dialog.findChildren(QTableWidget) if t.columnCount() == 3]
        [range_input] = [e for e in dialog.findChildren(QLineEdit) if e.toolTip().startswith("Velocity range")]
        seen['left'] = canvas.parentWidget() is combo.parentWidget() is range_input.parentWidget()
        seen['below'] = range_input.geometry().top() > canvas.geometry().bottom()
        range_input.setText('4')
        QTest.keyClick(range_input, Qt.Key.Key_Return)
        seen['range'] = canvas.figure.axes[0].get_xlim()
        combo.setCurrentText('Sextet')
        field = [table.item(r, 0).text() for r in range(table.rowCount())].index('H, T')
        table.editItem(table.item(field, 1))
        editor = table.indexWidget(table.model().index(field, 1))
        QTest.keyClicks(editor, '49')
        QTest.keyClick(editor, Qt.Key.Key_Return)
        QApplication.processEvents()                        # the table takes the value
        seen['found'] = [listing.item(i).text() for i in range(listing.count())]
        QTest.keyClick(listing, Qt.Key.Key_Return)
        seen['open'] = dialog.isVisible()
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(QDialog, "exec", fake_exec)
    try:
        Library_window.open_library_model_dialog(window, None, 1, model_options=MODEL_OPTIONS)
    finally:
        for dialog in shown:
            shiboken6.delete(dialog)
    assert seen['default'] == [] and accepted == [] and seen['open']
    assert seen['left'] and seen['below']
    assert seen['range'] == (-4, 4)
    assert seen['found'] == ["Magnetite.mdl"]                 # H exactly 49 T
