"""
Module for handling spectra and model I/O operations.
Includes functions for loading, saving, and reading model files.

NOTE on widget navigation: this module (like fitting_io and instrumental_io)
reaches into the ParametersTable rows positionally. The layout contract is:
``row.layout().itemAt(0)`` = start widget (color btn @0, model btn @1), and
``row.layout().itemAt(col+1)`` = parameter widget for column ``col``, whose own
layout holds the name/fix row @0 (name label @0, fix checkbox @1), the value
QLineEdit @1 and the lower/upper bounds layout @2. Any change to the row layout
in parameters_table.py must keep these indices stable (or update every user of
:func:`_set_row_param` / :func:`read_model` / :func:`read_bounds_and_fix`).
"""

import os
import numpy as np
import re
from PySide6.QtWidgets import QFileDialog, QMessageBox
from syncmoss import exclusion_regions
from syncmoss.constants import (numco, number_of_baseline_parameters,
                                contrast_text_color, model_colors)
from syncmoss.Library_io import (LIBRARY_METADATA_FIELDS, LIBRARY_METADATA_DEFAULTS, compute_versioned_title_if_needed,
                                 is_color_line)
from syncmoss.legacy import ASM_P_NAME, ASM_P_SLOT, upgrade_mdl_row, normalize_legacy_model_name
from syncmoss.expression_eval import eval_expr
from syncmoss.spectrum_model import distr_texts, distr_t_texts, spectrum_texts, parse_spectrum_lines
from syncmoss.thickness_distribution import thickness_points
from syncmoss.spectrum_parameters import (
    substitute, names_used, missing_names, first_spectrum_parameters)


def mod_len_def(mod, include_special=True):
    """
    Calculate the number of parameters for a given model type.

    Heavily used across the package (fitting_io, instrumental_io, parameters_table,
    spectrum_plotter, syncmoss_main) to walk the flat parameter array model by model.

    Args:
        mod: Model name string
        include_special: If True, includes Distr/Corr/Expression parameters.
                        If False, excludes them (used for model parameter counting).
    
    Returns:
        int: Number of parameters
    """
    # Every component type is now the polarized model: the former scalar
    # asymmetry A was replaced by the orientation angles (theta_k, phi_h) plus
    # the uniaxial texture parameter A. 'Hamiltonian' keeps its crystal angles
    # (plus the turn alpha_k), then the texture axis (theta_k, phi_h) and THREE
    # mosaic order parameters (A, Am, Ah) instead; it supersedes the deprecated
    # 'Hamilton_mc' (12) and 'Hamilton_pc' (9), whose counts stay listed only so
    # an old model file still walks. See syncmoss.legacy for how pre-merge model
    # files / presets (the two old Hamiltonian names and the 15-slot Hamiltonian
    # before its axis was free) are upgraded to these counts.
    base_params = int(
        4 * (mod == 'Singlet') + 9 * (mod == 'Doublet') + 14 * (mod == 'Sextet') +
        14 * (mod == 'Relax_2S') +
        11 * (mod == 'Relax_MS') + 15 * (mod == 'ASM') + 27 * (mod == 'SCDW') +
        17 * (mod == 'Hamiltonian') + 12 * (mod == 'Hamilton_mc') +
        9 * (mod == 'Hamilton_pc') + numco * (mod == 'Variables') + 17 * (mod == 'MDGD') +
        4 * (mod == 'Spectrum') +  # T, δ, G and the placeholder of its line-set text

        number_of_baseline_parameters * (mod == 'Nbaseline')  # Nbaseline has baseline parameters
        # 'Layer' has 0 parameters (handled by the default for unknown names).
    )
    
    if include_special:
        # 'Recon' keeps a CONSTANT footprint of 7 flat slots regardless of Num:
        # par, L, R, Num, D_dif, D_dif2 and a single weight-vector placeholder.
        # The Num free reconstruction weights ride in a parallel list (like a
        # Distr's PDF string in Distri), so parameter counting / =[links] / p[i]
        # expressions never shift with Num. See read_model's 'Recon' branch.
        # 'Distr_T' (the sample's thickness distribution): lambda, L, R, Num and the
        # placeholder of its PDF text, the layout of a Distr.
        base_params += (5 * (mod == 'Distr') + 2 * (mod == 'Corr') + 1 * (mod == 'Expression')
                        + 7 * (mod == 'Recon') + 5 * (mod == 'Distr_T'))

    return base_params


def _set_row_param(row_widget, col, value, lower, upper, fix_str):
    """Write one parameter (value, bounds, fix state) into a table-row column.

    ``col`` is the 0-based parameter column; the widget layout contract is
    described in the module docstring. Silently ignores columns beyond the
    row's widget count (rows are built with a fixed number of columns).
    """
    if col + 1 >= row_widget.layout().count():
        return
    param_widget = row_widget.layout().itemAt(col + 1).widget()
    param_widget.layout().itemAt(1).widget().setText(value)

    bounds_layout = param_widget.layout().itemAt(2).layout()
    bounds_layout.itemAt(0).widget().setText(lower)
    bounds_layout.itemAt(1).widget().setText(upper)

    fix_cb = param_widget.layout().itemAt(0).layout().itemAt(1).widget()
    fix_cb.setChecked(str(fix_str).lower() == 'true')


def _pick_model_file(main_window, caption):
    """Ask the user for a .mdl file and return its path ('' when canceled)."""
    file_path, _ = QFileDialog.getOpenFileName(
        main_window,
        caption,
        main_window.workfolder,
        "Model files (*.mdl);;All files (*.*)"
    )
    return file_path


def load_model(main_window):
    """
    Load a model from a .mdl or .txt file and apply it to the parameters table.

    Replaces the whole table (baseline included). To merge a file into the
    current model instead, use :func:`append_model_via_dialog`.

    Args:
        main_window: The main PhysicsApp window instance
    """
    file_path = _pick_model_file(main_window, "Pick a model...")

    if not file_path:
        main_window.set_status("Selection was canceled", "orange")
        return

    if _load_model_from_path_impl(main_window, file_path):
        offer_exclusion_regions(main_window, file_path)


def offer_exclusion_regions(main_window, file_path):
    """After *Load model*: the exclusion regions a fit result's model carries
    (exclusion_regions.model_line) are offered. No changes nothing; Yes makes
    them the regions in use (PhysicsApp.apply_exclusion_regions_from)."""
    name = os.path.basename(file_path)
    try:
        regions = exclusion_regions.read_model_file(file_path)
    except (OSError, ValueError) as e:
        main_window.set_status(f"Model loaded; its exclusion regions were not read: {e}", "orange")
        return
    if regions and ask_apply_exclusion_regions(main_window, regions):
        main_window.apply_exclusion_regions_from(regions, name)


def ask_apply_exclusion_regions(main_window, regions):
    """Yes/No: apply the exclusion regions saved with the model just loaded?"""
    reply = QMessageBox.question(
        main_window, 'Exclusion regions',
        f"Apply the exclusion regions saved with this model?\n{exclusion_regions.format_regions(regions)}",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.Yes)
    return reply == QMessageBox.StandardButton.Yes


def append_model_via_dialog(main_window, insert_row):
    """
    Ask for a .mdl file and concatenate its components into the current model.

    The file-browser twin of the Library append: the picked file's baseline is
    dropped and its components are inserted at ``insert_row``, with their
    parameter references re-indexed by :func:`_remap_reference_text`. Both entry
    points share :func:`load_model_from_path`, so the two behave identically.

    Args:
        main_window: The main PhysicsApp window instance
        insert_row: Table row the components are inserted at (never the baseline)
    """
    file_path = _pick_model_file(main_window, "Pick a model to add...")
    if not file_path:
        main_window.set_status("Selection was canceled", "orange")
        return
    load_model_from_path(main_window, file_path, insert_row=insert_row)


def load_model_from_path(main_window, file_path, insert_row=None):
    """
    Load a model from a known file path and apply it to the parameters table.

    Args:
        main_window: The main PhysicsApp window instance
        file_path: Absolute path to a model file
        insert_row: When given, APPEND the file's components at this row (the
                    file's baseline is ignored and the current one kept);
                    when None, replace the whole table.
    """
    if not file_path:
        main_window.set_status("Selection was canceled", "orange")
        return
    _load_model_from_path_impl(main_window, file_path, insert_row=insert_row)


def _last_parameter_index_before_row(params_table, row):
    """Return global parameter index of the last parameter before row."""
    row = max(0, min(row, len(params_table.row_params)))
    for rr in range(row - 1, -1, -1):
        if params_table.row_params[rr] > 0:
            return int(sum(params_table.row_params[:rr + 1]) - 1)
    return -1


def _remap_reference_text(text, z_value):
    """Remap parameter references of a model being appended to the current one.

    Used by every append path (Library browser and 'Load model' file browser):
    the appended file's own baseline is discarded, so its component parameters
    land at a different flat index than they had in the file. Parameter indices
    are 0-based, and the first ``number_of_baseline_parameters`` belong to the
    baseline.

    Rules:
    - a reference to a BASELINE parameter (``X < number_of_baseline_parameters``)
      is kept verbatim: the destination baseline is the one that survives, and
      its parameters sit at exactly the same indices in both models.
    - any other reference is shifted onto the appended rows:
      ``=[X,Y]`` -> ``=[Z+X-number_of_baseline_parameters+1,Y]`` and
      ``p[X]``   -> ``p[Z+X-number_of_baseline_parameters+1]``, where ``Z`` is
      the index of the last parameter before the insertion point (so the shift
      is a no-op when appending directly after the baseline).
    """
    if not isinstance(text, str) or not text:
        return text

    def new_index(x):
        # Baseline links must survive the append untouched.
        if x < number_of_baseline_parameters:
            return x
        return z_value + x - number_of_baseline_parameters + 1

    def repl_ref(m):
        y = m.group(2)
        return f"=[{new_index(int(m.group(1)))},{y}]"

    def repl_p(m):
        return f"p[{new_index(int(m.group(1)))}]"

    out = re.sub(r"=\[(\d+)\s*,\s*([^\]]+)\]", repl_ref, text)
    out = re.sub(r"p\[(\d+)\]", repl_p, out)
    return out


def read_mdl_lines(file_path):
    """The lines of a .mdl file split at their tabs, as the loader and
    file_model_rows read them: empty and comment lines skipped, a very old
    baseline row (one that starts with 'False') given its four missing fields
    in front; and whether the second line holds the colors (Library_io's
    is_color_line, so both accept the same files; a file written before the
    colors has its first row there). ValueError for a file without lines."""
    with open(file_path, 'r', encoding='utf-8') as file:
        lines = [line.rstrip('\n') for line in file if line.strip() and not line.lstrip().startswith('#')]
    M_list = [line.split('\t') for line in lines]
    if not M_list:
        raise ValueError("Model file is empty")
    for line in M_list:
        if line[0] == 'False':
            line[0:0] = ['', '', '', '']
    return M_list, len(M_list) > 1 and is_color_line(M_list[1])


def _load_model_from_path_impl(main_window, file_path, insert_row=None):
    try:
        M_list, has_colors = read_mdl_lines(file_path)
        # A 'Hamiltonian' saved before its texture axis was free gets the axis its
        # angles were read from: h for SMS, the beam k for CMS (syncmoss.legacy).
        cms = bool(getattr(main_window, 'MS_fit', None) is not None and main_window.MS_fit.isChecked())

        # The file's colors; an old model without them keeps the current ones
        loaded_colors = []
        if has_colors:
            loaded_colors = M_list[1]
        elif len(M_list) > 1:
            loaded_colors = main_window.model_colors[:len(M_list[0])]

        if insert_row is not None:
            insert_row = int(insert_row)
            insert_row = max(1, min(insert_row, len(main_window.params_table.row_widgets) - 1))

            # Build source model list without baseline (first entry)
            source_models = M_list[0][1:] if len(M_list[0]) > 1 else []
            param_start_idx = 2 if has_colors else 1

            # Reference remap anchor from existing destination table
            z_value = _last_parameter_index_before_row(main_window.params_table, insert_row)

            # Keep only rows that are actual models to be appended
            active_src_indices = [
                idx for idx, mod in enumerate(source_models)
                if mod.strip() and mod.strip() not in ['None', 'baseline']
            ]

            # Insert from end so repeated inserts at same row preserve order
            for src_idx in reversed(active_src_indices):
                model_name = source_models[src_idx].strip()
                # Insert blank row then select model
                main_window.params_table.select_model(insert_row, 'Insert')
                main_window.params_table.select_model(insert_row, model_name)

            # Fill inserted rows in final order using ONE fixed Z anchor.
            # This avoids iterative drift from repeated row insert/update cycles.
            for j, src_idx in enumerate(active_src_indices):
                dst_row = insert_row + j

                # Load row parameter data corresponding to this source model row
                row_data_idx = param_start_idx + src_idx + 1  # +1 skips baseline parameter row
                if row_data_idx >= len(M_list):
                    continue

                row_data = M_list[row_data_idx]
                # Upgrade a pre-merge (scalar) submodel row to the polarized layout.
                row_data = upgrade_mdl_row(normalize_legacy_model_name(source_models[src_idx]), row_data,
                                           cms=cms)
                num_params = len(row_data) // 5
                dst_row_widget = main_window.params_table.row_widgets[dst_row]

                for i in range(min(num_params, numco)):
                    base_idx = i * 5
                    if base_idx + 4 >= len(row_data):
                        break

                    _set_row_param(
                        dst_row_widget, i,
                        _remap_reference_text(row_data[base_idx], z_value),
                        _remap_reference_text(row_data[base_idx + 1], z_value),
                        _remap_reference_text(row_data[base_idx + 2], z_value),
                        row_data[base_idx + 4],
                    )

            main_window.params_table.update_distr_corr_highlights()
            appended = len(active_src_indices)
            main_window.set_status(
                f"Added {appended} submodel(s) from {os.path.basename(file_path)}", "green")
            return True

        # Clear existing models by setting them to None (instead of deleting to preserve color order)
        for i in range(1, len(main_window.params_table.row_widgets)):  # Skip baseline
            main_window.params_table.select_model(i, 'None')

        # Load model names for each row (starting from row 1, row 0 is always baseline)
        num_rows_to_load = min(len(main_window.params_table.row_widgets) - 1, len(M_list[0]) - 1)
        for i in range(1, num_rows_to_load + 1):
            if i < len(M_list[0]):
                # Map any pre-merge name (e.g. 'Doublet_(thick)') to its current
                # name so the row can be built with the polarized model.
                model_name = normalize_legacy_model_name(M_list[0][i])
                if model_name and model_name != 'None':
                    main_window.params_table.select_model(i, model_name)

        # Assign loaded colors to model_colors
        for i in range(min(len(loaded_colors), len(main_window.model_colors))):
            main_window.model_colors[i] = loaded_colors[i]

        # Update color button styles
        for r in range(1, len(main_window.params_table.row_widgets)):
            if r < len(main_window.model_colors):
                color = main_window.model_colors[r]
                row_widget = main_window.params_table.row_widgets[r]
                start_widget = row_widget.layout().itemAt(0).widget()
                color_btn = start_widget.layout().itemAt(0).widget()
                bg_color = color if color.startswith('#') else main_window.params_table.get_color_from_code(color)
                color_btn.setStyleSheet(f"background-color: {bg_color}; color: {contrast_text_color(color)};")

        # Load parameter data for each row (starting from row 0)
        param_start_idx = 2 if has_colors else 1
        for k in range(len(M_list) - param_start_idx):  # Skip header and colors if present
            if k >= len(main_window.params_table.row_widgets):
                break

            row_data = M_list[k + param_start_idx]
            # Upgrade a pre-merge (scalar) component row to the current polarized
            # layout (insert theta_k/phi_h, remap the asymmetry). No-op for files
            # already in the new layout. Row k's model name is M_list[0][k].
            if k >= 1 and k < len(M_list[0]):
                row_data = upgrade_mdl_row(normalize_legacy_model_name(M_list[0][k]), row_data, cms=cms)
            num_params = len(row_data) // 5  # Each param has 5 fields: value, lower, upper, name?, fix

            for i in range(num_params):
                if i >= numco:
                    break

                base_idx = i * 5
                if base_idx + 4 >= len(row_data):
                    break

                # Each param has 5 fields: value, lower, upper, name (unused), fix
                _set_row_param(
                    main_window.params_table.row_widgets[k], i,
                    row_data[base_idx],
                    row_data[base_idx + 1],
                    row_data[base_idx + 2],
                    row_data[base_idx + 4],
                )

        # Special handling for baseline shifting (similar to original code)
        if len(main_window.params_table.row_widgets) > 0:
            baseline_row = main_window.params_table.row_widgets[0]
            # Check if we need to shift baseline parameters (when position 7 value is empty)
            if baseline_row.layout().count() > 8:
                param_widget_7 = baseline_row.layout().itemAt(8).widget()
                value_input_7 = param_widget_7.layout().itemAt(1).widget()
                if value_input_7.text() == '':
                    # Shift values from positions 4,5,6,7,8 to positions 3,4,5,6,7
                    for shift in range(7, 3, -1):
                        if shift + 1 < baseline_row.layout().count():
                            src_widget = baseline_row.layout().itemAt(shift + 1).widget()
                            dst_widget = baseline_row.layout().itemAt(shift).widget()

                            # Copy value
                            src_value = src_widget.layout().itemAt(1).widget().text()
                            dst_widget.layout().itemAt(1).widget().setText(src_value)

                            # Copy bounds
                            src_bounds = src_widget.layout().itemAt(2).layout()
                            dst_bounds = dst_widget.layout().itemAt(2).layout()
                            dst_bounds.itemAt(0).widget().setText(src_bounds.itemAt(0).widget().text())
                            dst_bounds.itemAt(1).widget().setText(src_bounds.itemAt(1).widget().text())

                            # Copy fix
                            src_fix = src_widget.layout().itemAt(0).layout().itemAt(1).widget().isChecked()
                            dst_widget.layout().itemAt(0).layout().itemAt(1).widget().setChecked(src_fix)

                    # Set specific values to 0
                    param_widget_4 = baseline_row.layout().itemAt(4).widget()
                    param_widget_8 = baseline_row.layout().itemAt(8).widget()
                    param_widget_4.layout().itemAt(1).widget().setText('0')
                    param_widget_8.layout().itemAt(1).widget().setText('0')

                    # Clear bounds for positions 3 and 7
                    param_widget_3 = baseline_row.layout().itemAt(3).widget()
                    param_widget_7 = baseline_row.layout().itemAt(7).widget()

                    bounds_3 = param_widget_3.layout().itemAt(2).layout()
                    bounds_7 = param_widget_7.layout().itemAt(2).layout()

                    bounds_3.itemAt(0).widget().setText('')
                    bounds_3.itemAt(1).widget().setText('')
                    bounds_7.itemAt(0).widget().setText('')
                    bounds_7.itemAt(1).widget().setText('')

                    # Set fixes for positions 3 and 7
                    param_widget_3.layout().itemAt(0).layout().itemAt(1).widget().setChecked(True)
                    param_widget_7.layout().itemAt(0).layout().itemAt(1).widget().setChecked(True)

        # A loaded 'par' that happens to equal the auto-filled default emits no
        # textChanged, so re-draw the grey frames once the whole table is in.
        main_window.params_table.update_distr_corr_highlights()
        main_window.set_status("Model loaded successfully", "green")
        return True

    except Exception as e:
        main_window.set_status(f"Could not load model: {str(e)}", "red")
        return False


def model_file_rows(main_window):
    """The parameters table as a .mdl file holds it: ``(names, colors, rows)``.

    ``rows[k]`` has one ``[value, lower, upper, name, fix]`` entry per column of
    the k-th written row (``fix`` is 'True'/'False'). Always keeps the baseline
    (row 0) and drops empty model rows (model name 'None') so the saved file
    stays clean. Empty rows carry no parameters, so dropping them keeps the
    parameter references (=[X,Y] / p[X]) intact for loading.
    """
    kept_rows = []
    for row_idx, row_widget in enumerate(main_window.params_table.row_widgets):
        model_btn = row_widget.layout().itemAt(0).widget().layout().itemAt(1).widget()
        if row_idx == 0 or model_btn.text() != 'None':
            kept_rows.append((row_idx, row_widget, model_btn.text()))

    model_names = [name for _, _, name in kept_rows]
    colors = [main_window.model_colors[row_idx]
              if row_idx < len(main_window.model_colors) else ''
              for row_idx, _, _ in kept_rows]

    rows = []
    for row_idx, row_widget, model_name in kept_rows:
        row_data = []
        for param_idx in range(1, row_widget.layout().count()):
            param_widget = row_widget.layout().itemAt(param_idx).widget()
            if param_widget:
                # Value
                value_input = param_widget.layout().itemAt(1).widget()
                value = value_input.text()

                # Bounds
                bounds_layout = param_widget.layout().itemAt(2).layout()
                lower_input = bounds_layout.itemAt(0).widget()
                upper_input = bounds_layout.itemAt(1).widget()
                lower = lower_input.text()
                upper = upper_input.text()

                # Name: empty, but ASM's P(m) -- so that a file before it (m) is told apart
                name = ASM_P_NAME if model_name == 'ASM' and param_idx - 1 == ASM_P_SLOT else ''

                # Fix
                top_layout = param_widget.layout().itemAt(0).layout()
                fix_cb = top_layout.itemAt(1).widget()
                fix = 'True' if fix_cb.isChecked() else 'False'

                row_data.append([value, lower, upper, name, fix])
        rows.append(row_data)

    return model_names, colors, rows


# Components whose LAST slot is a text — the expression, the PDF string, the
# Recon weight vector or a Spectrum's line set — with only a placeholder entry
# in the flat parameters.
TEXT_SLOT_MODELS = ('Expression', 'Distr', 'Corr', 'Recon', 'Spectrum', 'Distr_T')


def fitted_model_rows(model_rows, parameters, recon_weights=(), keep_independent=False):
    """*model_rows* with a fit's result written in: the model a result is saved with.

    *model_rows* is :func:`model_file_rows` taken when the fit started, so the
    links, fixed values, bounds and expressions are exactly the fitted ones,
    whatever the table holds by now. The walk is read_model's: the baseline's
    parameters, then ``mod_len_def(name)`` columns per component, so column j
    of a row is one entry of *parameters*. A free number takes its fitted value
    (the digits ``_param.txt`` carries); a link ``=[X,Y]``, a fixed value and an
    expression text stay as they are. The one text a fit changes, a Recon's
    weight vector, gets the fitted weights (*recon_weights*, in table order).

    A free independent ``=(X)`` keeps its brackets around the fitted value --
    a fit of one spectrum fits it like any parameter -- unless
    *keep_independent*: the simultaneous one-model fit gave it a value per
    spectrum, so its X stays the start value it was.

    Returns None for no *model_rows* (a result that no fit produced).
    """
    if model_rows is None:
        return None
    model_names, colors, rows = model_rows
    recon_iter = iter(recon_weights)
    fitted_rows = []
    start = 0
    for k, (name, row_data) in enumerate(zip(model_names, rows)):
        row_data = [list(field) for field in row_data]
        count = number_of_baseline_parameters if k == 0 else mod_len_def(name)
        for col in range(min(count, len(row_data))):
            field = row_data[col]
            if name in TEXT_SLOT_MODELS and col == count - 1:
                weights = next(recon_iter, None) if name == 'Recon' else None
                if weights is not None:
                    field[0] = ','.join(repr(float(w)) for w in np.ravel(weights))
            elif (not field[0].strip().startswith('=[') and field[4] != 'True'
                  and start + col < len(parameters)):
                fitted = repr(float(parameters[start + col]))
                if not field[0].strip().startswith('=('):
                    field[0] = fitted
                elif not keep_independent:
                    field[0] = f'=({fitted})'
        start += count
        fitted_rows.append(row_data)
    return model_names, colors, fitted_rows


def _write_model_file(main_window, file_path, model_rows, comment=None, metadata=None, exclusion=()):
    """Write *model_rows* (see :func:`model_file_rows`) as the .mdl *file_path*;
    *exclusion*, a fit result's exclusion regions (:func:`_write_model_lines`).
    Its folder is created when it does not exist yet (the save path of several
    spectra is a new ``result`` folder).

    Returns True when the file was written, False when that failed.
    """
    try:
        folder = os.path.dirname(file_path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(file_path, 'w', encoding='utf-8') as f:
            if isinstance(metadata, dict):
                metadata_to_write = dict(LIBRARY_METADATA_DEFAULTS)
                for k in LIBRARY_METADATA_FIELDS:
                    if k in metadata:
                        metadata_to_write[k] = str(metadata[k]).strip()
                for key in LIBRARY_METADATA_FIELDS:
                    f.write(f"#@{key} {metadata_to_write[key]}\n")

            if comment is not None and str(comment).strip() != '':
                for line in str(comment).splitlines():
                    f.write(f"#@Comment {line}\n")

            _write_model_lines(f, model_rows, exclusion)

        main_window.set_status("Model saved successfully", "green")
        return True

    except Exception as e:
        main_window.set_status(f"Could not save model: {str(e)}", "red")
        return False


def _write_model_lines(f, model_rows, exclusion=()):
    """The exclusion regions a fit result's model carries, when there are any
    (exclusion_regions.model_line: a '#' line, which the model reader skips);
    then model names (first row), colors (second row), then one line of
    parameter data per kept row."""
    if exclusion:
        f.write(exclusion_regions.model_line(exclusion) + '\n')
    model_names, colors, rows = model_rows
    f.write('\t'.join(model_names) + '\n')
    f.write('\t'.join(colors) + '\n')
    for row_data in rows:
        f.write('\t'.join(text for field in row_data for text in field) + '\n')


def write_result_model(file_path, model_rows, exclusion=()):
    """Write a fit result's model (:func:`fitted_model_rows`) to *file_path*
    without asking or reporting -- a sequence writes one for every spectrum --
    with the exclusion regions its fit left out (*exclusion*).
    Raises OSError when it cannot."""
    with open(file_path, 'w', encoding='utf-8') as f:
        _write_model_lines(f, model_rows, exclusion)


def _save_model_to_file(main_window, file_path, comment=None, metadata=None):
    """
    Internal function to save the model data to a file.

    Args:
        main_window: The main PhysicsApp window instance
        file_path: The path to save the file to
    """
    return _write_model_file(main_window, file_path, model_file_rows(main_window),
                             comment=comment, metadata=metadata)


# The model saved alongside a fit result is named apart from the user's own
# "Save model" file, so saving a result can never overwrite the model they are
# working on: <base>_result_model.mdl next to <base>_param.txt & co.
RESULT_MODEL_SUFFIX = '_result_model'

# The file types SYNCmoss reads or writes. Only these count as an extension when
# a save path is turned into a base name, so a sample called Fe_4.2K keeps its
# ".2K" (os.path.splitext would cut it to Fe_4).
KNOWN_EXTENSIONS = ('.dat', '.spc', '.exp', '.txt', '.mdl',
                    '.mca', '.cmca', '.ws5', '.w98', '.moe', '.m1', '.mcs')


def strip_known_extension(path):
    """*path* without its extension, when that is one of KNOWN_EXTENSIONS.

    ``Fe_4.2K.dat`` -> ``Fe_4.2K``; ``Fe_4.2K`` and ``my.data/run1`` stay as they are.
    """
    root, extension = os.path.splitext(path)
    return root if extension.lower() in KNOWN_EXTENSIONS else path


def result_model_path(base_path):
    """The .mdl saved together with a fit result: ``<base>_result_model.mdl``.

    *base_path* is the base every result file is named from, so the model sits
    next to ``<base>_param.txt`` under the same name.
    """
    return base_path + RESULT_MODEL_SUFFIX + '.mdl'


def model_path_for_save_path(save_path_text, workfolder):
    """The .mdl file the "Save model" button writes for *save_path_text*.

    ``save_path`` is often the spectrum path itself, extension included, and the
    model gets ``.mdl`` in place of that extension. Only a known extension is
    replaced (:func:`strip_known_extension`), so neither a dotted sample name
    (``Fe_4.2K``) nor a dotted folder name loses anything.
    """
    save_path_text = (save_path_text or '').strip()
    if not save_path_text:
        return os.path.join(workfolder, "model.mdl")
    if os.path.isdir(save_path_text):
        return os.path.join(save_path_text, "model.mdl")

    file_path = strip_known_extension(save_path_text) + '.mdl'
    if not os.path.isabs(file_path):
        file_path = os.path.join(workfolder, file_path)
    return file_path


def _confirm_overwrite(main_window, file_path):
    """True unless *file_path* exists and the user declines to overwrite it."""
    if not os.path.exists(file_path):
        return True
    reply = QMessageBox.question(
        main_window,
        'File exists',
        f'File {file_path} already exists. Overwrite?',
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No
    )
    if reply == QMessageBox.StandardButton.No:
        main_window.set_status("Saving canceled", "orange")
        return False
    return True


def save_model(main_window):
    """
    Save the current model to a .mdl file based on the save path field.

    Args:
        main_window: The main PhysicsApp window instance

    Returns:
        True when the file was written, False when it was canceled or failed.
    """
    workfolder = main_window.workfolder or os.getcwd()
    file_path = model_path_for_save_path(main_window.save_path.text(), workfolder)
    if not _confirm_overwrite(main_window, file_path):
        return False
    return _save_model_to_file(main_window, file_path)


def save_result_model(main_window, file_path, model_rows, exclusion=()):
    """Write a fit result's model (:func:`fitted_model_rows`) to *file_path*,
    with the exclusion regions its fit left out (*exclusion*).

    Asks before overwriting, like "Save model". True when the file was written.
    """
    if not _confirm_overwrite(main_window, file_path):
        return False
    return _write_model_file(main_window, file_path, model_rows, exclusion=exclusion)


def save_model_as(main_window):
    """
    Save the current model to a .mdl file using file dialog.

    Args:
        main_window: The main PhysicsApp window instance

    Returns:
        True when the file was written, False when it was canceled or failed.
    """
    workfolder = main_window.workfolder or os.getcwd()
    file_path, _ = QFileDialog.getSaveFileName(
        main_window,
        "Save model as...",
        workfolder,
        "Model files (*.mdl);;All files (*.*)"
    )

    if not file_path:
        main_window.set_status("Saving canceled", "orange")
        return False

    # Ensure .mdl extension
    if not file_path.lower().endswith('.mdl'):
        file_path += '.mdl'

    return _save_model_to_file(main_window, file_path)


def save_model_to_library(main_window, title, comment=None, metadata=None, notify_rename=False):
    """Save current model to internal Library folder with optional comment."""
    model, *_ = read_model(main_window)
    if 'Nbaseline' in model:
        main_window.set_status("Model with 'Nbaseline' could not be saved to library", "orange")
        return False

    title = (title or '').strip()
    if not title:
        main_window.set_status("Library title is empty", "orange")
        return False

    library_dir = main_window.library_dir
    os.makedirs(library_dir, exist_ok=True)
    final_title, version_idx = compute_versioned_title_if_needed(library_dir, title)
    file_path = os.path.join(library_dir, f"{final_title}.mdl")

    if notify_rename and version_idx is not None:
        msg = QMessageBox(main_window)
        msg.setIcon(QMessageBox.Icon.Question)
        msg.setWindowTitle('Library title exists')
        msg.setText(f"Such title already exists. It will become ({version_idx}).")
        msg.setInformativeText("Are you sure you want to add the same sample to the library?")
        add_btn = msg.addButton('add', QMessageBox.ButtonRole.AcceptRole)
        skip_btn = msg.addButton('do not add', QMessageBox.ButtonRole.RejectRole)
        msg.setDefaultButton(skip_btn)
        msg.exec()
        if msg.clickedButton() is not add_btn:
            main_window.set_status("Saving to library canceled", "orange")
            return False

    return _save_model_to_file(main_window, file_path, comment=comment, metadata=metadata)


def expression_model_rows(main_window, expression):
    """The model file of a predefined expression (see expressions_io), as
    :func:`model_file_rows` gives one: the table's baseline and a single
    Expression row holding *expression*."""
    names, colors, rows = model_file_rows(main_window)
    expression_row = [[expression, '', '', '', 'True']] + [['', '', '', '', 'False']] * (numco - 1)
    # The Expression row is never drawn; any colour keeps the colour line non-empty.
    return [names[0], 'Expression'], [colors[0], model_colors[0]], [rows[0], expression_row]


def save_expression_model(main_window, file_path, expression, comment=None):
    """Write a predefined expression as the .mdl *file_path*, its *comment* as
    ``#@Comment`` lines like a Library model's. True when it was written."""
    return _write_model_file(main_window, file_path,
                             expression_model_rows(main_window, expression), comment=comment)


def split_link_field(text):
    """``(source parameter index, factor)`` of a parameter LINK field ``=[X,Y]``.

    Returns None when the text is not a usable link: a plain number, an empty
    field, or a link with one half still missing (``=[,1]``, ``=[3,]``,
    ``=[,]``). The table deliberately lets those half-written forms be TYPED, so
    that one of the two numbers can be deleted and retyped instead of having to
    be overtyped; Show model / Fit refuse them up front (see
    ParametersTable.get_empty_parameter_slots).
    """
    text = str(text).strip()
    if not (text.startswith('=[') and text.endswith(']')):
        return None
    parts = text[2:-1].split(',')
    if len(parts) != 2:
        return None
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return None


def split_independent_field(text):
    """Start value X of an INDEPENDENT parameter field ``=(X)``.

    ``=(X)`` marks a parameter the simultaneous one-model fit fits with a value
    of its own in every spectrum, all of them starting from X (every other free
    parameter has one value shared by all the spectra). Any other calculation
    takes it as the plain number X. Returns None when the text is not a finished
    one: a number, a link, or ``=()`` still waiting for its X.
    """
    text = str(text).strip()
    if not (text.startswith('=(') and text.endswith(')')):
        return None
    try:
        return float(text[2:-1])
    except ValueError:
        return None


def resolve_link_chains(con1, con2, con3):
    """The links of read_model with every chain followed to its end.

    A link may point at a parameter that is a link itself: C = [B, f2] with
    B = [A, f1] is C = f1*f2*A. Everything that applies the links does it in
    ONE pass, each link from the value its source holds at that moment
    (minimi_hi on every trial point and in its Jacobian, the fit's start,
    Show model), so a chain came out right only when B happened to come
    before C, and the Jacobian never carried a step of A on to C. Handed on as
    a link to the end of its chain -- the first parameter that is no link --
    every link is right in that one pass. A link without a chain is returned
    untouched.

    A chain that comes back to a link it has passed (A -> A, A -> B -> A,
    A -> B -> C -> B) never ends; its links are left as they are, and Show
    model / Fit refuse to start (ParametersTable.get_link_loops).

    Returns:
        (con2, con3, looped): the sources and factors, and ``{target: path}``
        for every link whose chain never ends, path being the parameters it
        passes through until one comes back (A, B, C, B).
    """
    links = {int(t): (int(s), f) for t, s, f in zip(con1, con2, con3)}
    con2 = np.array(con2, dtype=float)
    con3 = np.array(con3, dtype=float)
    looped = {}
    for m, target in enumerate(int(t) for t in con1):
        path = [target]
        source, factor = links[target]
        while source in links and source not in path:
            path.append(source)
            source, next_factor = links[source]
            factor = factor * next_factor
        if source in links:
            looped[target] = path + [source]
        elif len(path) > 1:
            con2[m], con3[m] = source, factor
    return con2, con3, looped


def parse_recon_weights(text, num):
    """Parse a 'Recon' weight-vector text field into a length-``num`` float array.

    The reconstruction weights of a 'Recon' model are stored as a comma- (or
    whitespace-) separated list of ``Num`` non-negative numbers in the model
    row's trailing text column (mirroring how a Distr's PDF string is stored).
    An empty / unparsable / wrong-length field falls back to a uniform
    distribution of length ``num`` — the natural starting guess for a fit. The
    physics core normalises the vector, so the absolute scale here is irrelevant.
    """
    num = max(1, int(num))
    if text is not None and str(text).strip():
        try:
            parts = [float(v) for v in str(text).replace(';', ',').replace(' ', ',').split(',') if v.strip() != '']
            if len(parts) == num:
                arr = np.array(parts, dtype=float)
                if np.all(np.isfinite(arr)):
                    return arr
        except Exception:
            pass
    return np.full(num, 1.0 / num, dtype=float)


def file_model_rows(file_path, cms):
    """A .mdl file as model_from_rows reads it, without the parameters table:
    (model name, value texts) per row, the baseline first -- the names and
    values the loader puts into the table (read_mdl_lines, the current model
    names, upgrade_mdl_row with *cms*). A column a row of the file does not
    have is empty: a Variables row written when a row had 17 columns, whose
    others the table fills with 0. Not taken over: the loader's shift of a
    baseline from before its 8th parameter, which reads the table it fills."""
    M_list, has_colors = read_mdl_lines(file_path)
    data = M_list[2 if has_colors else 1:]
    rows = []
    for k, name in enumerate(M_list[0]):
        name = normalize_legacy_model_name(name) or 'None'        # an empty name: an empty row
        row = data[k] if k < len(data) else []
        if k >= 1:
            row = upgrade_mdl_row(name, row, cms=cms)
        values = [row[i * 5] for i in range(len(row) // 5)]
        columns = number_of_baseline_parameters if k == 0 else mod_len_def(name, include_special=True)
        rows.append((name, values + [''] * (columns - len(values))))
    return rows


def table_rows(main_window):
    """The parameters table as model_from_rows reads it: (model name, value
    texts) per row, the baseline first, each row with the texts of its
    model's columns (mod_len_def; the baseline's 8)."""
    rows = []
    for i, row_widget in enumerate(main_window.params_table.row_widgets):
        layout = row_widget.layout()
        name = layout.itemAt(0).widget().layout().itemAt(1).widget().text()
        columns = number_of_baseline_parameters if i == 0 else mod_len_def(name, include_special=True)
        rows.append((name, [layout.itemAt(j).widget().layout().itemAt(1).widget().text()
                            for j in range(1, min(columns, layout.count() - 1) + 1)]))
    return rows


def model_from_rows(rows):
    """read_model's flat model from *rows*, (model name, value texts) per
    row, the baseline first: the parameters table's (table_rows) or a .mdl
    file's (file_model_rows). The names N, N1, ... in the texts are left as
    they are. Returns the tuple of read_model."""
    model = []
    p = np.array([], dtype=float)
    con1 = np.array([], dtype=float)
    con2 = np.array([], dtype=float)
    con3 = np.array([], dtype=float)
    Distri = []
    Cor = []
    Expr = []
    NExpr = np.array([], dtype=int)
    DistriN = np.array([], dtype=float)
    Recon = []
    ReconN = np.array([], dtype=float)

    def _append_param(param_text):
        """Append one table field to p.

        A ``=[source,factor]`` text registers a linear constraint (con1 gets
        this slot's index, con2/con3 the source index and factor; the slot
        itself receives placeholder 1). An independent ``=(X)`` is the number X
        (which slots are independent: ParametersTable.get_independent_slots).
        Anything else is parsed as a float; an empty field, or a half-written
        link such as ``=[,1]``, reads as 0.0 (Show model / Fit refuse both
        before they get here, see ParametersTable.get_empty_parameter_slots).
        """
        nonlocal p, con1, con2, con3
        link = split_link_field(param_text)
        independent = split_independent_field(param_text)
        if link is not None:
            con1 = np.append(con1, len(p))
            con2 = np.append(con2, link[0])
            con3 = np.append(con3, link[1])
            p = np.append(p, 1)
        elif independent is not None:
            p = np.append(p, independent)
        else:
            try:
                p = np.append(p, float(param_text))
            except (TypeError, ValueError):
                p = np.append(p, 0.0)

    # The baseline: the first row's first 8 texts
    baseline_texts = rows[0][1]
    for i in range(1, number_of_baseline_parameters + 1):
        _append_param(baseline_texts[i - 1])

    # The model rows; texts[j - 1] is the text of column j (1 = the first)
    for model_name, texts in rows[1:]:
        if model_name != 'None' and model_name != 'baseline':
            model.append(model_name)

        model_param_count = mod_len_def(model_name, include_special=False) + 1
        if model_name == 'Spectrum':
            model_param_count -= 1          # its last column, the line set, is read below

        # Read parameters for this model
        for j in range(1, min(model_param_count, numco + 1)):
            if j <= len(texts):
                _append_param(texts[j - 1])

        # Handle special model types (their expression texts live in the last
        # column; the expression itself gets a placeholder slot in p)
        if model_name == 'Expression':
            Expr.append(texts[0])
            NExpr = np.append(NExpr, len(p))
            p = np.append(p, 0)

        elif model_name in ('Distr', 'Distr_T'):
            # 4 numeric parameters (par or lambda, L, R, Num) plus the expression
            for j in range(1, 5):
                if j <= len(texts):
                    _append_param(texts[j - 1])
            p = np.append(p, 0)
            # Get distribution expression from 5th field
            distri_text = texts[4] if 5 <= len(texts) else ''
            Distri.append(distri_text)
            DistriN = np.append(DistriN, len(p) - 1)

        elif model_name == 'Spectrum':
            # T, δ, G were read above; the line set gets a placeholder slot in p
            # and travels in Distri, in model order with the Distr texts
            # (spectrum_model.DISTRI_TEXT_MODELS).
            p = np.append(p, 0)
            Distri.append(texts[3] if 4 <= len(texts) else '')
            DistriN = np.append(DistriN, len(p) - 1)

        elif model_name == 'Corr':
            # Correlation has 1 numeric parameter (par) plus the expression
            # (Dependency function)
            if 1 <= len(texts):
                _append_param(texts[0])
            p = np.append(p, 0)
            cor_text = texts[1] if 2 <= len(texts) else ''
            Cor.append(cor_text)

        elif model_name == 'Recon':
            # Reconstruction: 6 numeric control params (par, L, R, Num, D_dif,
            # D_dif2) followed by a single weight-vector placeholder slot. The
            # Num free reconstruction weights are stored as a text vector in the
            # 7th column and travel in the parallel Recon list (like a Distr's PDF
            # string in Distri); the placeholder keeps the flat count fixed at 7.
            for j in range(1, 7):
                if j <= len(texts):
                    _append_param(texts[j - 1])
            num_text = texts[3] if 4 <= len(texts) else ''
            try:
                num = int(float(num_text)) if str(num_text).strip() else 1
            except ValueError:
                num = 1
            p = np.append(p, 0)                                # weight-vector placeholder slot
            weights_text = texts[6] if 7 <= len(texts) else ''
            Recon.append(parse_recon_weights(weights_text, num))
            ReconN = np.append(ReconN, len(p) - 1)

    # A link to a link is handed on as a link to the end of the chain
    con2, con3, _looped = resolve_link_chains(con1, con2, con3)

    return (model, p, con1, con2, con3, Distri, Cor, Expr, NExpr, DistriN, Recon, ReconN)


def read_model(main_window, spectrum_parameters=None, substitute_names=True):
    """
    Read model parameters from the parameters table.

    Central GUI->fit bridge: used by fitting_io, instrumental_io, spectrum_io,
    Library_window and syncmoss_main to turn the on-screen table into the flat
    parameter array, constraints and expression lists the solver expects. The
    table's texts (table_rows) are read by model_from_rows, which reads a .mdl
    file's too (file_model_rows: the Library's preview).

    The names N, N1, N2, ... in the Expression/Distr/Corr texts are replaced
    by the values of one spectrum (see spectrum_parameters), so every consumer
    gets texts it can evaluate: *spectrum_parameters* when given (a sequence
    passes each spectrum's own), else the first spectrum of the path box. A
    model with Nbaseline is left alone -- the names are refused there (see
    validate_user_expressions) -- and so is everything when
    *substitute_names* is False.

    Args:
        main_window: The main PhysicsApp window instance
        spectrum_parameters: SpectrumParameters of the spectrum being computed
        substitute_names: False returns the texts exactly as typed

    Returns:
        tuple: (model, p, con1, con2, con3, Distri, Cor, Expr, NExpr, DistriN,
                Recon, ReconN)
            - model: list of model names
            - p: numpy array of parameters
            - con1, con2, con3: the links =[X,Y] -- target, source, factor --
                     a link to a link handed on as one to the end of the
                     chain (resolve_link_chains)
            - Distri: distribution expressions
            - Cor: correlation expressions
            - Expr: expressions
            - NExpr: expression indices
            - DistriN: distribution indices
            - Recon: list of reconstruction weight arrays (one per 'Recon' model,
                     in table order) — the free fit values of the distribution
                     shape, held alongside p exactly like Distri holds PDF strings
            - ReconN: flat-array indices of the single weight-vector placeholder
                      slot of each 'Recon' (force-fixed by the fit, like DistriN)
    """
    (model, p, con1, con2, con3, Distri, Cor, Expr, NExpr, DistriN,
     Recon, ReconN) = model_from_rows(table_rows(main_window))

    if substitute_names and 'Nbaseline' not in model:
        if spectrum_parameters is None:
            spectrum_parameters = first_spectrum_parameters(main_window)
        Expr = [substitute(text, spectrum_parameters) for text in Expr]
        Distri = [substitute(text, spectrum_parameters) for text in Distri]
        Cor = [substitute(text, spectrum_parameters) for text in Cor]

    return (model, p, con1, con2, con3, Distri, Cor, Expr, NExpr, DistriN, Recon, ReconN)


def read_bounds_and_fix(main_window, p_len):
    """Read box bounds and fixed-parameter indices from the parameters table.

    Companion to :func:`read_model` — the same table walk, but collecting the
    lower/upper bound fields and the "fix" checkboxes into the solver inputs.
    One shared implementation for the fit (fitting_io) and the instrumental
    refinement (instrumental_io).

    Args:
        main_window: The main PhysicsApp window instance
        p_len: Length of the flat parameter array read_model produced

    Returns:
        tuple: (bounds, fix) — bounds is a (2, p_len) float array with
        -inf/+inf where a field is empty; fix is a unique-free int array of
        parameter indices whose checkbox is ticked.
    """
    bounds = np.array([[-np.inf] * p_len, [np.inf] * p_len], dtype=float)
    fix = np.array([], dtype=int)

    def _read_column(row_widget, item_idx, param_idx):
        nonlocal fix
        param_widget = row_widget.layout().itemAt(item_idx).widget()
        bounds_layout = param_widget.layout().itemAt(2).layout()
        lower_text = bounds_layout.itemAt(0).widget().text()
        upper_text = bounds_layout.itemAt(1).widget().text()
        if lower_text:
            bounds[0][param_idx] = float(lower_text)
        if upper_text:
            bounds[1][param_idx] = float(upper_text)
        fix_cb = param_widget.layout().itemAt(0).layout().itemAt(1).widget()
        if fix_cb.isChecked():
            fix = np.append(fix, param_idx)

    # Baseline (row 0); itemAt(0) is the start widget, columns begin at 1
    baseline_row = main_window.params_table.row_widgets[0]
    for j in range(number_of_baseline_parameters):
        _read_column(baseline_row, j + 1, j)

    # Model rows
    V = number_of_baseline_parameters - 1
    for i in range(1, len(main_window.params_table.row_widgets)):
        row_widget = main_window.params_table.row_widgets[i]
        model_btn = row_widget.layout().itemAt(0).widget().layout().itemAt(1).widget()
        model_name = model_btn.text()
        if model_name == 'None':
            continue
        for j in range(mod_len_def(model_name, include_special=True)):
            V += 1
            if j + 1 < row_widget.layout().count():
                _read_column(row_widget, j + 1, V)

    return bounds, fix


# The one way a user text names a parameter: p[<number>]. Every reader that
# finds the parameters in a text as text -- renumbering on row insert/delete,
# the old .mdl upgrade, the one-model expansion, the Expression order check, the
# error propagation, ... -- looks for exactly this, so validate_user_expressions
# refuses any other spelling (p [3], p[ 3 ], p[1+2], p[-1], a bare p) rather
# than let those readers skip it.
_P_NAME = re.compile(r'(?<![\w.])p(?!\w)')
_P_REFERENCE = re.compile(r'p\[(\d+)\]')


def p_spelling_problem(text):
    """None when every p in *text* is written p[<number>], else what to fix."""
    text = str(text)
    for match in _P_NAME.finditer(text):
        if not _P_REFERENCE.match(text, match.start()):
            return "write every parameter as p[<number>]: no spaces, a plain number"
    return None


def distribution_slot_problem(text, slots):
    """None, or why *text* may not read one of *slots*
    (ParametersTable.get_distribution_slots): a parameter a distribution sets
    or the text column of one. *text* is spelled right (p_spelling_problem)."""
    for index in map(int, _P_REFERENCE.findall(str(text))):
        slot = slots.get(index)
        if slot is None:
            continue
        if slot['reason'] == 'placeholder':
            return (f"p[{index}] is the {slot['column']} column of {slot['marker_model']} "
                    f"(table row {slot['marker_row']}), which holds no number")
        return (f"p[{index}] ({slot['source_param']} of {slot['base_model']}, table row "
                f"{slot['base_row']}) is set by {slot['marker_model']} (table row "
                f"{slot['marker_row']}): a text cannot read it — use a Variables value")
    return None


def validate_user_expressions(main_window):
    """Try to evaluate every user-typed Expression/Distr/Corr text.

    Called before a fit or show-model starts, so a meaningless expression is
    rejected up front instead of crashing mid-procedure. Each expression is
    evaluated as the real computation does, through expression_eval.eval_expr
    (its bare numpy names + the parameter array ``p``); Distr/Corr also get the
    distribution axis ``X`` (mimicking ``eval_expr(...) + 0*X`` in models.TImod),
    and a Distr_T's thickness PDF is evaluated on its own grid, where it needs a
    positive sum and mean (thickness_distribution.thickness_points, as the model).
    A text that writes a parameter other than as p[<number>] is a problem too
    (p_spelling_problem), even though it evaluates, and so is one that reads a
    parameter a Distr/Corr/Recon sets or the text column of one
    (distribution_slot_problem) -- the same slots a link =[i,Y] may not read.

    The names N, N1, N2, ... are evaluated with the values of the first
    spectrum of the path box, as read_model gives them; a name that spectrum
    has no value for, or any of them in a model with Nbaseline, is a problem.

    Returns:
        list of problem dicts ``{'kind', 'occurrence', 'row', 'text', 'error'}``;
        empty when everything evaluates. ``row`` is the parameters-table row of
        the offending field (None if it could not be located). ``text`` is the
        text as typed.
    """
    model, p, con1, con2, con3, Distri, Cor, Expr, NExpr, DistriN, Recon, ReconN = read_model(main_window)
    typed = read_model(main_window, substitute_names=False)
    typed = {'Expression': typed[7], 'Distr': distr_texts(typed[0], typed[5]), 'Corr': typed[6],
             'Distr_T': distr_t_texts(typed[0], typed[5])}
    parameters = first_spectrum_parameters(main_window)
    X = np.linspace(-1.0, 1.0, 8)
    rows = main_window.params_table.get_expression_rows()
    slots = main_window.params_table.get_distribution_slots()
    problems = []

    def _check(kind, occurrence, text, evaluator):
        as_typed = typed[kind][occurrence]
        try:
            if not str(text).strip():
                raise ValueError("expression is empty")
            refused = p_spelling_problem(as_typed) or distribution_slot_problem(as_typed, slots)
            if refused:
                raise ValueError(refused)
            if names_used([as_typed]) and 'Nbaseline' in model:
                raise ValueError("N, N1, N2, ... work only when every spectrum is fitted "
                                 "on its own (single or sequence fit), not in a model "
                                 "with Nbaseline")
            missing = missing_names([as_typed], parameters)
            if missing:
                spectrum = os.path.basename(parameters.path) if parameters.path else "the spectrum"
                raise ValueError(f"{', '.join(missing)} has no value for {spectrum} -- give the "
                                 f"numbers in the path box as ('file', N1, N2, ...) or load "
                                 f"them from the Multispectra settings menu")
            value = evaluator(str(text))
            np.asarray(value, dtype=float)
        except Exception as e:
            kind_rows = rows.get(kind, [])
            row = kind_rows[occurrence] if occurrence < len(kind_rows) else None
            problems.append({'kind': kind, 'occurrence': occurrence, 'row': row,
                             'text': as_typed, 'error': e})

    for k, text in enumerate(Expr):
        _check('Expression', k, text, lambda s: float(eval_expr(s, p)))
    for k, text in enumerate(distr_texts(model, Distri)):
        _check('Distr', k, text, lambda s: eval_expr(s, p, X) + 0 * X)
    for k, text in enumerate(Cor):
        _check('Corr', k, text, lambda s: eval_expr(s, p, X) + 0 * X)
    # A thickness distribution on its own grid, as the model evaluates it
    # (lambda, L, R, Num open the row)
    starts = []
    V = number_of_baseline_parameters
    for name in model:
        if name == 'Distr_T':
            starts.append(V)
        V += mod_len_def(name, include_special=True)
    for k, text in enumerate(distr_t_texts(model, Distri)):
        V = starts[k]
        _check('Distr_T', k, text, lambda s, V=V: thickness_points(s, p, p[V], p[V + 1], p[V + 2], p[V + 3])[0])
    for k, text in enumerate(spectrum_texts(model, Distri)):
        if not len(parse_spectrum_lines(text)):
            kind_rows = rows.get('Spectrum', [])
            problems.append({'kind': 'Spectrum', 'occurrence': k,
                             'row': kind_rows[k] if k < len(kind_rows) else None, 'text': text,
                             'error': ValueError("no line set: T, δ, G of every line, "
                                                 "comma-separated")})

    return problems


def validate_expression_order(main_window):
    """Expressions that use an Expression not calculated before them.

    The Expressions are calculated one by one from the top of the table, each
    into its own slot (minimi_hi on every trial point, the fit's start, Show
    model). One that uses an Expression below it -- p[i] of that Expression's
    slot, or of a parameter linked to it -- gets the value of the calculation
    before, and one that uses itself its own last value. They are not put in
    order automatically (their slots, and every p[i] and link to them, would
    move): the user does it. Only a p[i] written with a number is seen.

    Returns:
        list of dicts ``{'row', 'used_row'}`` in table order: the table rows of
        the Expression and of the one it uses (the same row when it uses
        itself).
    """
    model, p, con1, con2, con3, Distri, Cor, Expr, NExpr, DistriN, Recon, ReconN = read_model(main_window)
    rows = main_window.params_table.get_expression_rows()['Expression']
    expression_of = {int(slot): j for j, slot in enumerate(NExpr)}
    source_of = {int(t): int(s) for t, s in zip(con1, con2)}    # chains resolved by read_model
    late = []
    for k, text in enumerate(Expr):
        used = {expression_of.get(source_of.get(i, i)) for i in map(int, re.findall(r'p\[(\d+)\]', str(text)))}
        late += [{'row': rows[k], 'used_row': rows[j]}
                 for j in sorted(j for j in used if j is not None and j >= k)]
    return late