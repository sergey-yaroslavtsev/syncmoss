# SYNCmoss help

Short reminders of what the interface does not show. Details, under the same
section numbers: *Supp -> Help (extended)*. Every model's parameters:
*Supp -> Models description*. **Ctrl+F** finds a word.

---

## 1. Simulation without a spectrum

`Model_6` in the path box + **Show model**: the model on 4096 points over
±6 mm/s, no data (`Model_6.5`, `model_6` work too; any other text is a path).

## 2. Linking parameters

| Typed in a value field | Means | Field |
| --- | --- | --- |
| `=[X,Y]` | follows parameter X: `p[X] * Y` | darkorange |
| `=(X)` | own value per spectrum in a one-model fit, from X; elsewhere just X | lightgreen |
| (emptied) | its link pointed at a deleted parameter: fill it in | red |

- Right-click a value: *link to another parameter*, *make it independent*.
- Links and `p[i]` follow inserted/deleted rows. Write `p[12]` exactly (no
  spaces).
- A linked parameter is not fitted; a link is how components share a value.

## 3. Finding a parameter number

Press and hold a parameter's name: it shows `p[12]`. Numbers start at the
baseline (`p[0]` … `p[7]`) and shift when rows are added or removed.

## 4. Expression, Distr, Corr, Recon texts

| Row | Text | Example |
| --- | --- | --- |
| `Expression` | formula in `p[i]`; its value is a parameter of its own | `sqrt(p[3]**2+p[5]**2)` |
| `Distr` | density in `X`, from `L` to `R` in `Num` steps | `exp(-X**2/2)` |
| `Corr` | a second parameter as a function of `X` | `0.3*X` |
| `Recon` | the shape is fitted; `D_dif`, `D_dif2` (0…1) smooth it | `weights` empty = uniform start |
| `Distr_T` | the sample's thickness: density in the thickness `X`, from `L` to `R` in `Num` steps | `X**5.25*exp(-6.25*X/2)` |

- Functions: `exp`, `log`, `sqrt`, `sin`, `arctan`, `abs`, … by name, any other
  NumPy one as `np.<name>`.
- `N` = the spectrum's place in the path box, `N1`, `N2`, … = its own values
  (section 7.7).
- `par` counts within the row above (`1` = its second parameter, `δ` mostly);
  the driven parameter gets a grey frame. `T` cannot be distributed.
- `Distr`/`Recon` directly under a component, `Corr` under a
  `Distr`/`Corr`/`Recon`; a different `par` for each.
- `Distr_T` spreads every component below it; each `T` is then the mean
  thickness. One per spectrum, no `Layer` (section 13.11 of the extended help).
- Nothing may read a driven parameter or a text column: put shared values in
  `Variables`.
- Expressions are calculated from the top: use only Expressions above.
- *Load expression* (row menu): ready-made expressions, `{X}` filled in.

## 5. Keyboard and mouse

| Action | Shortcut |
| --- | --- |
| Fit | `F5` |
| Show model | `Enter` |
| Take result as new model | `F8` |
| Zoom the plot at the cursor | mouse wheel over the figure |
| Apply typed exclusion regions | `Enter` in their box |
| Cancel *Pick on plot* | `Esc` |
| Clean model (baseline kept) | double-click *Clean model* |
| Replot a stored fit | its row button in the results table |
| Find a word in a help window | `Ctrl+F`, then `Enter` / `Shift+Enter` |

## 6. Parameters table details

- **fix** freezes a parameter; a greyed box with a lock is never fitted.
- Small fields under a value: lower / upper bound (empty = none).
- `Onr`, `c²nr`, `linnr` start linked to `Os`, `c²s`, `lins`; both polynomials
  are centred on `Os` / `Onr`. CMS on: `Nnr` = 0 becomes `=[0,0.67]`.
- `Nbaseline` (silver row) opens the next spectrum; `Layer` separates the layers
  of a stack.
- `Hamiltonian`: θk, φh (after αk) are the texture axis in the beam frame; θ, φ
  the crystal direction along it, αk the turn about it; A, Am, Ah how the
  crystallites spread about it. The cases below are about these five
  orientation angles; θH, φH (the field in the EFG frame) always count. A new
  row is a powder (A = Am = Ah = 0), axis at h (SMS) or the beam (CMS), the
  orientation angles and A, Am, Ah fixed. Then:
  - single crystal (A = Am = Ah = 1): fit θ, φ, αk; θk, φh stay fixed;
  - fiber texture (Ah = 0): one crystal direction, θ, φ, along the sample's
    axis θk, φh, the crystallites tilted evenly around it (any width); fit θ,
    φ, A (Am for a magnetised sample); αk does nothing. An uneven tilt (e.g.
    lath-shaped crystallites) or two directions along the axis: two rows,
    same site and axis, A and Am shared;
  - mosaic (A, Am, Ah free): no longer a fiber; θ, φ, αk all count. Keep
    Ah = 0 for a fiber: a free Ah can fit it as a mosaic it is not;
  - powder (A = Am = Ah = 0): no orientation angle plays a role.

  CMS: the beam is unpolarized, so turning the whole sample about it changes
  nothing. One row alone: αk and φh count only as αk + φh, so keep αk fixed;
  with the axis along the beam neither counts (fit θ, φ, they count); with
  another axis fit φh (if Ah > 0). Next to other rows (a second site, a
  Sextet, a stack) αk is the turn relative to them and counts; keep one row's
  αk fixed.

  Not covered: a tilt towards a direction in the sample (e.g. rolling), a field
  fixed in the lab while the crystallites turn. The axis is never fitted, apart
  from φh in CMS as above (extended help, 13.4).
- `Library` / `Load model` ADD a model at that row; the baseline is kept. The
  Library searches by hyperfine value ± deviation and draws the selected model
  (± velocity set under the picture). There Enter only applies a typed value;
  OK adds the model.
- `Spectrum`: a measured `.dat` as a component, fitted with lines first (CMS:
  Nnr/Ns fitted in 0.1…1.2; SMS: 0); free `T`, `δ`, `G`. For comparing spectra
  and preliminary fits, not final results (extended help, 13.10).
- *Supp*: theme (first entry), Be / KB impurity presets (pick the entry again
  to load new values; Save… / Load… keep other beamline states in `.txt` files).

## 7. Spectrum files and instrumental function

### 7.1 The instrumental function in .dat files

Header lines `#@GCMS G Δθ d D` (CMS) or `#@INSexp` / `#@INSth` with `#@INSint`
(SMS), written by RAW → .dat. *Instrumental function → Switch to the global
instrumental function* ignores them; *Overwrite instrumental function in
selected .dat files* rewrites them.

### 7.2 The CMS source: G, Δθ, d and D

- **G**: Gaussian FWHM of the source line, mm/s. **Δθ**: cosine smearing, rad
  (0 = off). SMS ignores both.
- Calibrate with the Δθ you fit with. Cyan line wiggles at large Δθ: raise JN.
- *Supp → Set CMS source and aperture diameters*: d/D (default 5 / 20 mm).

### 7.3 The Instrumental function button

| Entry | Does |
| --- | --- |
| *Refine: …* | continues from the stored function (usually the better choice) |
| *Find: …* | restarts from the built-in values |
| *single line* / *pure α-Fe* / *model* | reference: Singlet, α-Fe, or the table's model |
| *Refine Δθ: …* (CMS) | fits Δθ, G held |
| *Calibrate + find G, Δθ* (CMS) | raw α-Fe + raw single line in one fit |
| *Save G, Δθ, d and D as defaults* | start values of the next session |

Every search saves its result. *model* with several spectra: one function for
all; `Recon` refused.

### 7.4 SMS: theoretical or Gaussian instrumental function

*Supp → Choose how to approximate instrumental function*: **Theory** (simulated
⁵⁷FeBO₃ source, physical, slower) or **Set of Gaussians** (default).
*Supp → Plot instrumental function …* shows the one in use.

### 7.5 The calibration file

First line `# <method> <n1> <n2> <δ>`: `sin` or `lin` folding, raw-channel range,
fold offset δ (7.9).

The velocity axis is the **transducer velocity**, each point at its channel's
average velocity — what the calibration writes and a laser measures; the
channel average and Δθ work from it. Calibrate with the Δθ and the channel
average you fit with.

*Calibrate* menu: *Start calibration* careful it also affects the centroid of the instrumental function for SMS; what its final fit adds to α-Fe:
*Impurity sextet* ON/OFF and *Contain Be* / *Contain KB* / *No impurity from
optics*. Default OFF + Be (SMS), OFF + nothing (CMS); switching CMS/SMS sets it.

*Start calibration from model*: the table's model as the reference instead of
α-Fe (≥ 2 resolved lines, no Nbaseline; fix δ, ε/Q, H). Give the approximate
range (`R` or `from to`), Sine/Triangle, direction; *Preview* first. Writes
`Calibration.dat` as *Start calibration*.

### 7.6 Several spectra

A list in the path box (`a.dat, b.dat`); *Multispectra settings* chooses:

| Mode | Fit |
| --- | --- |
| sequence | each spectrum alone, from the initial guess or the previous result |
| simultaneous, one model | all at once, shared values; `=(X)` per spectrum |
| (`Nbaseline` rows) | all at once, as built: one row per extra spectrum |

*Fit one spectrum…* fits one of them, saves nothing. A **result window** shows
every spectrum after the fit. After a one-model fit, its **Continue with
individual fit** fits every spectrum alone from its values there: how much the
shared values cost each spectrum. They get a window of their own, which closes
with the first, and their own *Save result as* (10).

### 7.7 Parameters of the spectra

`('Fe_4K.dat', 4.2, 0)` gives that spectrum `N1 = 4.2`, `N2 = 0`.
*Multispectra settings → Load / Save parameters of the spectra*: a text file
(`#basename`, `#number`, one line per parameter).

### 7.8 Other spectrum sources

A folder (`path/`): its first `.dat`/`.mca`. `McaAcq_channel_<…>`: a Bliss
channel (Linux, `bliss` installed).

### 7.9 Channel average

*Supp → Average model over each channel* (ON by default): every point is the
model averaged over the velocities the drive runs through while it is counted.
A folded point is two channels δ of a channel apart, averaged each over its own
window (δ: from the calibration, `#@Fold δ` in a `.dat`; none means 0).
Find the instrumental function and calibrate with the setting you fit with.

### 7.10 Components of many spectra

*Supp → Find principal components…* (new): the path box's spectra — a series
or a map, one velocity axis, one instrumental function — described by
components, each a set of lines found in the data, and every spectrum's T of
each. Asked: a results folder; Be or KB_nano in every spectrum; a CMS
spectrum's Nnr ($k\,N_s$, or $f_{LM}$, C_high, static noise); a map's layout
(X_Y in the file names, or columns × rows). *Supp → Show found components…*
opens a results folder: lines, components, the series or an RGB map, a pixel's
fit; select spectra by threshold or brush and sum them. A component is lines,
not a phase: naming it is yours.

## 8. Exclusion regions

**Apply exclusion** (plot toolbar), then `lo:hi; lo:hi` in mm/s + **Enter**, or
**Pick on plot** and click both ends (**Esc** cancels). Excluded points are not
fitted. Off at every start; a change voids the fit on screen. For good:
*Change spectrum(a) → Save spectrum without excluded points* (their counts
become `nan`; the velocities stay). A result's `_result_model.mdl` keeps its
regions: *Load model* asks whether to apply them.

## 9. Errors, χ² and the correlation matrix

- Fits maximise the Poisson likelihood; the plot shows **χ²** per degree of
  freedom, ±√(2/ν) in brackets. D and the rest: tab *Fit quality* (9.1).
- Errors = statistical 1σ × √χ² (× 1 when χ² = 0: a spectrum without noise;
  *Supp → Empirical correction of errors by χ²* turns the factor off). A
  parameter with no error is redundant (see the log).
- Fits take the model's exact derivatives (finite differences for a row they
  do not cover); the log says which (`Derivatives:`).

### 9.1 Fit quality

Third tab of the results: each number with its ideal and its 1σ (its spread
for a right model and Poisson counting). Within 2σ nothing is seen; beyond 3σ
it is real. Each S comes with the F it divides χ² by (F = 1: Poisson).

| quantity | ideal | says |
|---|---|---|
| χ² | 1 | model and counting together (Poisson counts) |
| D | ≈ 1 | the deviance the fit minimised |
| D (norm) | 1 | D over its ideal: reads like χ² at any counts |
| S (fit) | 1 | look first: above 1 the model misses something, whatever the counting |
| S (no model) | 1 | χ² over the counting noise of the counts alone; its F: is the counting Poisson? |
| S (SG) | 1 | the same with another smooth: a cross-check, holds at very high counts |
| MISFIT, % | 0 | size of the misfit against the absorption; √ = R-factor |
| Step | – | one-model fit: drop of this spectrum's deviance (sum over its points) if fitted alone; one that stands out: look there |

S (fit) reads low for misfits narrower than ~3 channels, high for data
interpolated or smoothed elsewhere. S (no model) can read low (its F high) with
deep natural lines at ≳10⁷ counts per point: then trust S (SG). Neither is
shown when the natural line spans fewer than 2 channels.

## 10. Saving

**Save result** writes `<base>_param.txt`, `_graf.txt`, `_combo.png`, `.svg`,
`_result_model.mdl` (+ `_distributions.png`, `_inputs.txt`, `_exclusion.txt`
when used). A sequence or one-model fit writes ONE `_param.txt` and ONE
`_result_table_PNG.html`, extended by every run. A one-model result is written
in the background (~1 s per spectrum): the window is busy meanwhile. Its
`_param.txt` adds each spectrum's `χ² spectrum` (an estimate: not minimised
spectrum by spectrum), `step` (9.1) and, once the individual fits (7.6) have
run, `χ² individual`. Their own *Save result as* writes the same files under the
name you choose (offered: the save path's), every name ending in `_individual`,
each spectrum with its own `_result_model.mdl`.

## 11. Other

- **! INTERRUPT !** restarts the worker pool; model and spectrum are kept.
- *Supp → Set SMS polarization*: SMS polarization degree (default 0.98).
- *Supp → Set number of points for full transmission integral*: 32 SMS, 64 CMS;
  a flat cyan *Integration check (×4)* line means enough.
- *Supp → Save settings as default*: the next starts keep the current settings
  (`config.json` in the parameters folder); *Restore default settings* deletes it.
- The first start of each version compiles the calculation functions (about a
  minute, a small window counts it); calculations wait until it is done.
- Each start asks pypi.org in the background for a newer version; if there is
  one, a small window links its release page. No network: nothing is said.
- *Change spectrum(a)*: sum, subtract model, spectrum from model, half points,
  without excluded points.
- **Distribution / Spectrum** shows the `Distr`/`Recon` curves.

## 12. When something goes wrong

The *report a bug* window holds the error: send it with what you did, the
spectrum and the `.mdl` (*Supp → Contact the author*).
