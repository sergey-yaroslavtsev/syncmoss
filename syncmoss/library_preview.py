"""The Library browser's picture of a model: the model of a .mdl file,
calculated without the parameters table (model_io.file_model_rows, read as
the table is read) and cheaply, whatever instrumental function is in use:
PREVIEW_POINTS velocities, PREVIEW_JN integration points and one Gaussian
source line of FWHM PREVIEW_FWHM at 0. A model of several spectra
(Nbaseline) has none.
"""
import numpy as np

import syncmoss.models as m5
from syncmoss.constants import NAT_WIDTH
from syncmoss.expression_eval import eval_expr
from syncmoss.instrumental_io import compute_norm
from syncmoss.model_io import file_model_rows, model_from_rows

PREVIEW_POINTS = 512
PREVIEW_JN = 32
# mm/s: the FWHM of the source line, one Gaussian at 0
PREVIEW_FWHM = 0.2
# mm/s: the velocity range ± a preview starts with
DEFAULT_RANGE = 10.0


def preview_ins():
    """The source line, PREVIEW_FWHM's Gaussian at 0, in TI's form of a sum
    of Gaussians: (w, position, a) for each, its sigma w² + NAT_WIDTH/2 and
    its area a²."""
    sigma = PREVIEW_FWHM / (2 * np.sqrt(2 * np.log(2)))
    return np.array([np.sqrt(sigma - NAT_WIDTH / 2), 0.0, 1.0])


def preview_source(pool):
    """What every preview takes from its source, prepared once by its caller
    (the Library browser, at its first preview): TI's SMS inputs for
    preview_ins() -- the integration grid x0, MulCo that models.limits finds
    for it at PREVIEW_JN -- and their Norm (instrumental_io.compute_norm)."""
    INS = preview_ins()
    x0, MulCo = m5.limits(pool, PREVIEW_JN, INS)
    source = {'Met': 0, 'INS': INS, 'x0': float(x0), 'MulCo': float(MulCo)}
    source['Norm'] = compute_norm(pool, PREVIEW_JN, source)
    return source


def preview_curve(file_path, velocity_range, pool, source, cms, pol):
    """The velocities, PREVIEW_POINTS from -velocity_range to +velocity_range,
    and the model of the .mdl *file_path* there, with *source*
    (preview_source): its Expressions and links applied as Show model applies
    them, for a CMS (*cms*) an unpolarized beam, else one of polarization
    *pol*. ValueError for a model of several spectra."""
    (model, p, con1, con2, con3, Distri, Cor, Expr, NExpr, DistriN,
     Recon, ReconN) = model_from_rows(file_model_rows(file_path, cms))
    if 'Nbaseline' in model:
        raise ValueError("a model of several spectra (Nbaseline)")
    for i in range(len(NExpr)):
        p[NExpr[i]] = eval_expr(Expr[i], p)
    for i in range(len(con1)):
        p[int(con1[i])] = p[int(con2[i])] * con3[i]
    x = np.linspace(-velocity_range, velocity_range, PREVIEW_POINTS)
    return x, np.asarray(m5.TI(x, p, model, PREVIEW_JN, pool, source['x0'], source['MulCo'], source['INS'],
                               Distri, Cor, Met=source['Met'], Norm=source['Norm'], pol=0.0 if cms else pol,
                               Recon=Recon), dtype=float)
