"""
Shared code for the figure scripts: the data, the fitted model and its covariance, the properties of single phases, the
experiments of the experimental design, and plotting helpers. ESPEI fits the parameters and gives the sensitivities of
equilibria and phase boundaries. The paper explains the methods; this module only implements them.
"""
import hashlib
import inspect
import json
import logging
import pickle
import sys
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from typing import NamedTuple

import matplotlib
import matplotlib.ticker
import numpy as np
from pycalphad import Database, Model, Workspace, calculate, variables as v
from pycalphad.mapping import TielineStrategy
from pycalphad.property_framework import IsolatedPhase
from espei.datasets import load_datasets, recursive_glob
from espei.error_functions.residual_base import Residuals
from espei.optimizers import LeastSquaresOptimizer
from espei.paramselect import generate_parameters
from espei.uncertainty import (ParameterGradient, dataset_residuals, expected_information_gain, laplace_covariance,
                               residual_jacobian, scaled_sensitivity)
from espei.utils import MemoryStorage, PickleableTinyDB, database_symbols_to_fit, formatted_parameter, unpack_piecewise
from espei._parameter_sensitivities import property_partials

HERE = Path(__file__).parent
CACHE = HERE / 'cache'
matplotlib.style.use(HERE / 'paper.mplstyle')
PHASE_MODELS = json.loads((HERE / 'phase_models.json').read_text())
# Standard deviations of the data are ESPEI's defaults (ZPF 1000 J/mol, HM 500 J/mol, activities 500 J/mol),
# except entropies, at 2 J/mol-K instead of 0.2 J/mol-K: data_weight divides the standard deviation.
DATA_WEIGHTS = {'SM': 0.1}
# One Redlich-Kister term for the C15 mixing of Cu and Ni: higher terms follow the scatter of its enthalpies of
# formation, which span 5-40 % Ni, and extrapolate to a spurious C15 miscibility gap.
AICC_PENALTY = {'LAVES_C15': {'HM': 2}}
P = 101325
COMPONENTS = ['CU', 'MG', 'NI', 'VA']
# Short names of the phases in labels, in math text
PHASE_LABELS = {'LIQUID': 'liq', 'FCC_A1': 'fcc', 'BCC_A2': 'bcc', 'HCP_A3': 'hcp', 'CUMG2': 'CuMg_2', 'LAVES_C15': 'C15',
                'LAVES_C36': 'C36', 'MG2NI': 'Mg_2Ni'}
# Cached results depend on the versions of ESPEI and pycalphad that compute them
VERSIONS = f"espei {version('espei')} pycalphad {version('pycalphad')}".encode()
# ESPEI logs the termination message and the number of evaluations of each least-squares fit
logging.basicConfig()
logging.getLogger('espei.optimizers.opt_least_squares').setLevel(logging.INFO)


@contextmanager
def timer(label):
    """Print the wall time of a calculation."""
    start = time.perf_counter()
    yield
    print(f'{label}: {time.perf_counter() - start:.1f} s')


# The data and the fit

def dataset_files(select=None):
    """Paths of the dataset files, relative to datasets/, whose JSON ``select`` keeps (all of them by default)."""
    files = sorted(recursive_glob(HERE / 'datasets', '*.json'))
    return [str(Path(f).relative_to(HERE / 'datasets')) for f in files if select is None or select(json.loads(Path(f).read_text()))]


def datasets(held_out=()):
    """The datasets but the ``held_out`` files, each with its file."""
    ds = PickleableTinyDB(storage=MemoryStorage)
    for file in dataset_files():
        if file not in held_out:
            ds.insert_multiple({**doc, 'file': file} for doc in load_datasets([HERE / 'datasets' / file]).all())
    return ds


class Fit(NamedTuple):
    dbf: Database  # with the generated (starting) parameter values
    symbols: list
    theta: np.ndarray  # maximum a posteriori parameters
    theta_start: np.ndarray
    prior_scale: np.ndarray  # standard deviations of the normal priors, centered on theta_start
    data: Residuals  # of all the data at theta, with their standard deviations and their Jacobian

    @property
    def parameters(self):
        return dict(zip(self.symbols, self.theta))

    @property
    def precision(self):
        """Inverse of the posterior covariance: the data's Fisher information (the Gauss-Newton Hessian of the negative
        log-likelihood) plus the prior's."""
        jacobian = self.data.jacobian / self.data.scales[:, None]
        return jacobian.T @ jacobian + np.diag(1 / self.prior_scale**2)

    @property
    def covariance(self):
        """Laplace approximation of the posterior covariance at the maximum a posteriori parameters."""
        return laplace_covariance(self.data, self.prior_scale)

    @property
    def reduced_chi2(self):
        """Sum of squared residuals over the degrees of freedom; about 1 if the standard deviations fit the misfit."""
        return np.sum((self.data.residuals / self.data.scales)**2) / (len(self.data.residuals) - len(self.symbols))

    @property
    def labels(self):
        """Short names of the parameters, e.g. 'LIQUID CU,MG L1' or 'CUMG2 CU:MG G T' for a coefficient of T."""
        labels = []
        for symbol in self.symbols:
            p = formatted_parameter(self.dbf, symbol)
            labels.append(f'{p.phase_name} {p.interaction} {p.parameter_type}' + ('' if p.term == 1 else f' {p.term}'))
        return labels

    @property
    def plot_labels(self):
        """The parameters in Calphad notation, e.g. ${}^{0}L^{\\mathrm{liq}}_{\\mathrm{Mg,Ni}}$, with $a$ or $b$ where a
        parameter is a + bT."""
        params = [formatted_parameter(self.dbf, s) for s in self.symbols]
        keys = [(p.phase_name, p.interaction, p.parameter_type) for p in params]
        labels = []
        for p, key in zip(params, keys):
            constituents = ':'.join(','.join(el.capitalize() for el in subl.split(',')) for subl in p.interaction.split(':') if subl != 'VA')
            kind = 'G' if p.parameter_type == 'G' else f'{{}}^{{{p.parameter_type[1:]}}}L'
            label = f'${kind}^{{\\mathrm{{{PHASE_LABELS[p.phase_name]}}}}}_{{\\mathrm{{{constituents}}}}}$'
            labels.append(label + ((' $a$' if p.term == 1 else ' $b$') if keys.count(key) > 1 else ''))
        return labels

    @property
    def subsystems(self):
        """The elements of each parameter's interaction, e.g. 'CU-MG' or 'CU-MG-NI'."""
        return ['-'.join(sorted(set(formatted_parameter(self.dbf, s).interaction.replace(':', ',').split(',')) - {'VA'}))
                for s in self.symbols]

    def workspace(self, components, phases, conditions, theta=None, template=None):
        """A Workspace at the fitted (or given) parameters, which stay symbols so that derivatives with respect to them
        exist. A template Workspace of the same phases lends its compiled models and phase records, which hold the
        parameter values of the Workspace that computed last."""
        parameters = self.parameters if theta is None else dict(zip(self.symbols, theta))
        if template is None:
            return Workspace(self.dbf, components, phases, conditions, parameters=parameters)
        return Workspace(self.dbf, components, phases, conditions, models=template.models, parameters=parameters,
                         phase_record_factory=template.phase_record_factory)


def _cache_key(data):
    return hashlib.sha256(data + VERSIONS).hexdigest()[:12]


def fitted_model(held_out=(), start=None):
    """
    Generate the parameters from all the data and fit them to all the data but the ``held_out`` dataset files at once,
    from ``start`` (the generated values by default), cached on the inputs. Every fit has the same parameters and prior.
    """
    inputs = [HERE / 'phase_models.json', HERE / 'start.tdb'] + sorted(recursive_glob(HERE / 'datasets', '*.json'))
    code = ''.join(inspect.getsource(f) for f in (dataset_files, datasets, fitted_model)) + repr(DATA_WEIGHTS) + repr(AICC_PENALTY)
    key = _cache_key(b''.join(Path(f).read_bytes() for f in inputs) + code.encode())
    tdb = CACHE / f'generated-{key}.tdb'
    npz = CACHE / f'fit-{_cache_key(key.encode() + repr(sorted(held_out)).encode() + (b"" if start is None else np.asarray(start).tobytes()))}.npz'
    if npz.exists():
        cached = np.load(npz)
        return Fit(Database(str(tdb)), cached['symbols'].tolist(), *(cached[k] for k in ['theta', 'theta_start', 'prior_scale']),
                   Residuals(*(cached[k] for k in Residuals._fields)))
    if not tdb.exists():
        CACHE.mkdir(exist_ok=True)
        generate_parameters(PHASE_MODELS, datasets(), 'SGTE91', 'linear', aicc_penalty_factor=AICC_PENALTY,
                            dbf=Database(str(HERE / 'start.tdb'))).to_file(str(tdb))
    dbf = Database(str(tdb))
    ds = datasets(held_out)
    symbols = database_symbols_to_fit(dbf)
    theta_start = np.array([unpack_piecewise(dbf.symbols[s]) for s in symbols])
    # A weakly informative normal prior on each parameter, centered on the generated value, with the magnitude of the
    # generated value as its standard deviation
    prior_scale = np.abs(theta_start)
    prior = [{'name': 'normal', 'loc': mean, 'scale': scale} for mean, scale in zip(theta_start, prior_scale)]
    optimizer = LeastSquaresOptimizer(dbf)
    if start is not None:
        optimizer.dbf.symbols.update(zip(symbols, start))
    fitted = optimizer.fit(symbols, ds, prior=prior, data_weights=DATA_WEIGHTS, max_nfev=200)
    theta = np.array([unpack_piecewise(fitted.symbols[s]) for s in symbols])
    data = residual_jacobian(dbf, ds, dict(zip(symbols, theta)), data_weights=DATA_WEIGHTS)
    print(f'Fit {len(symbols)} parameters to {len(data.residuals)} residuals ({len(held_out)} dataset files held out): '
          f'chi^2 {np.sum((data.residuals / data.scales)**2):.0f}')
    np.savez(npz, symbols=symbols, theta=theta, theta_start=theta_start, prior_scale=prior_scale, **data._asdict())
    return Fit(dbf, symbols, theta, theta_start, prior_scale, data)


class Observation(NamedTuple):
    """One dataset's residuals and Jacobian at the fit, divided by their standard deviations."""
    file: str
    reference: str
    output: str
    components: list
    phases: list
    residuals: np.ndarray
    jacobian: np.ndarray


def observations(fit):
    """The data at the fit, dataset by dataset, cached with the fit."""
    path = CACHE / f'observations-{_cache_key(fit.theta.tobytes() + inspect.getsource(observations).encode())}.pkl'
    if path.exists():
        return pickle.loads(path.read_bytes())
    result = [Observation(doc['file'], doc.get('reference', ''), doc['output'], doc['components'], doc['phases'],
                          r.residuals / r.scales, r.jacobian / r.scales[:, None])
              for doc, r in dataset_residuals(fit.dbf, datasets(), fit.parameters, data_weights=DATA_WEIGHTS)]
    path.write_bytes(pickle.dumps(result))
    return result


def mixing_data(output, phase, elements):
    """Points of the datasets of a property of a one-sublattice phase in exactly these elements: a list of
    (reference, mole fractions (points, elements), values (points,), T (points,))."""
    result = []
    for doc in datasets().search(lambda d: d['output'] == output and d['phases'] == [phase] and
                                 sorted(set(d['components']) - {'VA'}) == sorted(elements)):
        solver = doc['solver']
        x = np.array([[dict(zip(config[0], occ[0])).get(el, 0.0) for el in sorted(elements)]
                      for config, occ in zip(solver['sublattice_configurations'], solver['sublattice_occupancies'])])
        values = np.asarray(doc['values'], dtype=float)  # (P, T, points)
        temperatures = np.broadcast_to(np.atleast_1d(doc['conditions']['T'])[:, None], values.shape[1:])
        result.append((doc.get('reference', ''), np.tile(x, (values.shape[1], 1)), values[0].ravel(), temperatures.ravel()))
    return result


# Information

def kl_divergence(mean, precision, prior_mean, prior_precision, scale):
    """Kullback-Leibler divergence (nats) of a normal distribution from a prior normal distribution, each given by its
    mean and precision (inverse covariance): the information gained. ``scale`` is the parameters' magnitudes."""
    D = np.diag(np.abs(scale))
    A, A0 = D @ precision @ D, D @ prior_precision @ D
    shift = (np.asarray(mean) - prior_mean) / np.abs(scale)
    return 0.5 * (np.trace(np.linalg.solve(A, A0)) - len(A0) + shift @ A0 @ shift + np.linalg.slogdet(A)[1] - np.linalg.slogdet(A0)[1])


def information_gain(fit, prior_fit):
    """Information gained (nats) from one fit's Laplace posterior to another's."""
    return kl_divergence(fit.theta, fit.precision, prior_fit.theta, prior_fit.precision, fit.theta_start)


# Properties of single phases

def endmember_site_fractions(fit, phase, configuration):
    """Site fractions of an endmember, e.g. ('CU', 'MG') for Cu2Mg in LAVES_C15, in the model's order."""
    model = Model(fit.dbf, COMPONENTS, phase)
    return np.array([float(y.species.name == configuration[y.sublattice_index]) for y in model.site_fractions])


def formation_properties(fit, phase, site_fractions, temperatures, props=('GM', 'HM', 'SM', 'CPM')):
    """
    Properties of a phase at a fixed configuration, per mole of atoms, relative to its elements in their reference
    phases, and their sensitivities, shapes (properties, temperatures) and (properties, temperatures, parameters).
    The references have no fitted parameters, so the sensitivities are those of the phase.
    """
    temperatures = np.asarray(temperatures, dtype=float)
    wks = fit.workspace(COMPONENTS, [phase], {v.N: 1, v.P: P, v.T: 300, v.X('MG'): 0.3, v.X('NI'): 0.3})
    record = wks.phase_record_factory[phase]
    values, jacobian = [], []
    for prop in props:
        phase_value = calculate(fit.dbf, COMPONENTS, [phase], T=temperatures, P=P, N=1, points=np.atleast_2d(site_fractions),
                                output=prop, parameters=fit.parameters, model=wks.models.unwrap())
        x = np.squeeze(phase_value.X.values)[0] if temperatures.size > 1 else np.squeeze(phase_value.X.values)
        reference = 0
        for el, x_el in zip(phase_value.component.values, x):
            if x_el > 0:
                ref_phase = fit.dbf.refstates[str(el)]['phase']
                ref = calculate(fit.dbf, [str(el), 'VA'], [ref_phase], T=temperatures, P=P, N=1, output=prop)
                reference = reference + x_el * np.squeeze(getattr(ref, prop).values).reshape(-1, np.size(ref.points))[:, 0]
        values.append(np.squeeze(getattr(phase_value, prop).values) - reference)
        jacobian.append([property_partials(record, np.concatenate([[P, T], site_fractions]), prop, fit.symbols) for T in temperatures])
    return np.array(values), np.array(jacobian)


def isolated_phase_property(fit, components, phase, conditions, prop):
    """A property of a phase alone, at its constrained minimum, along a list of conditions, and its sensitivities."""
    values, jacobian, template = [], [], None
    for conds in conditions:
        wks = fit.workspace(components, [phase], conds, template=template)
        template = template or wks
        isolated = IsolatedPhase(phase, wks=wks)
        values.append(float(np.squeeze(wks.get(isolated(prop)))))
        jacobian.append(np.squeeze(wks.get(isolated(ParameterGradient([prop], fit.symbols)))))
    return np.array(values), np.array(jacobian)


# Phase diagrams

def map_diagram(fit, elements, temperature, step=0.01):
    """
    A mapped phase diagram with the fitted parameters as symbols, for derivatives with respect to them, with the mole
    fraction of each element but the first as an axis: a binary diagram over a range of temperatures (min, max, step)
    or an isothermal section at one temperature.
    """
    conditions = {v.N: 1, v.P: P, v.T: temperature, **{v.X(el): (0, 1, step) for el in elements[1:]}}
    strategy = TielineStrategy(fit.dbf, list(elements) + ['VA'], sorted(fit.dbf.phases), conditions, parameters=fit.parameters)
    strategy.do_map()
    return strategy


def tangent(boundary):
    """The direction of a boundary at its mapped points, (dx, dT) in a binary diagram, which, unlike the slope dx/dT,
    stays finite where the boundary is horizontal or vertical."""
    return np.stack([np.gradient(boundary.x), np.gradient(boundary.y)], axis=-1)


def measurement_scale(measured, controlled, sigma_measured, sigma_controlled):
    """
    1/sigma of a measured coordinate (temperature or composition) of a point on a binary boundary whose direction has the
    components ``measured`` and ``controlled`` along the two axes, with ``sigma_measured`` of the measurement and
    ``sigma_controlled`` of the controlled coordinate propagated through the slope of the boundary (Lukas et al. 1977):
    1/sqrt(sigma_measured^2 + (measured/controlled * sigma_controlled)^2), zero where the boundary runs along the
    measured axis.
    """
    return np.abs(controlled) / np.hypot(sigma_measured * controlled, sigma_controlled * measured)


def tielines(field, temperatures):
    """
    The tie-lines of a binary two-phase field at the given temperatures, from the field's two boundaries as ESPEI's
    phase_boundaries gives them, one set for each run of the mapped line along which the temperature changes monotonically:
    a line that passes over a congruent maximum has different tie-lines on its two branches at the same temperature.
    Each set holds the phases' compositions (temperatures, 2), the lower first, their sensitivities at fixed T
    (temperatures, 2, parameters) and the directions (dx, dT) of the boundaries (temperatures, 2, 2), interpolated
    between the mapped tie-lines and NaN where the run has none.
    """
    first, second = field
    swap = (first.x > second.x)[:, None]
    x = np.where(swap, np.stack([second.x, first.x], 1), np.stack([first.x, second.x], 1))
    dx = np.where(swap[..., None], np.stack([second.dx, first.dx], 1), np.stack([first.dx, second.dx], 1))
    direction = np.where(swap[..., None], np.stack([tangent(second), tangent(first)], 1), np.stack([tangent(first), tangent(second)], 1))
    columns = np.concatenate([x, direction.reshape(len(x), -1), dx.reshape(len(x), -1)], axis=1)
    turns = np.flatnonzero(np.diff(np.sign(np.diff(first.y))) != 0) + 1
    n = len(temperatures)
    result = []
    for run in np.split(np.arange(len(first.y)), turns):
        order = run[np.argsort(first.y[run])]
        values = np.stack([np.interp(temperatures, first.y[order], c, left=np.nan, right=np.nan) for c in columns[order].T], axis=1)
        result.append((values[:, :2], values[:, 6:].reshape(n, 2, -1), values[:, 2:6].reshape(n, 2, 2)))
    return result


def dsc_arrests(boundaries, invariants, composition, sigma_T, sigma_x):
    """
    The thermal arrests that a DSC scan of an alloy shows in a mapped binary diagram, as temperatures (arrests,) and
    their sensitivities (arrests, parameters) divided by their standard deviations: where the alloy's composition
    crosses a boundary, the boundary's temperature there, with the arrest's ``sigma_T`` and the alloy's ``sigma_x``
    through the slope of the boundary (Lukas et al. 1977); where the alloy is between an invariant's phases, the
    invariant's temperature, with ``sigma_T``.
    """
    temperatures, rows, pairs = [], [], []
    for bd in boundaries:
        direction = tangent(bd)
        d = bd.x - composition
        for i in np.flatnonzero(d[:-1] * d[1:] < 0):
            w = d[i] / (d[i] - d[i + 1])
            T = (1 - w) * bd.y[i] + w * bd.y[i + 1]
            pair = sorted(bd.fixed_phases + bd.free_phases)
            # a miscibility gap's line passes over its top, so both its sides cross the alloy at the same arrest
            if any(abs(T - t) < 1 and pair == p for t, p in zip(temperatures, pairs)):
                continue
            dx, dT = (1 - w) * direction[i] + w * direction[i + 1]
            temperatures.append(T)
            pairs.append(pair)
            rows.append(((1 - w) * bd.dy[i] + w * bd.dy[i + 1]) * measurement_scale(dT, dx, sigma_T, sigma_x))
    for inv in invariants:
        if inv.x.min() < composition < inv.x.max():
            temperatures.append(inv.y[0])
            pairs.append(None)
            rows.append(inv.jacobian[0, 1] / sigma_T)
    return np.array(temperatures), np.array(rows).reshape(len(temperatures), -1)


def equilibrated_alloy_gains(covariance, boundaries, compositions, temperatures, sigma_x, sigma_T):
    """
    Expected information gain (temperatures, compositions) of alloys of the given compositions equilibrated at each of
    the temperatures, whose phases' compositions are measured with ``sigma_x`` after annealing at a temperature known to
    ``sigma_T``, propagated through the slopes of the boundaries (Lukas et al. 1977). An alloy in a single-phase region
    gives no information.
    """
    gains = np.zeros((len(temperatures), len(compositions)))
    for field in zip(boundaries[0::2], boundaries[1::2]):
        for x, dx, direction in tielines(field, temperatures):
            scale = measurement_scale(direction[..., 0], direction[..., 1], sigma_x, sigma_T)
            for i in np.flatnonzero(np.all(np.isfinite(x), axis=1)):
                inside = (x[i, 0] < compositions) & (compositions < x[i, 1])
                if inside.any():
                    gains[i, inside] = expected_information_gain(dx[i] * scale[i, :, None], covariance)
    return gains


# Plotting

def plot_diagram(ax, strategy, **kwargs):
    """Draw the phase boundaries and invariants of a mapped binary diagram."""
    kwargs = {'color': 'k', 'lw': 0.8, **kwargs}
    x = next(var for var in strategy.axis_vars if var != v.T)
    for line in strategy.get_tieline_data(x, v.T):
        for boundary in line.data:
            ax.plot(boundary.x, boundary.y, **kwargs)
    for invariant in strategy.get_invariant_data(x, v.T):
        ax.plot(invariant.xlim, invariant.ylim, **kwargs)


def ellipse(center, covariance, sigmas=3, num=100):
    """Points (num, 2) on the ``sigmas`` ellipse of a 2x2 covariance."""
    values, vectors = np.linalg.eigh(covariance)
    angle = np.linspace(0, 2 * np.pi, num)
    circle = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    return np.asarray(center) + sigmas * circle * np.sqrt(np.clip(values, 0, None)) @ vectors.T


def relative_standard_deviations(ax, fit, covariance, index):
    """Plot the standard deviations of the parameters ``index`` relative to their magnitudes."""
    sigma = np.sqrt(np.diag(covariance))[index]
    rows = np.arange(len(index))
    ax.barh(rows, sigma / np.abs(fit.theta[index]), color='tab:blue')
    ax.axvline(1, color='k', linewidth=0.8, linestyle='--')
    ax.set(xscale='log', yticks=rows, yticklabels=[fit.plot_labels[i] for i in index], ylim=(rows[-1] + 0.5, -0.5),
           xlabel='$\\sqrt{\\Sigma_{mm}} / |\\theta_m|$')


def data_label(observation):
    """A short label of a dataset, e.g. 'King1964 $\\Delta_\\mathrm{f}H^\\mathrm{C36}$', with the system if it is a ternary."""
    phases = ','.join(PHASE_LABELS.get(p, p) for p in observation.phases)
    kind = {'HM_FORM': '\\Delta_\\mathrm{f}H', 'SM_FORM': '\\Delta_\\mathrm{f}S', 'HM_MIX': '\\Delta_\\mathrm{mix}H',
            'SM_MIX': '\\Delta_\\mathrm{mix}S'}.get(observation.output)
    if observation.output.startswith('ACR_'):
        kind = f'a_\\mathrm{{{observation.output[4:].capitalize()}}}'
    quantity = 'phase eq.' if observation.output == 'ZPF' else f'${kind}^\\mathrm{{{phases}}}$'
    elements = sorted(set(observation.components) - {'VA'})
    return f'{observation.reference} {quantity}' + (f" ({'-'.join(el.capitalize() for el in elements)})" if len(elements) > 2 else '')


def plot_scaled_sensitivity(fig, fit, observations, index):
    """
    Plot Otis's scaled sensitivity of each of the ``observations`` to each of the parameters ``index``, the mean over the
    rows of the observation, with the parameters' standard deviations from the Laplace approximation, and its sums over
    the observations and over the parameters.
    """
    observations = sorted(observations, key=lambda o: ('-'.join(sorted(set(o.components) - {'VA'})), o.output, o.reference))
    covariance = fit.covariance
    Z = np.array([scaled_sensitivity(o.jacobian, covariance)[:, index].mean(axis=0) for o in observations])
    grid = fig.add_gridspec(2, 3, width_ratios=[len(index), 3, 0.4], height_ratios=[3, len(observations)], wspace=0.05, hspace=0.05)
    ax = fig.add_subplot(grid[1, 0])
    ax_param = fig.add_subplot(grid[0, 0], sharex=ax)
    ax_data = fig.add_subplot(grid[1, 1], sharey=ax)
    image = ax.imshow(np.log10(np.clip(Z, 1e-6, None)), aspect='auto', cmap='viridis', vmin=-6)
    ax.set_xticks(np.arange(len(index)), [fit.plot_labels[i] for i in index], rotation=90, fontsize=7)
    ax.set_yticks(np.arange(len(observations)), [data_label(o) for o in observations])
    ax_param.bar(np.arange(len(index)), Z.sum(axis=0), color='tab:blue')
    ax_param.set(yscale='log', ylabel='Sum over\ndatasets')
    # the decades that enclose the sums, labeled on the decades only: a range of under two decades otherwise labels
    # every minor tick, and they overlap
    total = Z.sum(axis=0)
    ax_param.set_ylim(10**np.floor(np.log10(total[total > 0].min())), 10**np.ceil(np.log10(total.max())))
    ax_param.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_param.tick_params(labelbottom=False)
    ax_data.barh(np.arange(len(observations)), Z.sum(axis=1), color='tab:blue')
    ax_data.set(xscale='log', xlabel='Sum over\nparameters')
    ax_data.tick_params(labelleft=False)
    fig.colorbar(image, cax=fig.add_subplot(grid[1, 2]), label='log$_{10}$ Z')


def savefig(fig):
    """Save a figure in figures/pdf/ and figures/png/, named and placed as the running script is in this repository."""
    name = Path(sys.argv[0]).resolve().relative_to(HERE).with_suffix('')
    for ext in ('pdf', 'png'):
        path = HERE / 'figures' / ext / name.with_suffix(f'.{ext}')
        path.parent.mkdir(parents=True, exist_ok=True)
        # PDFs have no creation date, so that a figure that does not change is the same file
        fig.savefig(path, dpi=200 if ext == 'png' else None, bbox_inches='tight',
                    metadata={'CreationDate': None} if ext == 'pdf' else None)
