"""
Enthalpy of mixing of the liquid with 3-sigma credible bands and the data: (a-c) in the three binaries, and (d) on the
section from Cu0.5Ni0.5 to Mg.
"""
import matplotlib.pyplot as plt
import numpy as np
from pycalphad import variables as v
from espei.uncertainty import standard_deviation
import common

SYSTEMS = [('CU', 'MG', 1100), ('CU', 'NI', 1750), ('MG', 'NI', 1008)]
TERNARY_TEMPERATURE = 1008
fractions = np.linspace(0.005, 0.995, 100)
band = dict(color='tab:blue', alpha=0.35, linewidth=0)
legend = dict(fontsize=6, handlelength=1.5, labelspacing=0.3)

fit = common.fitted_model()
covariance = fit.covariance
fig, axes = plt.subplots(2, 2, figsize=(7, 6), layout='constrained')
for ax, letter, (a, b, temperature) in zip(axes.flat, 'abc', SYSTEMS):
    with common.timer(f'{a}-{b}: liquid HM_MIX and its sensitivities'):
        conditions = [{v.N: 1, v.P: common.P, v.T: temperature, v.X(b): x} for x in fractions]
        hm_mix, jacobian = common.isolated_phase_property(fit, [a, b, 'VA'], 'LIQUID', conditions, 'HM_MIX')
        sigma = standard_deviation(jacobian, covariance)
    ax.plot(fractions, hm_mix / 1000, color='k', label=f'Model, {temperature} K')
    ax.fill_between(fractions, (hm_mix - 3 * sigma) / 1000, (hm_mix + 3 * sigma) / 1000, label='3$\\sigma$ credible band', **band)
    for marker, (reference, x, values, T) in zip('osd^v<>p*hX', common.mixing_data('HM_MIX', 'LIQUID', [a, b])):
        ax.plot(x[:, 1], values / 1000, marker, ms=4, fillstyle='none', label=f'{reference} ({T.min():.0f}-{T.max():.0f} K)' if T.min() != T.max() else f'{reference} ({T[0]:.0f} K)')
    ax.set(xlim=(0, 1), xlabel=f'$x_\\mathrm{{{b.capitalize()}}}$', ylabel='Enthalpy of mixing (kJ/mol)', title=f'({letter}) {a.capitalize()}-{b.capitalize()}')
    ax.legend(**legend)

ax = axes[1, 1]
with common.timer('Liquid HM_MIX on the ternary section and its sensitivities'):
    conditions = [{v.N: 1, v.P: common.P, v.T: TERNARY_TEMPERATURE, v.X('MG'): x, v.X('NI'): (1 - x) / 2} for x in fractions]
    hm_mix, jacobian = common.isolated_phase_property(fit, common.COMPONENTS, 'LIQUID', conditions, 'HM_MIX')
    sigma = standard_deviation(jacobian, covariance)
ax.plot(fractions, hm_mix / 1000, color='k', label=f'Model, {TERNARY_TEMPERATURE} K')
ax.fill_between(fractions, (hm_mix - 3 * sigma) / 1000, (hm_mix + 3 * sigma) / 1000, label='3$\\sigma$ credible band', **band)
labels = set()
for reference, x, values, T in common.mixing_data('HM_MIX', 'LIQUID', ['CU', 'MG', 'NI']):
    on_section = np.abs(x[:, 0] / (x[:, 0] + x[:, 2]) - 0.5) < 0.02
    label = f'{reference} ({T[0]:.0f} K)'
    ax.plot(x[on_section, 1], values[on_section] / 1000, 'o', ms=4, fillstyle='none', color='tab:gray', label=None if label in labels else label)
    labels.add(label)
ax.set(xlim=(0, 1), xlabel='$x$ in (Cu$_{0.5}$Ni$_{0.5}$)$_{1-x}$Mg$_x$', ylabel='Enthalpy of mixing (kJ/mol)', title='(d) Cu-Mg-Ni')
ax.legend(**legend)
common.savefig(fig)
