"""
Experimental design over experiments defined by what is controlled and what is measured: an alloy equilibrated at a
temperature, whose phases' compositions are measured, and DSC of an alloy, whose thermal arrests are measured. The model at
the fit predicts each outcome, and the Jansson derivatives of the predicted compositions and temperatures, divided by the
standard deviations of the measurements, give the expected information gain, 1/2 ln det(I + J Sigma J^T).
"""
import matplotlib.pyplot as plt
import numpy as np
from espei.uncertainty import expected_information_gain, phase_boundaries, phase_nodes
import common

BINARIES = [('CU', 'MG', (300, 1400)), ('CU', 'NI', (300, 1800)), ('MG', 'NI', (300, 1900))]
# Standard deviations of the measurements: temperatures (DSC arrests, anneals) to 10 K, compositions (alloys, phases by
# EPMA) to 0.01
DSC_T, DSC_X = 10.0, 0.01
EQUILIBRATED_T, EQUILIBRATED_X = 10.0, 0.01
# candidate alloys, the same for both experiments
COMPOSITIONS = np.linspace(0.01, 0.99, 99)
STEP_T = 10.0

fit = common.fitted_model()
covariance = fit.covariance
fig, axes = plt.subplots(2, 3, figsize=(7, 4.1), sharex=True, gridspec_kw={'height_ratios': [2.2, 1]}, layout='constrained')
for (a, b, (low, high)), ax_map, ax_dsc in zip(BINARIES, axes[0], axes[1]):
    with common.timer(f'{a}-{b}: map and sensitivities of the boundaries and invariants'):
        strategy = common.map_diagram(fit, [a, b], (low, high, 10))
        boundaries = phase_boundaries(strategy, fit.symbols)
        invariants = phase_nodes(strategy, fit.symbols)
    with common.timer(f'{a}-{b}: DSC of each alloy, each alloy equilibrated at each temperature'):
        arrests = [common.dsc_arrests(boundaries, invariants, x, DSC_T, DSC_X) for x in COMPOSITIONS]
        dsc = np.array([expected_information_gain(J, covariance) for _, J in arrests])
        temperatures = np.arange(low, high + 1, STEP_T)
        equilibrated = common.equilibrated_alloy_gains(covariance, boundaries, COMPOSITIONS, temperatures, EQUILIBRATED_X, EQUILIBRATED_T)

    best_dsc = int(np.argmax(dsc))
    i, j = np.unravel_index(np.argmax(equilibrated), equilibrated.shape)
    print(f'{a}-{b}: DSC best at X({b}) = {COMPOSITIONS[best_dsc]:.2f}, {dsc[best_dsc]:.2f} nats, arrests at '
          + ', '.join(f'{T:.0f}' for T in arrests[best_dsc][0]) + ' K')
    print(f'{a}-{b}: equilibrated best at X({b}) = {COMPOSITIONS[j]:.2f}, {temperatures[i]:.0f} K, {equilibrated[i, j]:.2f} nats')

    # rasterized, so that PDF viewers draw no seams between the cells
    mesh = ax_map.pcolormesh(COMPOSITIONS, temperatures, equilibrated, shading='nearest', cmap='viridis', rasterized=True)
    fig.colorbar(mesh, ax=ax_map, location='top', label='Equilibrated alloy (nats)', shrink=0.9)
    common.plot_diagram(ax_map, strategy, color='w', lw=0.6)
    ax_map.plot(COMPOSITIONS[j], temperatures[i], 'r*', ms=9, mec='k', mew=0.5, clip_on=False, label='Most informative equilibrated alloy')
    ax_map.plot([COMPOSITIONS[best_dsc]] * len(arrests[best_dsc][0]), arrests[best_dsc][0], 'o', ms=4, mfc='C1', mec='k', mew=0.5,
                clip_on=False, label='Arrests of the most informative DSC alloy')
    ax_map.set(ylim=(low, high), title=f'{a.capitalize()}-{b.capitalize()}')
    ax_map.set_box_aspect(1)
    ax_dsc.plot(COMPOSITIONS, dsc, 'k-', lw=1)
    ax_dsc.plot(COMPOSITIONS[best_dsc], dsc[best_dsc], 'o', ms=4, mfc='C1', mec='k', mew=0.5)
    ax_dsc.set(xlim=(0, 1), ylim=(0, None), xlabel=f'$x_\\mathrm{{{b.capitalize()}}}$')
axes[0, 0].set_ylabel('Temperature (K)')
axes[1, 0].set_ylabel('DSC (nats)')
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside lower center', ncols=2, fontsize=7, frameon=False)
common.savefig(fig)
