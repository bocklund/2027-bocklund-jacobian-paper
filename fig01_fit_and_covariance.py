"""
The fit's Laplace posterior: (a) a corner plot of coupled Mg-Ni parameters, the marginal densities and the 1- and 2-sigma
ellipses, and (b) the standard deviations of the parameters of Mg-Ni and the ternary relative to their magnitudes.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
import common

SUBSYSTEMS = ('MG-NI', 'CU-MG-NI')
CORNER = ['LIQUID MG,NI L0', 'LIQUID MG,NI L1', 'LAVES_C36 NI:MG G', 'LAVES_C36 NI:MG G T', 'MG2NI MG:NI G', 'MG2NI MG:NI G T']

with common.timer('Fit and Laplace covariance'):
    fit = common.fitted_model()
    covariance = fit.covariance
print(f'{len(fit.symbols)} parameters, {len(fit.data.residuals)} residuals, reduced chi^2 {fit.reduced_chi2:.2f}')

fig = plt.figure(figsize=(7, 4.2), layout='constrained')
sub_corner, sub_sigma = fig.subfigures(1, 2, width_ratios=[4.2, 2.8])
index = [fit.labels.index(p) for p in CORNER]
# temperature coefficients in J/mol/K, the other parameters in kJ/mol
units = np.array([1.0 if label.endswith(' T') else 1e-3 for label in CORNER])
theta, cov = fit.theta[index] * units, covariance[np.ix_(index, index)] * np.outer(units, units)
names = [f"{fit.plot_labels[i]}\n({'J/mol/K' if label.endswith(' T') else 'kJ/mol'})" for i, label in zip(index, CORNER)]
axes = sub_corner.subplots(len(index), len(index), sharex='col')
for row in range(len(index)):
    for col in range(len(index)):
        ax = axes[row, col]
        if row < col:
            ax.axis('off')
            continue
        if row == col:
            s = np.sqrt(cov[col, col])
            x = np.linspace(-4, 4, 200) * s + theta[col]
            ax.plot(x, np.exp(-0.5 * ((x - theta[col]) / s)**2), color='tab:blue')
            ax.set_yticks([])
        else:
            for k in (1, 2):
                ax.plot(*common.ellipse(theta[[col, row]], cov[np.ix_([col, row], [col, row])], sigmas=k).T, color='tab:blue', linewidth=1)
            if col > 0:
                ax.sharey(axes[row, 0])
            ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.tick_params(labelsize=6, labelbottom=row == len(index) - 1, labelleft=col == 0 and row > 0)
        ax.tick_params(axis='x', labelrotation=45)
        if row == len(index) - 1:
            ax.set_xlabel(names[col], fontsize=6)
        if col == 0 and row > 0:
            ax.set_ylabel(names[row], fontsize=6)
sub_corner.suptitle('(a) Mg-Ni parameters', fontsize=10)

ax = sub_sigma.subplots()
common.relative_standard_deviations(ax, fit, covariance, [i for i, s in enumerate(fit.subsystems) if s in SUBSYSTEMS])
ax.tick_params(axis='y', labelsize=7)
sub_sigma.suptitle('(b) Relative standard deviation', fontsize=10)
common.savefig(fig)
