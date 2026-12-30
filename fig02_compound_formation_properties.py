"""Gibbs energy and enthalpy of formation of the compounds, with 3-sigma credible bands."""
import matplotlib.pyplot as plt
import numpy as np
from espei.uncertainty import standard_deviation
import common

COMPOUNDS = [('CUMG2', ('CU', 'MG'), 'CuMg$_2$'), ('LAVES_C15', ('CU', 'MG'), 'Cu$_2$Mg (C15)'),
             ('LAVES_C36', ('NI', 'MG'), 'MgNi$_2$ (C36)'), ('MG2NI', ('MG', 'NI'), 'Mg$_2$Ni')]
PROPERTIES = [('GM', '(a) Gibbs energy'), ('HM', '(b) Enthalpy')]
temperatures = np.linspace(300, 1200, 91)

fit = common.fitted_model()
covariance = fit.covariance
fig, axes = plt.subplots(1, 2, figsize=(7, 3), sharex=True, layout='constrained')
for color, (phase, configuration, label) in zip(['tab:blue', 'tab:orange', 'tab:green', 'tab:red'], COMPOUNDS):
    with common.timer(f'{label}: formation properties and their sensitivities'):
        site_fractions = common.endmember_site_fractions(fit, phase, configuration)
        values, jacobian = common.formation_properties(fit, phase, site_fractions, temperatures, props=[p for p, _ in PROPERTIES])
        sigma = standard_deviation(jacobian, covariance)
    for ax, value, sd in zip(axes, values, sigma):
        ax.plot(temperatures, value / 1000, color=color, label=label)
        ax.fill_between(temperatures, (value - 3 * sd) / 1000, (value + 3 * sd) / 1000, color=color, alpha=0.3, linewidth=0)
for ax, (_, name) in zip(axes, PROPERTIES):
    ax.set(title=name, xlabel='Temperature (K)', ylabel=f'{name[4:]} of formation (kJ/mol)')
fig.legend(*axes[0].get_legend_handles_labels(), loc='outside right center', fontsize=8)
common.savefig(fig)
