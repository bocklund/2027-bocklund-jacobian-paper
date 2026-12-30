"""
Otis's scaled sensitivity of a subset of the datasets of Mg-Ni and the ternary, the data of each source and type
together, to each parameter of Mg-Ni and the ternary at the fit.
"""
import matplotlib.pyplot as plt
import numpy as np
import common

SUBSYSTEMS = ('MG-NI', 'CU-MG-NI')
# (subsystem, output, reference)
DATASETS = [('MG-NI', 'HM_FORM', 'Feufel1995'), ('MG-NI', 'HM_FORM', 'King1964'), ('MG-NI', 'SM_FORM', 'Lukashenko1966'),
            ('MG-NI', 'HM_MIX', 'Feufel1995'), ('MG-NI', 'ZPF', 'Haughton1934'), ('MG-NI', 'ZPF', 'LieserWitte1952'),
            ('MG-NI', 'ZPF', 'Micke1996'), ('CU-MG-NI', 'HM_FORM', 'PredelRuge1972b'),
            ('CU-MG-NI', 'HM_MIX', 'Feufel1995'), ('CU-MG-NI', 'ACR_MG', 'Gnanasekaran1994'), ('CU-MG-NI', 'ZPF', 'Fehrenbach1972'),
            ('CU-MG-NI', 'ZPF', 'Mikheeva1956'), ('CU-MG-NI', 'ZPF', 'IpserGnanasekaran1995')]


def subsystem(observation):
    return '-'.join(sorted(set(observation.components) - {'VA'}))


fit = common.fitted_model()
observations = common.observations(fit)
grouped = []
for system, output, reference in DATASETS:
    parts = [o for o in observations if (subsystem(o), o.output, o.reference) == (system, output, reference)]
    grouped.append(parts[0]._replace(phases=sorted({p for o in parts for p in o.phases}),
                                     residuals=np.concatenate([o.residuals for o in parts]),
                                     jacobian=np.concatenate([o.jacobian for o in parts])))
index = [i for i, s in enumerate(fit.subsystems) if s in SUBSYSTEMS]
fig = plt.figure(figsize=(7, 6.2), layout='constrained')
with common.timer('Scaled sensitivities'):
    common.plot_scaled_sensitivity(fig, fit, grouped, index)
common.savefig(fig)
