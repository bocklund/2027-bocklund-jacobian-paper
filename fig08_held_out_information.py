"""
Expected against realized information gain: the Cu-Ni data on FCC alone are held out of the fit, each held-out
dataset's expected gain is predicted from the held-out fit, then the dataset is added back and the model refit.
"""
import matplotlib.pyplot as plt
import numpy as np
from espei.uncertainty import expected_information_gain
import common


def cu_ni_fcc(dataset):
    """Data on Cu-Ni FCC alone: its activities, enthalpies and entropies of mixing, and its miscibility gap."""
    return sorted(set(dataset['components']) - {'VA'}) == ['CU', 'NI'] and set(dataset['phases']) == {'FCC_A1'}


HELD_OUT = common.dataset_files(cu_ni_fcc)

prior = common.fitted_model(held_out=HELD_OUT)
held_out = [o for o in common.observations(prior) if o.file in HELD_OUT]
with common.timer(f'Expected information gain of the {len(held_out)} held-out datasets'):
    covariance = prior.covariance
    expected = [expected_information_gain(o.jacobian, covariance) for o in held_out]
with common.timer('Fit with each held-out dataset added back, and its information gain'):
    realized = [common.information_gain(common.fitted_model(held_out=[f for f in HELD_OUT if f != o.file], start=prior.theta), prior)
                for o in held_out]

for o, e, r in sorted(zip(held_out, expected, realized), key=lambda row: -row[1]):
    print(f'{o.output:7s} {o.reference:16s} {len(o.residuals):3d} rows: expected {e:5.2f}, realized {r:5.2f} nats')

fig, ax = plt.subplots(figsize=(3.5, 3.4), layout='constrained')
groups = {'Activity': ('o', {'ACR_CU', 'ACR_NI'}), 'Enthalpy of mixing': ('s', {'HM_MIX'}),
          'Entropy of mixing': ('^', {'SM_MIX'}), 'Miscibility gap': ('D', {'ZPF'})}
for label, (marker, outputs) in groups.items():
    rows = [(e, r) for o, e, r in zip(held_out, expected, realized) if o.output in outputs]
    if rows:
        ax.plot(*np.transpose(rows), marker, ls='', ms=5, label=label)
limit = 1.05 * max(*expected, *realized)
ax.plot([0, limit], [0, limit], 'k:', lw=1)
ax.set(xlim=(-0.1, limit), ylim=(-0.1, limit), xlabel='Expected information gain (nats)', ylabel='Realized information gain (nats)')
ax.legend(fontsize=7)
common.savefig(fig)
