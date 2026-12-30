"""The three binary phase diagrams with the data and 3-sigma credible bands normal to their phase boundaries, on the
invariant temperatures and around the invariant points."""
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from espei.plot import dataplot, plot_boundary_uncertainty
from espei.uncertainty import phase_boundaries, phase_nodes
from pycalphad import variables as v
import common

SYSTEMS = [('CU', 'MG', (300, 1400, 10)), ('CU', 'NI', (300, 1800, 10)), ('MG', 'NI', (300, 1800, 10))]

fit = common.fitted_model()
covariance = fit.covariance
ds = common.datasets()
fig, axes = plt.subplots(1, 3, figsize=(7, 3.9), layout='constrained')
phases = {}
diagrams = []
for ax, (a, b, temperatures) in zip(axes, SYSTEMS):
    with common.timer(f'{a}-{b}: map'):
        strategy = common.map_diagram(fit, [a, b], temperatures)
    with common.timer(f'{a}-{b}: sensitivities of the boundaries and invariants'):
        boundaries = phase_boundaries(strategy, fit.symbols)
        invariants = phase_nodes(strategy, fit.symbols)
    diagrams.append((ax, boundaries, invariants))
    for bd in boundaries:
        ax.plot(bd.x, bd.y, color='k', linewidth=0.8)
    for inv in invariants:
        ax.plot([inv.x.min(), inv.x.max()], [inv.y[0]] * 2, color='k', linewidth=0.8)
    dataplot([a, b, 'VA'], sorted(fit.dbf.phases), {v.P: common.P, v.T: (1, 1, 1), v.X(b): (0, 1, 0.01)}, ds, ax=ax,
             plot_kwargs={'markersize': 3, 'markeredgewidth': 0.6})
    # dataplot's legend has a patch for every phase and a marker for each reference: the phases are shared by all the
    # diagrams, the references go below each diagram
    handles = ax.get_legend().legend_handles
    ax.get_legend().remove()
    phases.update({h.get_label(): h for h in handles if isinstance(h, Patch)})
    ax.legend(handles=[h for h in handles if not isinstance(h, Patch)], loc='upper center', bbox_to_anchor=(0.5, -0.27),
              ncols=2, fontsize=6, frameon=False, handletextpad=0.2, columnspacing=0.8, labelspacing=0.3)
    ax.set(xlim=(0, 1), ylim=temperatures[:2], xlabel=f'$x_\\mathrm{{{b.capitalize()}}}$', title=f'{a.capitalize()}-{b.capitalize()}')
    ax.set_box_aspect(1)
axes[0].set_ylabel('Temperature (K)')
fig.legend(handles=list(phases.values()), loc='outside lower center', ncols=4, fontsize=7, frameon=False)
# the bands are normal to the boundaries as drawn, so the layout must be final first
fig.draw_without_rendering()
for ax, boundaries, invariants in diagrams:
    plot_boundary_uncertainty(boundaries, invariants, covariance, ax=ax)
common.savefig(fig)
