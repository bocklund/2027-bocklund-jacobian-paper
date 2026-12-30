"""
Isothermal section of Cu-Mg-Ni at 1073 K with 3-sigma bands normal to the phase boundaries and to the edges of the
tie-triangles, and 3-sigma ellipses of the tie-triangle vertices.
"""
import matplotlib.pyplot as plt
import pycalphad.plot.triangular  # registers the triangular projection
from espei.plot import plot_boundary_uncertainty
from espei.uncertainty import phase_boundaries, phase_nodes
import common

TEMPERATURE = 1073

fit = common.fitted_model()
covariance = fit.covariance
with common.timer(f'Map at {TEMPERATURE} K'):
    # pycalphad and ESPEI plot the second axis variable, X(MG), on x
    strategy = common.map_diagram(fit, ['CU', 'NI', 'MG'], TEMPERATURE)
with common.timer('Sensitivities of the boundaries and tie-triangles'):
    boundaries = phase_boundaries(strategy, fit.symbols)
    triangles = phase_nodes(strategy, fit.symbols)

fig = plt.figure(figsize=(3.5, 3.4), layout='constrained')
# drawn in compositions, which the projection maps to the Gibbs triangle
section = fig.add_subplot(projection='triangular')
for bd in boundaries:
    section.plot(bd.x, bd.y, color='k', linewidth=0.8)
for triangle in triangles:
    section.fill(triangle.x, triangle.y, facecolor='none', edgecolor='k', linewidth=0.8)
section.set_xlabel('$x_\\mathrm{Mg}$')
section.set_ylabel('$x_\\mathrm{Ni}$', rotation=60)
# next to the left edge of the triangle, which is the axis of x(Ni)
section.yaxis.set_label_coords(0.05, 0.55)
section.set_title(f'{TEMPERATURE} K')
# the bands are normal to the boundaries as drawn, so the layout must be final first
fig.draw_without_rendering()
plot_boundary_uncertainty(boundaries, triangles, covariance, ax=section)
common.savefig(fig)
