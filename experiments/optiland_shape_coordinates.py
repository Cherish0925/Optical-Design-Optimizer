"""Full-dimensional sag/slope coordinates for explicitly variable aspheres."""
import numpy as np

from optical_design_optimizer.evaluators.coordinates import (
    LinearCoordinateResidual, sag_slope_factor,
)


def shape_coordinates(evaluator):
    factor=np.eye(evaluator.n_variables)
    blocks=[]
    surfaces=sorted({v['surface'] for v in evaluator.variables if v['kind']=='even_asphere'})
    if not surfaces:
        raise ValueError('Sag/slope coordinates require explicitly variable asphere coefficients')
    for surface in surfaces:
        indices=[j for j,v in enumerate(evaluator.variables)
                 if v['surface']==surface and v['kind']=='even_asphere']
        powers=[evaluator.variables[j]['power'] for j in indices]
        local=sag_slope_factor(powers)
        factor[np.ix_(indices,indices)]=local
        blocks.append({'surface':surface,'variable_indices':indices,'powers':powers,
                       'reference_radius':evaluator.variables[indices[0]]['reference_radius'],
                       'factor_condition':float(np.linalg.cond(local))})
    coordinates=LinearCoordinateResidual(evaluator,evaluator.x0,evaluator.step_scale,factor)
    coordinates.description={'type':'full-dimensional linear sag/slope map','blocks':blocks,
        'metric':'Circular-area integral of normalized sag squared plus slope squared; conic and other coordinates use their declared scales'}
    return coordinates
