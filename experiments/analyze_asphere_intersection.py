"""Check one captured native ray/asphere intersection independently.

This solves one local surface equation using the captured outgoing ray and
actual surface frames. It neither traces an optical system nor replaces a
failed native merit. A converged root establishes that intersection, not its
uniqueness or a diagnosis of the native tracing implementation.
"""
from __future__ import annotations

import argparse
from decimal import Decimal, localcontext
import json
from pathlib import Path

import numpy as np


def intersect_even_asphere(position, direction, radius, conic, coefficients, *,
                          initial_distance=None):
    """Find a root from a stated seed, with 70-digit arithmetic.

    Parameters 1..8 multiply radial powers 2..16. Returned accuracy refers to
    the supplied floating-point geometry; it does not add precision to that
    native capture. The default seed is the vertex-plane crossing. A different
    seed can investigate another root but does not identify the native solver's
    initialization. Failure to converge is not proof of no intersection.
    """
    def dec(value):
        return Decimal.from_float(float(value))

    with localcontext() as context:
        context.prec = 70
        p = [dec(value) for value in position]
        d = [dec(value) for value in direction]
        c = Decimal(0) if radius is None or np.isinf(radius) else 1 / dec(radius)
        k = dec(conic)
        a = [dec(value) for value in coefficients]

        def value_and_derivative(distance):
            point = [pi + distance * di for pi, di in zip(p, d)]
            q = point[0]**2 + point[1]**2
            radicand = 1 - (1 + k) * c*c*q
            if radicand <= 0:
                raise ValueError('The Newton iterate is outside the smooth conic sag domain')
            root = radicand.sqrt()
            terms = [c*q / (1 + root)] + [ai*q**(i+1) for i, ai in enumerate(a)]
            sag = sum(terms)
            sag_q = c / (2*root) + sum((i+1)*ai*q**i for i, ai in enumerate(a))
            dq = 2 * (point[0]*d[0] + point[1]*d[1])
            return point[2]-sag, d[2]-sag_q*dq, point, radicand, terms, sag_q

        if not d[2]:
            raise ValueError('This local probe needs a finite vertex-plane crossing')
        plane_distance = -p[2] / d[2]
        distance = plane_distance if initial_distance is None else dec(initial_distance)
        seed_distance = distance
        for iteration in range(50):
            residual, derivative, point, radicand, terms, sag_q = value_and_derivative(distance)
            if abs(residual) < Decimal('1e-55'):
                break
            if not derivative:
                raise ValueError('The local ray/surface equation has zero derivative')
            distance -= residual / derivative
        else:
            raise ValueError('The local Newton probe did not converge')
        normal = [-2*point[0]*sag_q, -2*point[1]*sag_q, Decimal(1)]
        normal_length = sum(value*value for value in normal).sqrt()
        return {
            'distance': float(distance),
            'initial_plane_distance': float(plane_distance),
            'seed_distance': float(seed_distance),
            'newton_updates': iteration,
            'position': [float(value) for value in point],
            'equation_residual': str(residual),
            'equation_derivative': float(derivative),
            'conic_radicand': float(radicand),
            'radial_distance': float((point[0]**2 + point[1]**2).sqrt()),
            'sag_absolute_term_sum': float(sum(abs(term) for term in terms)),
            'surface_normal': [float(value/normal_length) for value in normal],
        }


def snell_margin(direction, normal, incident_index, transmitted_index):
    """Return the squared transmitted normal cosine from Snell's law.

    A negative value means total internal reflection at this local intersection.
    The sign of the surface normal does not affect the result. This local test
    does not establish that the complete optical path is valid.
    """
    direction = np.asarray(direction, dtype=float)
    normal = np.asarray(normal, dtype=float)
    cosine = np.dot(direction, normal) / (np.linalg.norm(direction)*np.linalg.norm(normal))
    return float(1 - (incident_index/transmitted_index)**2 * (1 - cosine*cosine))


def analyze(capture):
    result = {
        'native_evaluations_added': 0,
        'method': 'Local even-asphere intersection from the vertex-plane seed; 70-digit arithmetic',
        'scope': 'Existence and local conditioning of a root for the captured ray and geometry',
        'lens_units': capture['lens_units'],
        'points': [],
    }
    for state in capture['points']:
        for configuration in state['configurations']:
            before, surface = configuration['surfaces']
            incoming, native = configuration['rays']
            if incoming['error_code']:
                raise ValueError('The incoming native ray did not reach the preceding surface')
            previous_rotation = np.asarray(before['rotation_rows'])
            rotation = np.asarray(surface['rotation_rows'])
            position = rotation.T @ (
                previous_rotation @ incoming['position']
                + np.asarray(before['origin']) - np.asarray(surface['origin']))
            direction = rotation.T @ previous_rotation @ incoming['direction']
            root = intersect_even_asphere(
                position, direction, surface['radius'], surface['conic'],
                [entry['value'] for entry in surface['even_coefficients']])
            record = {
                'point': state['point'],
                'configuration': configuration['configuration'],
                'native_full_merit': state['native_mf'],
                'native_local_error': native['error_code'],
                **root,
                'within_clear_aperture': root['radial_distance'] <= surface['semi_diameter'],
            }
            if native['error_code'] == 0:
                record['native_local_position_max_difference'] = float(
                    np.max(np.abs(np.asarray(root['position']) - native['position'])))
                record['native_sag_difference'] = float(abs(
                    root['position'][2] - native['native_sag']['sag']))
            result['points'].append(record)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(json.loads(args.capture.read_text()))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'points': len(result['points']), 'native_evaluations_added': 0}))


if __name__ == '__main__':
    main()
