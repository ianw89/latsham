import numpy as np
from math import log, exp, sqrt, cos, sin, pi
import os
import subprocess as sp
import time

def spherical_to_linear_parameters(hyperparams):
    if len(hyperparams) == 2:
        theta1, theta2 = hyperparams
        return [cos(theta1), sin(theta1), cos(theta2), sin(theta2)]

    else:
        assert len(hyperparams) % 3 == 0, "Hyperparams must be a multiple of 3 elements long."
        to_process = np.array(hyperparams).copy()
        to_return = []

        while len(to_process) > 0:
            # Get front three parameters
            theta, phi, psi = to_process[:3]
            to_process = to_process[3:]

            x = cos(theta)
            y = sin(theta) * cos(phi)
            z = sin(theta) * sin(phi) * cos(psi)
            w = sin(theta) * sin(phi) * sin(psi)

            to_return.extend([x, y, z, w])

        return to_return


def project_to_hypersphere(vec, radius=1.0):
    norm = sqrt(sum(v*v for v in vec))
    if norm == 0:
        raise ValueError("Cannot project the zero vector.")
    return [radius * v / norm for v in vec]


def linear_to_spherical_parameters(linear_params):
    
    # This is the old 2 halo prop -> 2 galaxy prop model
    if len(linear_params) == 4:
        x1, y1, x2, y2 = linear_params

        # Project the 2D vectors onto the unit circle
        vec1 = project_to_hypersphere([x1, y1])
        vec2 = project_to_hypersphere([x2, y2])

        x1, y1 = vec1
        x2, y2 = vec2

        theta1 = np.arccos(x1)
        theta2 = np.arccos(x2)

        return [theta1, theta2]

    # Otherwise, 4 halos props to some number of galaxy props.
    assert len(linear_params) % 4 == 0, "Linear params must be a multiple of 4 elements long."
    to_process = np.array(linear_params).copy()
    to_return = []

    while len(to_process) > 0:
        # Get front four parameters
        x, y, z, w = to_process[:4]
        to_process = to_process[4:]

        x, y, z, w = project_to_hypersphere([x, y, z, w])

        theta = np.arccos(x)
        phi = np.arctan2(np.sqrt(z*z + w*w), y)
        psi = np.arctan2(w, z)

        # Make them all positive and in the range [0, 2*pi) (some are really in [0, pi] and some are in [0, 2*pi])
        theta = theta % (2 * np.pi)
        phi = phi % (2 * np.pi)
        psi = psi % (2 * np.pi)

        to_return.extend([theta, phi, psi])

    return to_return
    
# tests
assert spherical_to_linear_parameters(linear_to_spherical_parameters([1, 0, 0, 0, 1, 0, 0, 0])) == [1, 0, 0, 0, 1, 0, 0, 0]

angles = np.random.rand(6)
angles[0] *= np.pi
angles[1] *= np.pi
angles[2] *= 2*np.pi
angles[3] *= np.pi
angles[4] *= np.pi
angles[5] *= 2*np.pi
lin = spherical_to_linear_parameters(angles)
angles2 = linear_to_spherical_parameters(lin)
lin2 = spherical_to_linear_parameters(angles2)
assert(np.max(np.abs(np.array(lin) - np.array(lin2))) < 1e-10)



