import numpy as np


def compute_element_stiffness(E, I, le):
    EI = E * I

    return EI / le**3 * np.array([
        [12, 6 * le, -12, 6 * le],
        [6 * le, 4 * le**2, -6 * le, 2 * le**2],
        [-12, -6 * le, 12, -6 * le],
        [6 * le, 2 * le**2, -6 * le, 4 * le**2]
    ])


def compute_element_load_vector(w, le):
    """
    Consistent nodal load vector.
    Downward loads must be entered as negative values.
    """
    return w * le / 12 * np.array([
        6,
        le,
        6,
        -le
    ])


def compute_point_load_vector(value, dof, xi, le):
    """Equivalent nodal vector for a force or moment."""

    N = np.array([
        1 - 3 * xi**2 + 2 * xi**3,
        le * (xi - 2 * xi**2 + xi**3),
        3 * xi**2 - 2 * xi**3,
        le * (-xi**2 + xi**3)
    ])

    if dof == "v":
        return value * N

    if dof == "theta":
        return value * np.array([
            0,
            1 - xi,
            0,
            xi
        ])

    raise ValueError("Point-load dof must be 'v' or 'theta'")