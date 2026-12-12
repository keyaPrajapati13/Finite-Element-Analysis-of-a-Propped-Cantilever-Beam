import numpy as np


def hermite_shape_functions(xi, le):
    return np.array([
        1 - 3 * xi**2 + 2 * xi**3,
        le * (xi - 2 * xi**2 + xi**3),
        3 * xi**2 - 2 * xi**3,
        le * (-xi**2 + xi**3)
    ])


def hermite_first_derivative(xi, le):
    return np.array([
        (-6 * xi + 6 * xi**2) / le,
        1 - 4 * xi + 3 * xi**2,
        (6 * xi - 6 * xi**2) / le,
        -2 * xi + 3 * xi**2
    ])


def hermite_second_derivative(xi, le):
    return np.array([
        (-6 + 12 * xi) / le**2,
        (-4 + 6 * xi) / le,
        (6 - 12 * xi) / le**2,
        (-2 + 6 * xi) / le
    ])


def hermite_third_derivative(xi, le):
    return np.array([
        12 / le**3,
        6 / le**2,
        -12 / le**3,
        6 / le**2
    ])