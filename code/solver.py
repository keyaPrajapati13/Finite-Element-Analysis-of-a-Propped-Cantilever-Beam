import numpy as np


def apply_bcs_and_hinges(
    K,
    F,
    nodes,
    boundary_conditions,
    node_dofs
):
    constrained = []

    for bc in boundary_conditions:
        index = int(np.argmin(abs(nodes - bc["x"])))

        if abs(nodes[index] - bc["x"]) > 1e-9:
            raise ValueError(
                f"Boundary condition at x={bc['x']} "
                "is not located on a mesh node"
            )

        if bc["type"] == "fixed":
            constrained.append(node_dofs[index]["v"])

            theta = node_dofs[index]["theta"]

            if isinstance(theta, list):
                constrained.extend(theta)
            else:
                constrained.append(theta)

        elif bc["type"] == "roller":
            constrained.append(node_dofs[index]["v"])

        else:
            raise ValueError(
                f"Unknown boundary condition: {bc['type']}"
            )

    constrained = sorted(set(constrained))
    free = np.setdiff1d(np.arange(len(F)), constrained)

    Kff = K[np.ix_(free, free)]
    Ff = F[free]

    return Kff, Ff, free, constrained


def solve(Kff, Ff, ndof, free_dofs):
    U = np.zeros(ndof)
    U[free_dofs] = np.linalg.solve(Kff, Ff)
    return U


def reactions(K, F, U):
    return K @ U - F