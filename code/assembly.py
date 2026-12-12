import numpy as np
import element_matrices as em


def generate_mesh(data):
    nodes = []
    elements = []
    previous_end = None

    for segment in data["mesh"]:
        x0 = segment["x_start"]
        x1 = segment["x_end"]
        n = int(segment["elements"])

        if n < 1 or x1 <= x0:
            raise ValueError("Invalid mesh segment")

        if previous_end is not None and not np.isclose(x0, previous_end):
            raise ValueError("Mesh segments must be contiguous")

        seg_nodes = np.linspace(x0, x1, n + 1)
        start = len(nodes) - 1 if nodes else 0
        nodes.extend(seg_nodes if not nodes else seg_nodes[1:])

        for i in range(n):
            elements.append({
                "node1": start + i,
                "node2": start + i + 1,
                "I_mult": segment["I_multiplier"]
            })

        previous_end = x1

    return np.asarray(nodes), elements


def build_dof_map(nodes, elements, data):
    """Creates duplicated rotational DOFs at internal hinges."""
    hinge_nodes = set()

    for x in data.get("hinges", []):
        idx = int(np.argmin(abs(nodes - float(x))))

        if abs(nodes[idx] - float(x)) > 1e-9:
            raise ValueError("Hinge must lie on a mesh node")

        if idx == 0 or idx == len(nodes) - 1:
            raise ValueError("Hinge must be internal")

        hinge_nodes.add(idx)

    next_dof = 2 * len(nodes)
    right_rotation = {}

    for idx in sorted(hinge_nodes):
        right_rotation[idx] = next_dof
        next_dof += 1

    element_dofs = []

    for element in elements:
        n1 = element["node1"]
        n2 = element["node2"]

        theta_left = (
            right_rotation[n1]
            if n1 in right_rotation
            else 2 * n1 + 1
        )

        theta_right = 2 * n2 + 1

        element_dofs.append([
            2 * n1,
            theta_left,
            2 * n2,
            theta_right
        ])

    node_dofs = {}

    for i in range(len(nodes)):
        if i in right_rotation:
            theta = [2 * i + 1, right_rotation[i]]
        else:
            theta = 2 * i + 1

        node_dofs[i] = {
            "v": 2 * i,
            "theta": theta
        }

    return element_dofs, node_dofs, next_dof


def distributed_load_at(x, data):
    return sum(
        load["w"]
        for load in data["loads"]["distributed"]
        if load["x_start"] <= x <= load["x_end"]
    )


def element_distributed_load(x0, x1, data, nquad=8):
    points = {x0, x1}

    for load in data["loads"]["distributed"]:
        if x0 < load["x_start"] < x1:
            points.add(load["x_start"])

        if x0 < load["x_end"] < x1:
            points.add(load["x_end"])

    gauss_points, gauss_weights = np.polynomial.legendre.leggauss(nquad)
    result = np.zeros(4)
    le = x1 - x0

    for lo, hi in zip(sorted(points)[:-1], sorted(points)[1:]):
        xx = 0.5 * (hi - lo) * gauss_points + 0.5 * (hi + lo)
        ww = 0.5 * (hi - lo) * gauss_weights

        for x, weight in zip(xx, ww):
            xi = (x - x0) / le
            shape = em.compute_point_load_vector(1.0, "v", xi, le)
            result += weight * distributed_load_at(float(x), data) * shape

    return result


def point_load_global(nodes, load, element_dofs, ndof):
    x = load["x"]

    if x < nodes[0] - 1e-10 or x > nodes[-1] + 1e-10:
        raise ValueError("Point load lies outside the mesh")

    element = min(
        max(np.searchsorted(nodes, x, side="right") - 1, 0),
        len(nodes) - 2
    )

    x0 = nodes[element]
    x1 = nodes[element + 1]
    xi = (x - x0) / (x1 - x0)

    vector = np.zeros(ndof)
    dofs = element_dofs[element]

    vector[dofs] += em.compute_point_load_vector(
        load["P"],
        load.get("dof", "v"),
        xi,
        x1 - x0
    )

    return vector


def build_global_system(nodes, elements, data):
    element_dofs, node_dofs, ndof = build_dof_map(
        nodes,
        elements,
        data
    )

    K = np.zeros((ndof, ndof))
    F = np.zeros(ndof)

    E = data["material"]["E"]
    I_base = data["section"]["I_base"]

    for element, dofs in zip(elements, element_dofs):
        n1 = element["node1"]
        n2 = element["node2"]

        x0 = nodes[n1]
        x1 = nodes[n2]
        le = x1 - x0

        ke = em.compute_element_stiffness(
            E,
            I_base * element["I_mult"],
            le
        )

        fe = element_distributed_load(x0, x1, data)

        K[np.ix_(dofs, dofs)] += ke
        F[dofs] += fe

    for load in data["loads"]["point"]:
        F += point_load_global(
            nodes,
            load,
            element_dofs,
            ndof
        )

    return K, F, element_dofs, node_dofs