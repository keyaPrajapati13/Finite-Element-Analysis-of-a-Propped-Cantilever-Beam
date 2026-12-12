import copy
import numpy as np
import matplotlib.pyplot as plt
import assembly
import solver


def max_deflection_h(nel, base_data):
    data = copy.deepcopy(base_data)

    total_length = sum(
        segment["x_end"] - segment["x_start"]
        for segment in data["mesh"]
    )

    remaining = nel

    for i, segment in enumerate(data["mesh"]):
        if i == len(data["mesh"]) - 1:
            count = remaining
        else:
            count = max(
                1,
                round(
                    nel
                    * (segment["x_end"] - segment["x_start"])
                    / total_length
                )
            )
            remaining -= count

        segment["elements"] = count

    nodes, elements = assembly.generate_mesh(data)

    K, F, _, node_dofs = assembly.build_global_system(
        nodes,
        elements,
        data
    )

    Kff, Ff, free_dofs, _ = solver.apply_bcs_and_hinges(
        K,
        F,
        nodes,
        data["boundary_conditions"],
        node_dofs
    )

    U = solver.solve(
        Kff,
        Ff,
        len(F),
        free_dofs
    )

    return np.min(U[0::2])


def solve_p_ritz(degree, data, nquad=160):
    """
    Polynomial Ritz solution using mesh, material, load, and support data
    from the JSON input.
    """

    if data.get("hinges"):
        raise ValueError(
            "Use h-FEM for models with hinges. "
            "A single global polynomial cannot represent a slope jump."
        )

    L = data["mesh"][-1]["x_end"]
    E = data["material"]["E"]
    I_base = data["section"]["I_base"]

    nbase = degree + 1
    powers = np.arange(nbase, dtype=float)

    constraint_rows = []

    for bc in data["boundary_conditions"]:
        u = bc["x"] / L

        # v(x) = 0
        constraint_rows.append(u ** powers)

        # theta(x) = 0 for fixed support
        if bc["type"] == "fixed":
            constraint_rows.append(
                np.r_[
                    0.0,
                    powers[1:] * u ** (powers[1:] - 1)
                ] / L
            )

    C = np.asarray(constraint_rows)

    _, singular_values, vh = np.linalg.svd(
        C,
        full_matrices=True
    )

    tolerance = (
        max(C.shape)
        * np.finfo(float).eps
        * singular_values[0]
    )

    rank = np.sum(singular_values > tolerance)
    Z = vh[rank:].T

    if Z.shape[1] == 0:
        raise ValueError(
            "Polynomial degree is too low for the boundary conditions"
        )

    gauss_points, gauss_weights = np.polynomial.legendre.leggauss(
        nquad
    )

    K = np.zeros((Z.shape[1], Z.shape[1]))
    f = np.zeros(Z.shape[1])

    def basis(u):
        return u ** powers[:, None]

    def second_basis_derivative(u):
        return (
            powers[:, None]
            * (powers[:, None] - 1)
            * u ** np.maximum(powers[:, None] - 2, 0)
            / L**2
        )

    for segment in data["mesh"]:
        seg_lo = segment["x_start"]
        seg_hi = segment["x_end"]
        EI = E * I_base * segment["I_multiplier"]

        points = {seg_lo, seg_hi}

        for load in data["loads"]["distributed"]:
            if seg_lo < load["x_start"] < seg_hi:
                points.add(load["x_start"])

            if seg_lo < load["x_end"] < seg_hi:
                points.add(load["x_end"])

        points = sorted(points)

        for lo, hi in zip(points[:-1], points[1:]):
            x = (
                0.5 * (hi - lo) * gauss_points
                + 0.5 * (hi + lo)
            )

            weights = 0.5 * (hi - lo) * gauss_weights

            B = Z.T @ second_basis_derivative(x / L)
            K += EI * (B * weights) @ B.T

            q = np.array([
                sum(
                    load["w"]
                    for load in data["loads"]["distributed"]
                    if load["x_start"] <= xi <= load["x_end"]
                )
                for xi in x
            ])

            f += (Z.T @ basis(x / L) * weights) @ q

    for load in data["loads"]["point"]:
        u = load["x"] / L
        point_basis = basis(np.array([u]))[:, 0]

        if load.get("dof", "v") == "theta":
            point_basis = np.r_[
                0.0,
                powers[1:] * u ** (powers[1:] - 1)
            ] / L

        f += load["P"] * (Z.T @ point_basis)

    coefficients = np.linalg.solve(K, f)

    x_plot = np.linspace(0, L, 5001)
    displacement = (
        (Z @ coefficients)
        @ basis(x_plot / L)
    )

    return np.min(displacement)


def run_convergence_study(
    data,
    output_path="group12_convergence.png"
):
    element_counts = np.array([
        3,
        6,
        12,
        24,
        48,
        96,
        192
    ])

    h_values = np.array([
        max_deflection_h(int(n), data)
        for n in element_counts
    ])

    reference = max_deflection_h(384, data)

    degrees = np.arange(3, 16)

    p_values = np.array([
        solve_p_ritz(int(degree), data)
        for degree in degrees
    ])

    fig, ax = plt.subplots(
        1,
        2,
        figsize=(10, 4.1),
        layout="constrained"
    )

    ax[0].plot(
        element_counts,
        -1000 * h_values,
        "o-",
        label="Cubic Hermite h-FEM"
    )

    ax[0].axhline(
        -1000 * reference,
        linestyle="--",
        label="384-element reference"
    )

    ax[0].set_xscale("log", base=2)
    ax[0].set_xlabel("Total elements")
    ax[0].set_ylabel("Maximum downward deflection (mm)")
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8)

    ax[1].plot(
        degrees,
        -1000 * p_values,
        "o-",
        label="Ritz p-version"
    )

    ax[1].axhline(
        -1000 * reference,
        linestyle="--",
        label="384-element reference"
    )

    ax[1].set_xlabel("Polynomial degree p")
    ax[1].set_ylabel("Maximum downward deflection (mm)")
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=8)

    fig.savefig(output_path, dpi=220)
    plt.close(fig)