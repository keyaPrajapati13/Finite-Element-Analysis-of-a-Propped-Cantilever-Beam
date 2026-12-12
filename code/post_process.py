import numpy as np
import matplotlib.pyplot as plt
import shape_functions as sf


def calculate_profiles(
    nodes,
    elements,
    U,
    data,
    element_dofs,
    n_samples=10
):
    xs = []
    vs = []
    shears = []
    moments = []
    stresses = []

    E = data["material"]["E"]
    I_base = data["section"]["I_base"]
    y_max = data["section"]["y_max"]

    for e, element in enumerate(elements):
        n1 = element["node1"]
        n2 = element["node2"]

        x0 = nodes[n1]
        x1 = nodes[n2]
        le = x1 - x0

        I = I_base * element["I_mult"]
        EI = E * I

        u_element = U[element_dofs[e]]

        xi_values = np.linspace(
            0,
            1,
            n_samples,
            endpoint=(e == len(elements) - 1)
        )

        for xi in xi_values:
            N = sf.hermite_shape_functions(xi, le)
            N2 = sf.hermite_second_derivative(xi, le)
            N3 = sf.hermite_third_derivative(xi, le)

            v = N @ u_element
            M = EI * (N2 @ u_element)
            V = EI * (N3 @ u_element)

            sigma = M * y_max / I

            xs.append(x0 + xi * le)
            vs.append(v)
            shears.append(V)
            moments.append(M)
            stresses.append(sigma)

    return (
        np.asarray(xs),
        np.asarray(vs),
        np.asarray(shears),
        np.asarray(moments),
        np.asarray(stresses)
    )


def plot_results(
    xs,
    vs,
    shears,
    moments,
    stresses,
    output_path="beam_results.png"
):
    fig, axs = plt.subplots(
        4,
        1,
        figsize=(9, 12),
        sharex=True,
        layout="constrained"
    )

    plots = [
        (vs * 1000, "Deflection (mm)"),
        (shears / 1000, "Shear force (kN)"),
        (moments / 1000, "Moment (kN m)"),
        (stresses / 1e6, "Stress (MPa)")
    ]

    for ax, (values, label) in zip(axs, plots):
        ax.plot(xs, values, linewidth=2)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)

    axs[-1].set_xlabel("x (m)")
    fig.suptitle("Euler-Bernoulli Beam Analysis", weight="bold")
    fig.savefig(output_path, dpi=200)
    plt.close(fig)