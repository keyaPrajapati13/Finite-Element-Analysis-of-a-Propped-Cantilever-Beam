import json
from pathlib import Path

import numpy as np

import assembly
import solver
import post_process
import convergence


def main():
    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / "input" / "input_data.json"
    output_dir = project_root / "output"

    with input_path.open(encoding="utf-8") as file:
        data = json.load(file)

    nodes, elements = assembly.generate_mesh(data)

    K, F, element_dofs, node_dofs = assembly.build_global_system(
        nodes, elements, data
    )

    Kff, Ff, free_dofs, constrained_dofs = solver.apply_bcs_and_hinges(
        K, F, nodes, data["boundary_conditions"], node_dofs
    )

    U = solver.solve(Kff, Ff, len(F), free_dofs)

    xs, vs, shears, moments, stresses = post_process.calculate_profiles(
        nodes, elements, U, data, element_dofs
    )

    reactions = solver.reactions(K, F, U)
    max_deflection_index = np.argmin(vs)

    print(
        f"Maximum downward deflection: "
        f"{-vs[max_deflection_index] * 1000:.6f} mm "
        f"at x = {xs[max_deflection_index]:.6f} m"
    )
    print(f"Maximum shear magnitude: {np.max(np.abs(shears)) / 1000:.6f} kN")
    print(f"Maximum moment magnitude: {np.max(np.abs(moments)) / 1000:.6f} kN m")
    print(f"Maximum stress magnitude: {np.max(np.abs(stresses)) / 1e6:.6f} MPa")
    print("Constrained reactions:", reactions[constrained_dofs])

    post_process.plot_results(
        xs, vs, shears, moments, stresses, output_dir / "beam_results.png"
    )
    convergence.run_convergence_study(
        data, output_dir / "group12_convergence.png"
    )


if __name__ == "__main__":
    main()