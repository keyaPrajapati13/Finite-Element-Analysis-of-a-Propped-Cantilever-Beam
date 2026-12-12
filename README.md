# Finite Element Analysis of a Propped Cantilever Beam

**Course:** ME3180 Finite Element Method  
**Group:** 12  
**Language and libraries:** Python, NumPy, Matplotlib

A modular Euler-Bernoulli beam finite element solver applied to a propped cantilever with an overhang. It calculates deflection, shear force, bending moment, bending stress, and support reactions, and compares h- and p-refinement convergence.

## Project layout

- `code/` — Python modules for shape functions, elements, assembly, solving, postprocessing, and convergence.
- `input/` — beam model and analysis parameters in `input_data.json`.
- `output/` — generated response and convergence plots.
- `report/` — full project report with derivations.
- `README.md` — project overview and run instructions.

## Beam model

- Fixed at \(x=0\), roller support at \(x=12\,\mathrm{m}\), with a 6 m overhang to the free tip at \(x=18\,\mathrm{m}\).
- A downward 12 kN/m distributed load acts over the first 12 m; a downward 120 kN point load acts at the tip.
- The second moment of area is \(I=8.0\times10^{-4}\,\mathrm{m^4}\) over the first span and \(2I\) over the overhang.
- Young's modulus is 210 GPa. The assumed extreme-fibre distance for stress recovery is 0.1815 m.
- The baseline mesh contains 120 elements over the first span and 60 over the overhang. The input format also supports internal hinges.

## Numerical method

The program uses cubic Hermite beam elements for the Euler-Bernoulli beam equation. It assembles element stiffness matrices into a global system, integrates distributed loads with 8-point Gauss-Legendre quadrature, maps point forces to equivalent nodal loads, applies support constraints, solves for the free degrees of freedom, and recovers reactions from \(R=KU-F\).

The postprocessor recovers displacement, shear, moment, and bending-stress profiles. The convergence study compares h-refinement with a global polynomial Rayleigh-Ritz p-version solver.

## Run

Install Python, NumPy, and Matplotlib. From the project root run:

```bash
python code/main.py
```

The script reads `input/input_data.json` and writes `output/beam_results.png` and `output/group12_convergence.png`.

## Baseline results

| Quantity | Result |
| --- | ---: |
| Maximum downward deflection | 87.43 mm at the overhang tip |
| Maximum shear magnitude | 143.4 kN, just left of the roller |
| Maximum bending moment magnitude | 720 kN·m at the roller |
| Maximum bending stress magnitude | 163.0 MPa at the roller, on the I side |
| Fixed support vertical reaction | Approximately 0 kN |
| Fixed support moment reaction | −144 kN·m |
| Roller vertical reaction | 264 kN |

The vertical reactions balance the total applied load of 264 kN. The 384-element h-FEM reference deflection is 87.428571 mm. The report finds h-refinement essentially converged at 3 elements for this piecewise-prismatic model. The global polynomial Ritz result progresses from 40.8 mm at degree 3 toward the reference and is not fully converged at degree 15.

## Modules

| Module | Responsibility |
| --- | --- |
| `main.py` | Reads model data and runs analysis and plots. |
| `assembly.py` | Mesh and DOF mapping, load integration, and global assembly. |
| `element_matrices.py` | Element stiffness and equivalent load vectors. |
| `shape_functions.py` | Cubic Hermite shape functions and derivatives. |
| `solver.py` | Boundary conditions, linear solve, and reaction recovery. |
| `post_process.py` | Response profiles and result plots. |
| `convergence.py` | h-refinement and p-version Ritz study. |

## Group contributions

| Member | Roll number | Contribution |
| --- | --- | --- |
| Nityam Shah | ME24BTECH11053 | Convergence study |
| Namra Patel | ME24BTECH11047 | Shape functions and element matrices |
| Shaurya Khandelwal | ME24BTECH11054 | Mesh generation and DOF mapping |
| Pavankumar Dalve | ME24BTECH11019 | Load handling and global assembly |
| Keya Prajapati | CO24BTECH11012 | Solver and postprocessing |

The assumed cross-section extreme-fibre distance affects stress recovery only; it does not affect deflection, shear, or moment.