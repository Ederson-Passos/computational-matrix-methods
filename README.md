# MAP0201 — Computational Matrix Methods

**Interactive Academic Portfolio:** [https://ederson-passos.github.io/computational-matrix-methods/](https://ederson-passos.github.io/computational-matrix-methods/)

Graduate coursework and computational experiments in Numerical Linear Algebra developed for **MAP0201 — Computational Matrix Methods** at the **Graduate Program in Applied Mathematics (PPGMAP)**, **Federal University of Rio Grande do Sul (UFRGS)**.

* **Author:** Éderson Passos Silva
* **Registration:** 00318375

---

## Course Units Covered

| Unit | Topic | Primary Computational Artifacts |
| :--- | :--- | :--- |
| **Unit 1** | Matrix Analysis & SVD | Induced/Frobenius norms, full SVD reconstruction, low-rank approximation of a $200\times 200$ mathematical image (`experiments/unit_01_matrix_analysis/`) |
| **Unit 2** | Direct Methods | Manual Cholesky factorization $A=LL^T$, SPD conditioning audit, 1D steady-state heat conduction & PDE-discretization consistency analysis (`experiments/unit_02_direct_methods/`) |
| **Unit 3** | Orthogonalization & Least Squares | QR factorization via orthogonal transformations for an overdetermined $5\times 4$ system and quadratic polynomial regression (`experiments/unit_03_orthogonalization/`) |
| **Unit 4** | Eigenvalue Problems | Upper Hessenberg reduction, QR iterations with Givens rotations & deflation (Real Schur form), non-normality sensitivity, and Power Method (`experiments/unit_04_eigenvalue_problems/`) |
| **Unit 5** | Iterative Methods & Krylov Subspaces | Jacobi, Gauss–Seidel, and SOR ($\omega \in [0.2, 1.8]$), spectral radius convergence/divergence analysis, and Krylov/Conjugate Gradient monograph (`experiments/unit_05_iterative_methods/`) |

---

## Repository Structure

```text
computational-matrix-methods/
├── docs/                                    # Static Academic Portfolio (GitHub Pages: main → /docs)
│   ├── index.html                           # Seven-tab interactive academic portfolio
│   ├── .nojekyll                            # Disables Jekyll build on GitHub Pages
│   └── assets/
│       ├── css/style.css                    # Tufte / LaTeX editorial stylesheet
│       ├── js/                              # Vanilla ES modules (app, navigation, interactions)
│       └── images/                          # Curated copies of experimental figures
├── experiments/
│   ├── unit_01_matrix_analysis/             # CW1: Matrix norms, SVD, LaTeX report & notebook
│   ├── unit_02_direct_methods/              # CW2: Cholesky, heat conduction audit, scripts & report
│   ├── unit_03_orthogonalization/           # CW3: QR least-squares solvers, tests & report
│   ├── unit_04_eigenvalue_problems/         # CW4: Real Schur, Power Method, validation & slides
│   └── unit_05_iterative_methods/           # CW5: Jacobi/GS/SOR, Krylov summary & original slides
├── src/matrix_methods/                      # Core reusable numerical linear algebra package
├── tests/                                   # Automated unit tests
├── pyproject.toml
└── requirements.txt