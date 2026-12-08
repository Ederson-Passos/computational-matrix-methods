from __future__ import annotations

import numpy as np
from IPython.display import Latex, display
import matplotlib.pyplot as plt


def _radial_log_map(
    radii: np.ndarray,
    r_min: float,
    r_max: float,
) -> np.ndarray:
    """
    Mapeia distâncias radiais reais r >= 0 para coordenadas radiais visuais
    em [0, 1] usando escala logarítmica ancorada em r_min e r_max.
    """
    r_arr = np.asarray(radii, dtype=np.float64)
    clipped = np.maximum(r_arr, r_min)
    log_min = np.log10(r_min)
    log_max = np.log10(max(r_max, r_min * 10.0))
    scaled = (np.log10(clipped) - log_min) / (log_max - log_min)
    return np.clip(scaled, 0.0, 1.05)


def _extract_trajectory_log_target(
    history: list,
    x0: np.ndarray,
    x_target: np.ndarray,
    r_min: float,
    r_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calcula coordenadas cartesianas (u, v) no alvo usando raio visual em escala
    logarítmica da distância ||x^(k) - x_target||_2 e ângulo no plano das duas
    primeiras componentes da diferença. Retorna também os raios reais.
    """
    pts = [np.asarray(x0, dtype=np.float64).ravel()]
    for item in history:
        pts.append(np.asarray(item[1], dtype=np.float64).ravel())

    traj = np.vstack(pts)
    target = np.asarray(x_target, dtype=np.float64).ravel()
    diffs = traj - target

    real_radii = np.linalg.norm(diffs, axis=1)
    vis_radii = _radial_log_map(real_radii, r_min=r_min, r_max=r_max)
    angles = np.arctan2(diffs[:, 1], diffs[:, 0])

    u = vis_radii * np.cos(angles)
    v = vis_radii * np.sin(angles)
    return u, v, real_radii


def _fmt_sci(val: float, sig_digits: int = 5) -> str:
    """Formata um escalar em notação científica LaTeX."""
    if val == 0.0:
        return "0.00000 \\times 10^{0}"
    exp = int(np.floor(np.log10(abs(val))))
    mantissa = val / (10.0 ** exp)
    return f"{mantissa:.{sig_digits}f} \\times 10^{{{exp}}}"


def _fmt_fixed(val: float, decimals: int = 8) -> str:
    """Formata número decimal evitando -0.0."""
    if abs(val) < 10 ** (-decimals - 2):
        val = 0.0
    return f"{val:.{decimals}f}"


def display_target_comparison(
    x_jacobi: np.ndarray,
    hist_jacobi: list,
    stop_jacobi: bool,
    x_gs: np.ndarray,
    hist_gs: list,
    stop_gs: bool,
    x0: np.ndarray,
    *,
    x_reference: np.ndarray | None = None,
    r_min: float = 1e-5,
    vec_decimals: int = 8,
    err_sig_digits: int = 5,
    figsize: tuple[float, float] = (6.5, 6.5),
    save_path: str | None = None,
) -> None:
    """
    Exibe:
    1) Gráfico minimalista estilo Edward Tufte em formato de alvo com escala
       radial logarítmica para ampliar a visualização das iterações próximas ao alvo.
    2) Tabela comparativa em LaTeX sem grades verticais, incluindo as diferenças
       entre x_jacobi e x_gs (por componente e em normas L_inf e L_2).
    """
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.6,
    })

    x_j = np.asarray(x_jacobi, dtype=np.float64).ravel()
    x_g = np.asarray(x_gs, dtype=np.float64).ravel()

    target = (
        0.5 * (x_j + x_g)
        if x_reference is None
        else np.asarray(x_reference, dtype=np.float64).ravel()
    )

    all_pts = [np.asarray(x0, dtype=np.float64).ravel() - target]
    for item in hist_jacobi:
        all_pts.append(np.asarray(item[1], dtype=np.float64).ravel() - target)
    for item in hist_gs:
        all_pts.append(np.asarray(item[1], dtype=np.float64).ravel() - target)
    max_real_r = max(
        float(np.max(np.linalg.norm(np.vstack(all_pts), axis=1))),
        r_min * 100.0,
    )

    exp_min = int(np.floor(np.log10(r_min)))
    exp_max = int(np.ceil(np.log10(max_real_r)))
    r_max_ring = 10.0 ** exp_max
    r_min_ring = 10.0 ** exp_min

    uj, vj, _ = _extract_trajectory_log_target(
        hist_jacobi, x0, target, r_min=r_min_ring, r_max=r_max_ring
    )
    ug, vg, _ = _extract_trajectory_log_target(
        hist_gs, x0, target, r_min=r_min_ring, r_max=r_max_ring
    )

    bound = 1.15
    fig, ax = plt.subplots(figsize=figsize, facecolor="white")
    ax.set_facecolor("white")

    # Anéis concêntricos por década real de distância ao alvo
    decades = list(range(exp_min, exp_max + 1))
    theta = np.linspace(0.0, 2.0 * np.pi, 400)

    for exp_val in decades:
        real_r = 10.0 ** exp_val
        vis_r = float(
            _radial_log_map(
                np.array([real_r]), r_min=r_min_ring, r_max=r_max_ring
            )[0]
        )
        ax.plot(
            vis_r * np.cos(theta),
            vis_r * np.sin(theta),
            color="#CCCCCC",
            linestyle=":",
            linewidth=0.75,
            zorder=1,
        )
        ang_lbl = np.deg2rad(35.0)
        ax.text(
            vis_r * np.cos(ang_lbl),
            vis_r * np.sin(ang_lbl),
            rf"$10^{{{exp_val}}}$",
            fontsize=7.5,
            color="#666666",
            ha="left",
            va="bottom",
            zorder=2,
        )

    # Eixos discretos
    ax.axhline(0.0, color="#E4E4E4", linewidth=0.6, zorder=1)
    ax.axvline(0.0, color="#E4E4E4", linewidth=0.6, zorder=1)

    # Centro do alvo + rótulo afastado para não cobrir as iterações finais
    ax.scatter([0.0], [0.0], s=32, color="#000000", marker="+", linewidths=1.1, zorder=5)
    ax.annotate(
        "Alvo",
        xy=(0.0, 0.0),
        xytext=(16, -15),
        textcoords="offset points",
        fontsize=8.0,
        color="#222222",
        arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6),
        zorder=6,
    )

    # Trajetória de Jacobi com deslocamento alternado de rótulos
    ax.plot(
        uj,
        vj,
        color="#555555",
        linestyle="--",
        linewidth=1.0,
        zorder=3,
        label=f"Jacobi ({len(hist_jacobi)} it.)",
    )
    ax.scatter(
        uj[1:-1],
        vj[1:-1],
        s=22,
        facecolors="white",
        edgecolors="#555555",
        linewidths=0.85,
        zorder=4,
    )
    ax.scatter(
        [uj[-1]],
        [vj[-1]],
        s=36,
        facecolors="#555555",
        edgecolors="#000000",
        linewidths=0.85,
        marker="o",
        zorder=5,
    )
    jacobi_offsets = [(6, 4), (6, -9), (-11, 5), (6, -8)]
    for k in range(1, len(uj)):
        ox, oy = jacobi_offsets[(k - 1) % len(jacobi_offsets)]
        ax.annotate(
            f"{k}",
            (uj[k], vj[k]),
            textcoords="offset points",
            xytext=(ox, oy),
            fontsize=7.0,
            color="#555555",
            zorder=6,
        )

    # Trajetória de Gauss-Seidel com deslocamento alternado de rótulos
    ax.plot(
        ug,
        vg,
        color="#000000",
        linestyle="-",
        linewidth=1.15,
        zorder=4,
        label=f"Gauss-Seidel ({len(hist_gs)} it.)",
    )
    ax.scatter(
        ug[1:-1],
        vg[1:-1],
        s=24,
        facecolors="white",
        edgecolors="#000000",
        linewidths=0.95,
        zorder=5,
    )
    ax.scatter(
        [ug[-1]],
        [vg[-1]],
        s=42,
        facecolors="#000000",
        edgecolors="#000000",
        linewidths=0.95,
        marker="s",
        zorder=6,
    )
    gs_offsets = [(6, -8), (6, 4), (-12, 5), (-12, -8), (-11, -9), (-12, 6)]
    for k in range(1, len(ug)):
        ox, oy = gs_offsets[(k - 1) % len(gs_offsets)]
        ax.annotate(
            f"{k}",
            (ug[k], vg[k]),
            textcoords="offset points",
            xytext=(ox, oy),
            fontsize=7.0,
            color="#000000",
            zorder=6,
        )

    # Ponto inicial x^(0)
    ax.scatter(
        [uj[0]],
        [vj[0]],
        s=30,
        facecolors="white",
        edgecolors="#000000",
        linewidths=1.0,
        marker="^",
        zorder=6,
        label=r"Início $\mathbf{x}^{(0)}$",
    )

    ax.set_xlim(-bound, bound)
    ax.set_ylim(-bound, bound)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel(
        r"Escala log-radial ($\tilde{r}_k \cos\theta_k$), anéis em $\|\mathbf{x} - \mathbf{x}_{\mathrm{alvo}}\|_2$",
        fontsize=8.8,
        color="#111111",
    )
    ax.set_ylabel(
        r"Escala log-radial ($\tilde{r}_k \sin\theta_k$)",
        fontsize=8.8,
        color="#111111",
    )
    ax.set_title(
        "Aproximação ao alvo em escala logarítmica — Jacobi vs. Gauss-Seidel",
        fontsize=10.2,
        color="#000000",
        pad=12,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=8, colors="#333333")
    ax.legend(loc="upper right", frameon=False, fontsize=8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()

    # Tabela comparativa em LaTeX com diferença entre x_jacobi e x_gs
    err_j = float(hist_jacobi[-1][2])
    err_g = float(hist_gs[-1][2])
    diff_vec = np.abs(x_j - x_g)
    diff_linf = float(np.max(diff_vec))
    diff_l2 = float(np.linalg.norm(x_j - x_g, ord=2))

    comp_rows = [
        f"\\text{{Critério de parada}} & \\text{{{stop_jacobi}}} & \\text{{{stop_gs}}} & \\text{{—}} \\\\",
        f"\\text{{Número de iterações}} & {len(hist_jacobi)} & {len(hist_gs)} & {abs(len(hist_jacobi) - len(hist_gs))} \\\\",
        f"\\text{{Erro última iteração}} & {_fmt_sci(err_j, err_sig_digits)} & {_fmt_sci(err_g, err_sig_digits)} & \\text{{—}} \\\\",
    ]

    for idx in range(len(x_j)):
        comp_rows.append(
            f"x_{{{idx + 1}}} & "
            f"{_fmt_fixed(float(x_j[idx]), vec_decimals)} & "
            f"{_fmt_fixed(float(x_g[idx]), vec_decimals)} & "
            f"{_fmt_sci(float(diff_vec[idx]), err_sig_digits)} \\\\"
        )

    comp_rows.append(
        f"\\|\\mathbf{{x}}_{{\\mathrm{{J}}}} - \\mathbf{{x}}_{{\\mathrm{{GS}}}}\\|_\\infty & "
        f"\\text{{—}} & "
        f"\\text{{Norma }}\\|\\Delta\\|_\\infty & "
        f"{_fmt_sci(diff_linf, err_sig_digits)} \\\\"
    )
    comp_rows.append(
        f"\\|\\mathbf{{x}}_{{\\mathrm{{J}}}} - \\mathbf{{x}}_{{\\mathrm{{GS}}}}\\|_2 & "
        f"\\text{{—}} & "
        f"\\text{{Norma }}\\|\\Delta\\|_2 & "
        f"{_fmt_sci(diff_l2, err_sig_digits)} \\\\"
    )

    table_tex = (
        "$$\n"
        "\\begin{array}{lrrr}\n"
        "\\hline\n"
        "\\text{Grandeza} & \\text{Jacobi} & \\text{Gauss-Seidel} & |\\Delta| \\text{ / Norma} \\\\\n"
        "\\hline\n"
        + "\n".join(comp_rows)
        + "\n\\hline\n"
        "\\end{array}\n"
        "$$"
    )
    display(Latex(table_tex))