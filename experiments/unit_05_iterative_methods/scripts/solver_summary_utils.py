from __future__ import annotations

import re
import numpy as np
from IPython.display import Latex, Math, display


def _fmt_fixed(val: float, decimals: int) -> str:
    """Formata um número em notação decimal fixa evitando -0.0."""
    if abs(val) < 10 ** (-decimals - 2):
        val = 0.0
    return f"{val:.{decimals}f}"


def _fmt_sci(val: float, sig_digits: int = 5) -> str:
    """Formata um escalar pequeno ou de erro em notação científica LaTeX."""
    if val == 0.0:
        return "0.00000 \\times 10^{0}"
    exp = int(np.floor(np.log10(abs(val))))
    mantissa = val / (10.0 ** exp)
    return f"{mantissa:.{sig_digits}f} \\times 10^{{{exp}}}"


def _column_vector_tex(vec: np.ndarray, decimals: int) -> str:
    """Converte um vetor 1D em vetor coluna bmatrix com alinhamento à direita."""
    v = np.asarray(vec, dtype=np.float64).reshape(-1, 1)
    rows = [_fmt_fixed(float(v[i, 0]), decimals) for i in range(v.shape[0])]
    body = " \\\\\n".join(rows)
    return (
        "\\left[\\begin{array}{r}\n"
        f"{body}\n"
        "\\end{array}\\right]"
    )


def _normalize_caption_math(caption: str) -> str:
    """
    Garante que comandos matemáticos como \\mathbf{...} não fiquem dentro de
    \\text{...} e converte trechos entre $...$ para expressão matemática limpa.
    """
    # Se o utilizador passar \\text{... \\mathbf{...} ...}, fecha e reabre o \\text
    def _split_text_math(match: re.Match) -> str:
        inner = match.group(1)
        tokens = re.split(r"(\\mathbf\{[^{}]*\})", inner)
        rebuilt: list[str] = []
        for tok in tokens:
            if not tok:
                continue
            if tok.startswith(r"\mathbf{"):
                rebuilt.append(tok)
            else:
                rebuilt.append(f"\\text{{{tok}}}")
        return "\\,".join(rebuilt)

    cleaned = re.sub(r"\\text\{([^{}]*\\mathbf\{[^{}]*\}[^{}]*)\}", _split_text_math, caption)

    if "$" in cleaned:
        parts = re.split(r"\$(.+?)\$", cleaned.strip())
        chunks: list[str] = []
        for idx, part in enumerate(parts):
            if not part:
                continue
            if idx % 2 == 0:
                chunks.append(f"\\text{{{part.replace('--', '–')}}}")
            else:
                chunks.append(part.strip())
        return "\\,".join(chunks)

    return cleaned.replace("--", "–")


def display_iterative_summary(
    x: np.ndarray,
    history: list,
    stopped_by_criterion: bool,
    *,
    method_label: str = "Jacobi",
    solution_symbol: str = r"\mathbf{x}",
    error_symbol: str = r"E_k",
    vec_decimals: int = 8,
    err_sig_digits: int = 5,
    table_vector_gap: str = "2.2em",
    caption: str | None = None,
) -> None:
    """
    Exibe de forma minimalista em LaTeX o resumo da execução de um método iterativo.
    """
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    num_iters = len(history)

    if num_iters == 0:
        raise ValueError("O histórico de iterações está vazio; nenhuma iteração foi registrada.")

    last_entry = history[-1]
    last_error = float(last_entry[2])

    status_tex = r"\text{True}" if stopped_by_criterion else r"\text{False}"
    x_tex = _column_vector_tex(x_arr, vec_decimals)
    err_tex = _fmt_sci(last_error, err_sig_digits)

    table_tex = (
        "\\begin{array}{lr}\n"
        "\\hline\n"
        "\\text{Grandeza} & \\text{Valor} \\\\\n"
        "\\hline\n"
        f"\\text{{Critério de parada}} & {status_tex} \\\\\n"
        f"\\text{{Número de iterações}} & {num_iters} \\\\\n"
        f"\\text{{Erro da última iteração }}\\, ({error_symbol}) & {err_tex} \\\\\n"
        "\\hline\n"
        "\\end{array}"
    )

    full_tex = (
        "$$\n"
        "\\begin{array}{c}\n"
        f"\\text{{Resumo da execução — {method_label}}} \\\\[1.0em]\n"
        f"{table_tex} \\\\[{table_vector_gap}]\n"
        f"{solution_symbol}_{{\\mathrm{{{method_label}}}}} \\approx {x_tex}\n"
        "\\end{array}\n"
        "$$"
    )

    display(Latex(full_tex))

    if caption:
        cap_tex = _normalize_caption_math(caption)
        display(Math(r"\scriptstyle " + cap_tex))


def display_construction_residuals(
    residual_rj: np.ndarray,
    residual_rgs: np.ndarray,
    *,
    err_sig_digits: int = 5,
    caption: str | None = None,
) -> None:
    """
    Exibe de forma minimalista em LaTeX o maior erro absoluto das matrizes
    residuais de construção de R_J e R_GS.
    """
    res_rj = np.asarray(residual_rj, dtype=np.float64)
    res_rgs = np.asarray(residual_rgs, dtype=np.float64)

    if res_rj.ndim != 2 or res_rj.shape[0] != res_rj.shape[1]:
        raise ValueError(f"Esperada matriz quadrada para residual_rj; recebido {res_rj.shape}.")
    if res_rgs.ndim != 2 or res_rgs.shape[0] != res_rgs.shape[1]:
        raise ValueError(f"Esperada matriz quadrada para residual_rgs; recebido {res_rgs.shape}.")

    max_err_rj = float(np.max(np.abs(res_rj)))
    max_err_rgs = float(np.max(np.abs(res_rgs)))

    rj_tex = _fmt_sci(max_err_rj, err_sig_digits)
    rgs_tex = _fmt_sci(max_err_rgs, err_sig_digits)

    table_tex = (
        "\\begin{array}{llr}\n"
        "\\hline\n"
        "\\text{Matriz} & \\text{Identidade verificada} & \\max_{i,j} |r_{ij}| \\\\\n"
        "\\hline\n"
        f"\\mathbf{{R}}_J & \\mathbf{{D}}\\mathbf{{R}}_J + (\\mathbf{{L}} + \\mathbf{{U}}) = \\mathbf{{0}} & {rj_tex} \\\\\n"
        f"\\mathbf{{R}}_{{\\mathrm{{GS}}}} & (\\mathbf{{D}} + \\mathbf{{L}})\\mathbf{{R}}_{{\\mathrm{{GS}}}} + \\mathbf{{U}} = \\mathbf{{0}} & {rgs_tex} \\\\\n"
        "\\hline\n"
        "\\end{array}"
    )

    full_tex = (
        "$$\n"
        "\\begin{array}{c}\n"
        "\\text{Verificação numérica da construção das matrizes de iteração} \\\\[1.0em]\n"
        f"{table_tex}\n"
        "\\end{array}\n"
        "$$"
    )

    display(Latex(full_tex))

    if caption:
        cap_tex = _normalize_caption_math(caption)
        display(Math(r"\scriptstyle " + cap_tex))

def _fmt_complex_or_real(
    val: complex,
    decimals: int = 8,
    zero_tol: float = 1e-13,
) -> str:
    """
    Formata um autovalor real ou complexo em LaTeX, suprimindo partes
    imaginárias ou reais residuais abaixo de zero_tol (ruído de ponto flutuante).
    """
    cval = complex(val)
    re = 0.0 if abs(cval.real) < zero_tol else cval.real
    im = 0.0 if abs(cval.imag) < zero_tol else cval.imag

    re_str = f"{re:.{decimals}f}"
    if im == 0.0:
        return re_str

    sign = "+" if im >= 0.0 else "-"
    im_str = f"{abs(im):.{decimals}f}"
    return f"{re_str} {sign} {im_str}i"


def display_spectral_summary(
    eigenvalues_j: np.ndarray,
    iterations_j: int,
    rho_j: float,
    eigenvalues_gs: np.ndarray,
    iterations_gs: int,
    rho_gs: float,
    *,
    eig_decimals: int = 8,
    rho_decimals: int = 12,
    zero_tol: float = 1e-13,
    caption: str | None = None,
) -> None:
    """
    Exibe de forma minimalista em LaTeX os autovalores, raios espectrais e
    iterações do algoritmo QR para Jacobi e Gauss-Seidel.
    """
    eigs_j = np.asarray(eigenvalues_j, dtype=np.complex128).ravel()
    eigs_gs = np.asarray(eigenvalues_gs, dtype=np.complex128).ravel()
    n_eig = max(len(eigs_j), len(eigs_gs))

    eig_rows: list[str] = []
    for idx in range(n_eig):
        ej_tex = _fmt_complex_or_real(eigs_j[idx], decimals=eig_decimals, zero_tol=zero_tol) if idx < len(eigs_j) else r"\text{—}"
        eg_tex = _fmt_complex_or_real(eigs_gs[idx], decimals=eig_decimals, zero_tol=zero_tol) if idx < len(eigs_gs) else r"\text{—}"
        eig_rows.append(f"\\lambda_{{{idx + 1}}} & {ej_tex} & {eg_tex} \\\\")

    summary_rows = [
        f"\\text{{Raio espectral }}\\, \\rho(\\mathbf{{R}}) & {float(rho_j):.{rho_decimals}f} & {float(rho_gs):.{rho_decimals}f} \\\\",
        f"\\text{{Iterações QR}} & {int(iterations_j)} & {int(iterations_gs)} \\\\",
    ]

    table_tex = (
        "\\begin{array}{lrr}\n"
        "\\hline\n"
        "\\text{Grandeza} & \\mathbf{R}_J & \\mathbf{R}_{\\mathrm{GS}} \\\\\n"
        "\\hline\n"
        + "\n".join(eig_rows)
        + "\n\\hline\n"
        + "\n".join(summary_rows)
        + "\n\\hline\n"
        "\\end{array}"
    )

    full_tex = (
        "$$\n"
        "\\begin{array}{c}\n"
        "\\text{Análise espectral via algoritmo QR com deslocamento} \\\\[1.0em]\n"
        f"{table_tex}\n"
        "\\end{array}\n"
        "$$"
    )

    display(Latex(full_tex))

    if caption:
        cap_tex = _normalize_caption_math(caption)
        display(Math(r"\scriptstyle " + cap_tex))

def display_iteration_history(
    history: list,
    method_label: str = "Jacobi",
    *,
    x_symbol: str = "x",
    error_symbol: str = r"\|\mathbf{x}^{(k)} - \mathbf{x}^{(k-1)}\|_\infty",
    vec_decimals: int = 8,
    err_sig_digits: int = 5,
    caption: str | None = None,
) -> None:
    """
    Exibe de forma minimalista em LaTeX o histórico completo das iterações
    (k, componentes de x^(k) e erro associado) sem grades verticais.
    """
    if not history:
        raise ValueError("O histórico de iterações está vazio; nenhuma iteração foi registrada.")

    first_vec = np.asarray(history[0][1], dtype=np.float64).ravel()
    n_dim = len(first_vec)

    # Colunas: Iteração (c), x_1 ... x_n (r...), Erro (r)
    col_spec = "c" + ("r" * n_dim) + "r"
    x_headers = " & ".join(f"{x_symbol}_{{{j + 1}}}" for j in range(n_dim))
    header_row = f"\\text{{Iteração}} & {x_headers} & {error_symbol} \\\\"

    body_rows: list[str] = []
    for k, x_vec, err_val in history:
        x_arr = np.asarray(x_vec, dtype=np.float64).ravel()
        if len(x_arr) != n_dim:
            raise ValueError(
                f"Dimensão inconsistente no histórico na iteração {k}: esperado {n_dim}, obtido {len(x_arr)}."
            )
        vals_tex = " & ".join(_fmt_fixed(float(val), vec_decimals) for val in x_arr)
        err_tex = _fmt_sci(float(err_val), err_sig_digits)
        body_rows.append(f"{int(k)} & {vals_tex} & {err_tex} \\\\")

    table_tex = (
        f"\\begin{{array}}{{{col_spec}}}\n"
        "\\hline\n"
        f"{header_row}\n"
        "\\hline\n"
        + "\n".join(body_rows)
        + "\n\\hline\n"
        "\\end{array}"
    )

    full_tex = (
        "$$\n"
        "\\begin{array}{c}\n"
        f"\\text{{Histórico de convergência — {method_label}}} \\\\[1.0em]\n"
        f"{table_tex}\n"
        "\\end{array}\n"
        "$$"
    )

    display(Latex(full_tex))

    if caption:
        cap_tex = _normalize_caption_math(caption)
        display(Math(r"\scriptstyle " + cap_tex))

def display_method_comparison(
    rows_data: list[tuple[str, int, np.ndarray, float]],
    *,
    x_symbol: str = "x",
    rho_symbol: str = r"\rho(\mathbf{R})",
    vec_decimals: int = 8,
    rho_decimals: int = 8,
    caption: str | None = None,
) -> None:
    """
    Exibe de forma minimalista em LaTeX a tabela comparativa consolidada entre
    métodos iterativos: método, número de iterações, componentes de x e raio espectral.
    Cada item de rows_data deve ser (method_label, iterations, x_vec, rho).
    """
    if not rows_data:
        raise ValueError("A lista rows_data está vazia; nenhum método foi fornecido para comparação.")

    first_vec = np.asarray(rows_data[0][2], dtype=np.float64).ravel()
    n_dim = len(first_vec)

    # Colunas: Método (l), Iterações (r), x_1 ... x_n (r...), Raio espectral (r)
    col_spec = "lr" + ("r" * n_dim) + "r"
    x_headers = " & ".join(f"{x_symbol}_{{{j + 1}}}" for j in range(n_dim))
    header_row = f"\\text{{Método}} & \\text{{Iterações}} & {x_headers} & {rho_symbol} \\\\"

    body_rows: list[str] = []
    for method_label, iterations, x_vec, rho_val in rows_data:
        x_arr = np.asarray(x_vec, dtype=np.float64).ravel()
        if len(x_arr) != n_dim:
            raise ValueError(
                f"Dimensão inconsistente para o método '{method_label}': esperado {n_dim}, obtido {len(x_arr)}."
            )
        vals_tex = " & ".join(_fmt_fixed(float(val), vec_decimals) for val in x_arr)
        rho_tex = _fmt_fixed(float(rho_val), rho_decimals)
        body_rows.append(
            f"\\text{{{method_label}}} & {int(iterations)} & {vals_tex} & {rho_tex} \\\\"
        )

    table_tex = (
        f"\\begin{{array}}{{{col_spec}}}\n"
        "\\hline\n"
        f"{header_row}\n"
        "\\hline\n"
        + "\n".join(body_rows)
        + "\n\\hline\n"
        "\\end{array}"
    )

    full_tex = (
        "$$\n"
        "\\begin{array}{c}\n"
        "\\text{Comparação dos métodos iterativos} \\\\[1.0em]\n"
        f"{table_tex}\n"
        "\\end{array}\n"
        "$$"
    )

    display(Latex(full_tex))

    if caption:
        cap_tex = _normalize_caption_math(caption)
        display(Math(r"\scriptstyle " + cap_tex))

import matplotlib.pyplot as plt


def plot_error_convergence(
    hist_jacobi: list,
    hist_gs: list,
    epsilon: float,
    *,
    figsize: tuple[float, float] = (8.5, 4.8),
    save_path: str | None = None,
) -> None:
    """
    Plota a evolução do erro de passo ||x^(k) - x^(k-1)||_inf em escala
    semi-logarítmica em função do número de iterações k, comparando Jacobi e
    Gauss-Seidel em relação à tolerância epsilon com estética minimalista.
    """
    if not hist_jacobi or not hist_gs:
        raise ValueError("Os históricos de Jacobi e Gauss-Seidel devem conter ao menos uma iteração.")

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.7,
    })

    k_j = np.array([int(item[0]) for item in hist_jacobi], dtype=np.int64)
    e_j = np.array([float(item[2]) for item in hist_jacobi], dtype=np.float64)

    k_gs = np.array([int(item[0]) for item in hist_gs], dtype=np.int64)
    e_gs = np.array([float(item[2]) for item in hist_gs], dtype=np.float64)

    fig, ax = plt.subplots(figsize=figsize, facecolor="white")
    ax.set_facecolor("white")

    # Jacobi: linha tracejada discreta, marcadores circulares vazados
    ax.semilogy(
        k_j,
        e_j,
        color="#555555",
        linestyle="--",
        linewidth=1.1,
        marker="o",
        markersize=5.5,
        markerfacecolor="white",
        markeredgewidth=1.0,
        label="Jacobi",
    )

    # Gauss-Seidel: linha contínua principal, marcadores quadrados preenchidos
    ax.semilogy(
        k_gs,
        e_gs,
        color="#111111",
        linestyle="-",
        linewidth=1.25,
        marker="s",
        markersize=5.0,
        markerfacecolor="#111111",
        markeredgewidth=1.0,
        label="Gauss-Seidel",
    )

    # Linha de tolerância epsilon
    ax.axhline(
        float(epsilon),
        color="#777777",
        linestyle=":",
        linewidth=1.0,
        label=rf"Tolerância ($\epsilon = {float(epsilon):.0e}$)",
    )

    max_k = int(max(np.max(k_j), np.max(k_gs)))
    ax.set_xticks(np.arange(1, max_k + 1, 1))

    ax.set_xlabel("Iterações ($k$)", fontsize=9.5, color="#111111")
    ax.set_ylabel(r"$\|\mathbf{x}^{(k)} - \mathbf{x}^{(k-1)}\|_\infty$", fontsize=9.5, color="#111111")
    ax.set_title(
        "Convergência dos métodos iterativos — erro entre iterações consecutivas",
        fontsize=10.5,
        color="#000000",
        pad=12,
    )

    # Estética minimalista: sem bordas superior/direita e sem caixa na legenda
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", which="major", labelsize=8.5, colors="#222222")
    ax.tick_params(axis="y", which="minor", labelsize=7.5, colors="#666666")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()

def plot_residual_convergence(
    A: np.ndarray,
    b: np.ndarray,
    hist_jacobi: list,
    hist_gs: list,
    *,
    figsize: tuple[float, float] = (8.5, 4.8),
    save_path: str | None = None,
) -> None:
    """
    Plota a evolução da norma infinita do resíduo ||b - A x^(k)||_inf em escala
    semi-logarítmica em função do número de iterações k, comparando Jacobi e
    Gauss-Seidel com estética minimalista.
    """
    if not hist_jacobi or not hist_gs:
        raise ValueError("Os históricos de Jacobi e Gauss-Seidel devem conter ao menos uma iteração.")

    A_mat = np.asarray(A, dtype=np.float64)
    b_vec = np.asarray(b, dtype=np.float64).ravel()

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.7,
    })

    k_j = np.array([int(item[0]) for item in hist_jacobi], dtype=np.int64)
    res_j = np.array(
        [float(np.max(np.abs(b_vec - A_mat @ np.asarray(item[1], dtype=np.float64).ravel()))) for item in hist_jacobi],
        dtype=np.float64,
    )

    k_gs = np.array([int(item[0]) for item in hist_gs], dtype=np.int64)
    res_gs = np.array(
        [float(np.max(np.abs(b_vec - A_mat @ np.asarray(item[1], dtype=np.float64).ravel()))) for item in hist_gs],
        dtype=np.float64,
    )

    fig, ax = plt.subplots(figsize=figsize, facecolor="white")
    ax.set_facecolor("white")

    # Jacobi: linha tracejada discreta, marcadores circulares vazados
    ax.semilogy(
        k_j,
        res_j,
        color="#555555",
        linestyle="--",
        linewidth=1.1,
        marker="o",
        markersize=5.5,
        markerfacecolor="white",
        markeredgewidth=1.0,
        label="Jacobi",
    )

    # Gauss-Seidel: linha contínua principal, marcadores quadrados preenchidos
    ax.semilogy(
        k_gs,
        res_gs,
        color="#111111",
        linestyle="-",
        linewidth=1.25,
        marker="s",
        markersize=5.0,
        markerfacecolor="#111111",
        markeredgewidth=1.0,
        label="Gauss-Seidel",
    )

    max_k = int(max(np.max(k_j), np.max(k_gs)))
    ax.set_xticks(np.arange(1, max_k + 1, 1))

    ax.set_xlabel("Iterações ($k$)", fontsize=9.5, color="#111111")
    ax.set_ylabel(r"$\|\mathbf{b} - \mathbf{A}\mathbf{x}^{(k)}\|_\infty$", fontsize=9.5, color="#111111")
    ax.set_title(
        "Evolução do resíduo — norma infinita ao longo das iterações",
        fontsize=10.5,
        color="#000000",
        pad=12,
    )

    # Estética minimalista: sem bordas superior/direita e sem caixa na legenda
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", which="major", labelsize=8.5, colors="#222222")
    ax.tick_params(axis="y", which="minor", labelsize=7.5, colors="#666666")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()