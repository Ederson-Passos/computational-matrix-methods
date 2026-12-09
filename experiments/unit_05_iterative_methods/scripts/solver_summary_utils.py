from __future__ import annotations

import re
import numpy as np
from IPython.display import Latex, Math, display
from dataclasses import dataclass
import matplotlib.pyplot as plt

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

@dataclass(frozen=True)
class ReferenceSolutionAudit:
    """Estrutura imutável que consolida a solução de referência e seus resíduos."""

    x_ref: np.ndarray
    residual_inf: float | None = None
    relative_residual_inf: float | None = None


def _audit_reference_solution(
    x_ref: np.ndarray,
    A: np.ndarray | None = None,
    b: np.ndarray | None = None,
) -> ReferenceSolutionAudit:
    """
    Valida invariantes dimensionais e calcula os resíduos absoluto e relativo
    na norma infinito quando A e b são fornecidos.
    """
    x_arr = np.asarray(x_ref, dtype=np.float64).ravel()
    if x_arr.size == 0:
        raise ValueError("O vetor x_ref não pode ser vazio.")

    if (A is None) ^ (b is None):
        raise ValueError(
            "Forneça ambos A e b para auditar o resíduo, ou omita ambos."
        )

    if A is None and b is None:
        return ReferenceSolutionAudit(x_ref=x_arr)

    A_mat = np.asarray(A, dtype=np.float64)
    b_vec = np.asarray(b, dtype=np.float64).ravel()

    if A_mat.ndim != 2 or A_mat.shape[0] != A_mat.shape[1]:
        raise ValueError(
            f"A matriz A deve ser quadrada; recebido shape {A_mat.shape}."
        )
    if A_mat.shape[0] != x_arr.size or b_vec.size != x_arr.size:
        raise ValueError(
            f"Dimensões incompatíveis: A={A_mat.shape}, b={b_vec.shape}, x_ref={x_arr.shape}."
        )

    residual_vec = b_vec - A_mat @ x_arr
    res_inf = float(np.max(np.abs(residual_vec)))
    b_inf = float(np.max(np.abs(b_vec)))
    rel_res_inf = res_inf / b_inf if b_inf > 0.0 else 0.0

    return ReferenceSolutionAudit(
        x_ref=x_arr,
        residual_inf=res_inf,
        relative_residual_inf=rel_res_inf,
    )


def build_reference_solution_tex(
    audit: ReferenceSolutionAudit,
    *,
    method_label: str = "Fatoração LU com pivoteamento parcial (LAPACK dgesv)",
    solution_symbol: str = r"\mathbf{x}_{\mathrm{ref}}",
    vec_decimals: int = 10,
    err_sig_digits: int = 5,
    table_vector_gap: str = "2.2em",
) -> str:
    """
    Função pura que gera o bloco LaTeX (compatível com KaTeX/MathJax) para a
    solução de referência e, quando presentes, seus resíduos de verificação.
    """
    x_tex = _column_vector_tex(audit.x_ref, vec_decimals)

    rows: list[str] = [
        f"\\text{{Método direto}} & \\text{{{method_label}}} \\\\",
        f"\\text{{Dimensão do sistema}} & {audit.x_ref.size} \\\\",
    ]

    if audit.residual_inf is not None:
        res_tex = _fmt_sci(audit.residual_inf, err_sig_digits)
        rows.append(
            f"\\text{{Resíduo absoluto }}\\, (\\|\\mathbf{{b}} - \\mathbf{{A}}{solution_symbol}\\|_\\infty) & {res_tex} \\\\"
        )

    if audit.relative_residual_inf is not None:
        rel_tex = _fmt_sci(audit.relative_residual_inf, err_sig_digits)
        rows.append(
            f"\\text{{Resíduo relativo }}\\, (\\|\\mathbf{{r}}\\|_\\infty / \\|\\mathbf{{b}}\\|_\\infty) & {rel_tex} \\\\"
        )

    table_tex = (
        "\\begin{array}{lr}\n"
        "\\hline\n"
        "\\text{Grandeza} & \\text{Valor} \\\\\n"
        "\\hline\n"
        + "\n".join(rows)
        + "\n\\hline\n"
        "\\end{array}"
    )

    return (
        "$$\n"
        "\\begin{array}{c}\n"
        "\\text{Solução numérica de referência} \\\\[1.0em]\n"
        f"{table_tex} \\\\[{table_vector_gap}]\n"
        f"{solution_symbol} \\approx {x_tex}\n"
        "\\end{array}\n"
        "$$"
    )


def display_reference_solution(
    x_ref: np.ndarray,
    *,
    A: np.ndarray | None = None,
    b: np.ndarray | None = None,
    method_label: str = "Fatoração LU com pivoteamento parcial (LAPACK dgesv)",
    solution_symbol: str = r"\mathbf{x}_{\mathrm{ref}}",
    vec_decimals: int = 10,
    err_sig_digits: int = 5,
    table_vector_gap: str = "2.2em",
    caption: str | None = None,
) -> None:
    """
    Exibe em LaTeX a solução numérica de referência x_ref no mesmo padrão
    editorial minimalista adotado para os métodos iterativos.
    """
    audit = _audit_reference_solution(x_ref, A=A, b=b)
    full_tex = build_reference_solution_tex(
        audit,
        method_label=method_label,
        solution_symbol=solution_symbol,
        vec_decimals=vec_decimals,
        err_sig_digits=err_sig_digits,
        table_vector_gap=table_vector_gap,
    )

    display(Latex(full_tex))

    if caption:
        cap_tex = _normalize_caption_math(caption)
        display(Math(r"\scriptstyle " + cap_tex))

@dataclass(frozen=True)
class ReferenceComparisonMetrics:
    """Métricas numéricas comparando Jacobi e Gauss-Seidel à solução de referência."""

    iters_jacobi: int
    iters_gs: int
    direct_error_jacobi: float
    direct_error_gs: float
    relative_error_jacobi: float
    relative_error_gs: float
    residual_jacobi: float
    residual_gs: float
    difference_methods: float
    error_reduction_pct: float
    residual_ref: float


def compute_reference_comparison(
    A: np.ndarray,
    b: np.ndarray,
    x_jacobi: np.ndarray,
    hist_jacobi: list,
    x_gs: np.ndarray,
    hist_gs: list,
    x_ref: np.ndarray,
) -> ReferenceComparisonMetrics:
    """
    Calcula os erros diretos e relativos na norma infinito em relação a x_ref,
    os resíduos finais na norma infinito, a diferença entre os métodos, a redução
    percentual do erro direto de Gauss-Seidel e o resíduo da referência.
    """
    A_mat = np.asarray(A, dtype=np.float64)
    b_vec = np.asarray(b, dtype=np.float64).ravel()
    xj = np.asarray(x_jacobi, dtype=np.float64).ravel()
    xg = np.asarray(x_gs, dtype=np.float64).ravel()
    xref = np.asarray(x_ref, dtype=np.float64).ravel()

    n = xref.size
    if n == 0:
        raise ValueError("O vetor de referência x_ref não pode ser vazio.")
    if A_mat.ndim != 2 or A_mat.shape != (n, n):
        raise ValueError(f"Esperada matriz A de forma ({n}, {n}); recebido {A_mat.shape}.")
    if b_vec.size != n or xj.size != n or xg.size != n:
        raise ValueError("Dimensões incompatíveis entre A, b, x_jacobi, x_gs e x_ref.")

    err_j = float(np.linalg.norm(xj - xref, ord=np.inf))
    err_gs = float(np.linalg.norm(xg - xref, ord=np.inf))

    norm_ref = float(np.linalg.norm(xref, ord=np.inf))
    if norm_ref == 0.0:
        raise ValueError("A norma infinito de x_ref é zero; erro relativo indefinido.")

    rel_j = err_j / norm_ref
    rel_gs = err_gs / norm_ref

    res_j = float(np.linalg.norm(b_vec - A_mat @ xj, ord=np.inf))
    res_gs = float(np.linalg.norm(b_vec - A_mat @ xg, ord=np.inf))
    res_ref = float(np.linalg.norm(b_vec - A_mat @ xref, ord=np.inf))

    diff_methods = float(np.linalg.norm(xj - xg, ord=np.inf))

    if err_j == 0.0:
        reduction_pct = 0.0 if err_gs == 0.0 else float("-inf")
    else:
        reduction_pct = 100.0 * (1.0 - err_gs / err_j)

    return ReferenceComparisonMetrics(
        iters_jacobi=len(hist_jacobi),
        iters_gs=len(hist_gs),
        direct_error_jacobi=err_j,
        direct_error_gs=err_gs,
        relative_error_jacobi=rel_j,
        relative_error_gs=rel_gs,
        residual_jacobi=res_j,
        residual_gs=res_gs,
        difference_methods=diff_methods,
        error_reduction_pct=reduction_pct,
        residual_ref=res_ref,
    )


def build_reference_comparison_tex(
    metrics: ReferenceComparisonMetrics,
    *,
    err_sig_digits: int = 5,
    rel_decimals: int = 6,
) -> str:
    """
    Função pura que constrói o bloco LaTeX minimalista da comparação com x_ref
    e das grandezas complementares de auditoria.
    """
    ej_tex = _fmt_sci(metrics.direct_error_jacobi, err_sig_digits)
    egs_tex = _fmt_sci(metrics.direct_error_gs, err_sig_digits)

    rel_j_tex = f"{100.0 * metrics.relative_error_jacobi:.{rel_decimals}f}\\%"
    rel_gs_tex = f"{100.0 * metrics.relative_error_gs:.{rel_decimals}f}\\%"

    rj_tex = _fmt_sci(metrics.residual_jacobi, err_sig_digits)
    rgs_tex = _fmt_sci(metrics.residual_gs, err_sig_digits)

    diff_tex = _fmt_sci(metrics.difference_methods, err_sig_digits)
    red_tex = f"{metrics.error_reduction_pct:.2f}\\%"
    rref_tex = _fmt_sci(metrics.residual_ref, err_sig_digits)

    table_tex = (
        "\\begin{array}{lrr}\n"
        "\\hline\n"
        "\\text{Grandeza} & \\text{Jacobi} & \\text{Gauss-Seidel} \\\\\n"
        "\\hline\n"
        f"\\text{{Número de iterações}} & {metrics.iters_jacobi} & {metrics.iters_gs} \\\\\n"
        f"\\text{{Erro direto }}\\, (\\|\\mathbf{{x}} - \\mathbf{{x}}_{{\\mathrm{{ref}}}}\\|_\\infty) & {ej_tex} & {egs_tex} \\\\\n"
        f"\\text{{Erro relativo (}}\\%\\text{{)}} & {rel_j_tex} & {rel_gs_tex} \\\\\n"
        f"\\text{{Resíduo final }}\\, (\\|\\mathbf{{b}} - \\mathbf{{A}}\\mathbf{{x}}\\|_\\infty) & {rj_tex} & {rgs_tex} \\\\\n"
        "\\hline\n"
        "\\end{array}"
    )

    aux_table_tex = (
        "\\begin{array}{lr}\n"
        "\\hline\n"
        "\\text{Indicador complementar} & \\text{Valor} \\\\\n"
        "\\hline\n"
        f"\\text{{Diferença entre aproximações }}\\, (\\|\\mathbf{{x}}_J - \\mathbf{{x}}_{{\\mathrm{{GS}}}}\\|_\\infty) & {diff_tex} \\\\\n"
        f"\\text{{Redução do erro direto (Gauss-Seidel vs. Jacobi)}} & {red_tex} \\\\\n"
        f"\\text{{Resíduo da referência }}\\, (\\|\\mathbf{{b}} - \\mathbf{{A}}\\mathbf{{x}}_{{\\mathrm{{ref}}}}\\|_\\infty) & {rref_tex} \\\\\n"
        "\\hline\n"
        "\\end{array}"
    )

    return (
        "$$\n"
        "\\begin{array}{c}\n"
        "\\text{Comparação com a solução de referência} \\\\[1.0em]\n"
        f"{table_tex} \\\\[1.8em]\n"
        f"{aux_table_tex}\n"
        "\\end{array}\n"
        "$$"
    )


def display_reference_comparison(
    A: np.ndarray,
    b: np.ndarray,
    x_jacobi: np.ndarray,
    hist_jacobi: list,
    x_gs: np.ndarray,
    hist_gs: list,
    x_ref: np.ndarray,
    *,
    err_sig_digits: int = 5,
    rel_decimals: int = 6,
    caption: str | None = None,
) -> ReferenceComparisonMetrics:
    """
    Calcula e exibe de forma minimalista em LaTeX a comparação das soluções
    iterativas em relação à solução de referência x_ref, retornando as métricas.
    """
    metrics = compute_reference_comparison(
        A=A,
        b=b,
        x_jacobi=x_jacobi,
        hist_jacobi=hist_jacobi,
        x_gs=x_gs,
        hist_gs=hist_gs,
        x_ref=x_ref,
    )
    tex_block = build_reference_comparison_tex(
        metrics,
        err_sig_digits=err_sig_digits,
        rel_decimals=rel_decimals,
    )
    display(Latex(tex_block))

    if caption:
        cap_tex = _normalize_caption_math(caption)
        display(Math(r"\scriptstyle " + cap_tex))

    return metrics

@dataclass(frozen=True)
class DivergenceTrajectory:
    """Representação imutável de uma trajetória divergente em escala log10."""

    omega: float
    iterations: np.ndarray
    log10_errors: np.ndarray
    last_finite_iter: int
    failure_attempt: int
    asymptotic_slope: float
    empirical_rho: float


def extract_divergence_trajectory(
    omega: float,
    result_entry: dict,
    *,
    asymptotic_fraction: float = 0.5,
) -> DivergenceTrajectory:
    """
    Extrai (k, log10(E_k)) do histórico de uma execução SOR divergente e estima
    o coeficiente angular assintótico s_omega = d(log10 E_k)/dk por mínimos
    quadrados sobre a fração final da trajetória.
    """
    history = result_entry.get("history", [])
    if not history:
        raise ValueError(f"O histórico para omega = {omega:.1f} está vazio.")

    raw_k = np.array([int(item[0]) for item in history], dtype=np.int64)
    raw_e = np.array([float(item[2]) for item in history], dtype=np.float64)

    valid_mask = np.isfinite(raw_e) & (raw_e > 0.0)
    if not np.any(valid_mask):
        raise ValueError(
            f"Nenhuma atualização finita e positiva disponível para omega = {omega:.1f}."
        )

    k_valid = raw_k[valid_mask]
    log10_e = np.log10(raw_e[valid_mask])

    last_finite = int(result_entry.get("iterations", k_valid[-1]))
    failure_attempt = last_finite + 1

    # Ajuste linear no regime assintótico (porção final da trajetória)
    start_idx = max(0, int((1.0 - asymptotic_fraction) * len(k_valid)))
    if len(k_valid) - start_idx >= 2:
        slope, _ = np.polyfit(k_valid[start_idx:].astype(np.float64), log10_e[start_idx:], deg=1)
        empirical_rho = float(10.0 ** slope)
    else:
        slope = float("nan")
        empirical_rho = float("nan")

    return DivergenceTrajectory(
        omega=float(omega),
        iterations=k_valid,
        log10_errors=log10_e,
        last_finite_iter=last_finite,
        failure_attempt=failure_attempt,
        asymptotic_slope=float(slope),
        empirical_rho=empirical_rho,
    )


def plot_sor_divergence_trajectory(
    trajectory: DivergenceTrajectory,
    *,
    epsilon: float | None = None,
    figsize: tuple[float, float] = (8.5, 4.6),
    save_path: str | None = None,
) -> None:
    """
    Gera um gráfico individual minimalista da divergência de uma execução SOR,
    exibindo log10(||x^(k+1) - x^(k)||_inf) em função de k até o teto float64.
    """
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.7,
    })

    float64_log10_max = float(np.log10(np.finfo(np.float64).max))

    fig, ax = plt.subplots(figsize=figsize, facecolor="white")
    ax.set_facecolor("white")

    # Curva contínua (sem marcadores densos, que saturariam milhares de pontos)
    ax.plot(
        trajectory.iterations,
        trajectory.log10_errors,
        color="#111111",
        linestyle="-",
        linewidth=1.15,
        label=rf"SOR ($\omega = {trajectory.omega:.1f}$)",
    )

    # Destaque exclusivo na última atualização finita antes do overflow
    last_k = int(trajectory.iterations[-1])
    last_log_e = float(trajectory.log10_errors[-1])
    ax.plot(
        [last_k],
        [last_log_e],
        color="#111111",
        marker="o",
        markersize=5.0,
        markerfacecolor="white",
        markeredgewidth=1.1,
        linestyle="None",
        zorder=4,
    )

    # Teto de representação IEEE 754 float64
    ax.axhline(
        float64_log10_max,
        color="#666666",
        linestyle="--",
        linewidth=0.95,
        label=rf"Limite IEEE 754 float64 ($\log_{{10}} M_{{\max}} \approx {float64_log10_max:.2f}$)",
    )

    # Referência opcional da tolerância epsilon
    if epsilon is not None and epsilon > 0.0:
        log_eps = float(np.log10(epsilon))
        ax.axhline(
            log_eps,
            color="#888888",
            linestyle=":",
            linewidth=0.95,
            label=rf"Tolerância ($\log_{{10}} \epsilon = {log_eps:.0f}$)",
        )

    # Anotação discreta do ponto de falha
    x_offset = -0.26 * last_k
    y_offset = -42.0
    ax.annotate(
        rf"Última finita: $k = {trajectory.last_finite_iter}$"
        "\n"
        rf"Falha na tentativa ${trajectory.failure_attempt}$",
        xy=(last_k, last_log_e),
        xytext=(last_k + x_offset, last_log_e + y_offset),
        fontsize=8.2,
        color="#222222",
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.75, shrinkA=2, shrinkB=4),
    )

    ax.set_xlabel("Iterações ($k$)", fontsize=9.5, color="#111111")
    ax.set_ylabel(
        r"$\log_{10}\left(\|\mathbf{x}^{(k+1)} - \mathbf{x}^{(k)}\|_\infty\right)$",
        fontsize=9.5,
        color="#111111",
    )
    ax.set_title(
        rf"Crescimento exponencial da diferença entre aproximações consecutivas no SOR — $\omega = {trajectory.omega:.1f}$",
        fontsize=10.5,
        color="#000000",
        pad=12,
    )

    # Limites com folga editorial segura (sem overflow)
    y_min = min(float(np.min(trajectory.log10_errors)), float(np.log10(epsilon)) if epsilon else 0.0)
    ax.set_ylim(y_min - 18.0, float64_log10_max + 24.0)
    ax.set_xlim(0, last_k * 1.05)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", which="major", labelsize=8.5, colors="#222222")
    ax.legend(frameon=False, fontsize=8.3, loc="lower right")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_sor_divergent_cases(
    sor_results: dict,
    omegas: tuple[float, ...] = (1.6, 1.8),
    *,
    epsilon: float | None = None,
    figsize: tuple[float, float] = (8.5, 4.6),
    save_prefix: str | None = None,
) -> dict[float, DivergenceTrajectory]:
    """
    Orquestra a extração e plotagem em figuras separadas para cada valor de
    omega divergente especificado, retornando as trajetórias analisadas.
    """
    trajectories: dict[float, DivergenceTrajectory] = {}

    for omega in omegas:
        key = float(omega)
        if key not in sor_results:
            raise KeyError(f"omega = {key:.1f} não encontrado em sor_results.")

        traj = extract_divergence_trajectory(key, sor_results[key])
        trajectories[key] = traj

        out_path = f"{save_prefix}_omega_{str(key).replace('.', '_')}.svg" if save_prefix else None
        plot_sor_divergence_trajectory(
            traj,
            epsilon=epsilon,
            figsize=figsize,
            save_path=out_path,
        )

    return trajectories

def display_sor_gs_equivalence(
    A: np.ndarray,
    D: np.ndarray,
    L: np.ndarray,
    U: np.ndarray,
    R_sor_1: np.ndarray,
    R_gs: np.ndarray,
    *,
    err_sig_digits: int = 5,
    caption: str | None = None,
) -> dict[str, float]:
    """
    Exibe de forma minimalista em LaTeX a verificação da decomposição
    A = D + L + U e da equivalência matricial R_SOR(1) = R_GS na norma
    infinito (máximo erro absoluto das entradas), retornando os escalares.
    """
    A_mat = np.asarray(A, dtype=np.float64)
    D_mat = np.asarray(D, dtype=np.float64)
    L_mat = np.asarray(L, dtype=np.float64)
    U_mat = np.asarray(U, dtype=np.float64)
    r_sor_mat = np.asarray(R_sor_1, dtype=np.float64)
    r_gs_mat = np.asarray(R_gs, dtype=np.float64)

    dlu_err = float(np.max(np.abs(A_mat - (D_mat + L_mat + U_mat))))
    eq_err = float(np.max(np.abs(r_sor_mat - r_gs_mat)))

    dlu_tex = _fmt_sci(dlu_err, err_sig_digits)
    eq_tex = _fmt_sci(eq_err, err_sig_digits)

    table_tex = (
        "\\begin{array}{llr}\n"
        "\\hline\n"
        "\\text{Verificação} & \\text{Relação conferida} & \\max_{i,j} |\\Delta_{ij}| \\\\\n"
        "\\hline\n"
        f"\\text{{Decomposição }} \\mathbf{{DLU}} & \\mathbf{{A}}_2 - (\\mathbf{{D}}_2 + \\mathbf{{L}}_2 + \\mathbf{{U}}_2) = \\mathbf{{0}} & {dlu_tex} \\\\\n"
        f"\\text{{Equivalência }} \\omega = 1 & \\mathbf{{R}}_{{\\mathrm{{SOR}}}}(1) - \\mathbf{{R}}_{{\\mathrm{{GS}},2}} = \\mathbf{{0}} & {eq_tex} \\\\\n"
        "\\hline\n"
        "\\end{array}"
    )

    full_tex = (
        "$$\n"
        "\\begin{array}{c}\n"
        "\\text{Auditoria da decomposição } \\mathbf{DLU} \\text{ e equivalência } \\mathbf{R}_{\\mathrm{SOR}}(1) = \\mathbf{R}_{\\mathrm{GS}} \\\\[1.0em]\n"
        f"{table_tex}\n"
        "\\end{array}\n"
        "$$"
    )

    display(Latex(full_tex))

    if caption:
        display(Math(r"\scriptstyle " + _normalize_caption_math(caption)))

    return {
        "dlu_decomposition_error": dlu_err,
        "sor_gs_equivalence_error": eq_err,
    }