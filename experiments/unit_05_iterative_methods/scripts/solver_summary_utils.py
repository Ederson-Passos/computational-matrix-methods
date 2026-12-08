from __future__ import annotations

import numpy as np
from IPython.display import Latex, display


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
    Exibe de forma minimalista em LaTeX o resumo da execução de um método iterativo:
    - Critério de parada (indicador booleano de satisfação do critério)
    - Número de iterações executadas
    - Erro da última iteração (em notação científica)
    - Vetor solução aproximada com espaçamento vertical definido após a tabela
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

    caption_row = ""
    if caption:
        caption_row = f" \\\\[1.4em]\n\\text{{{caption}}}"

    full_tex = (
        "$$\n"
        "\\begin{array}{c}\n"
        f"\\text{{Resumo da execução — {method_label}}} \\\\[1.0em]\n"
        f"{table_tex} \\\\[{table_vector_gap}]\n"
        f"{solution_symbol}_{{\\mathrm{{{method_label}}}}} \\approx {x_tex}"
        f"{caption_row}\n"
        "\\end{array}\n"
        "$$"
    )

    display(Latex(full_tex))