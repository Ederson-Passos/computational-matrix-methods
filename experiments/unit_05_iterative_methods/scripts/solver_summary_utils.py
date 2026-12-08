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