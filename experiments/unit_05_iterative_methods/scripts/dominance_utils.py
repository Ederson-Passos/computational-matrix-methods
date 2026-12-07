from __future__ import annotations

import numpy as np
from IPython.display import Latex, display


def _fmt_num(val: float, decimals: int) -> str:
    """Formata número em ponto flutuante evitando -0.0."""
    if abs(val) < 10 ** (-decimals - 2):
        val = 0.0
    return f"{val:.{decimals}f}"


def _build_dominance_table(
    diag: np.ndarray,
    off_sums: np.ndarray,
    kind: str,
    decimals: int,
) -> str:
    """
    Constrói uma tabela LaTeX minimalista com símbolos de verificação (v) e
    negação (x), sem grades verticais e sem itálicos nas siglas e rótulos.
    """
    if kind == "row":
        label_prefix = "Linha"
        sum_header = r"\sum_{j \neq i} |a_{\mathrm{ij}}|"
        margin_header = r"|\mathrm{diag}| - \mathrm{soma}"
    elif kind == "col":
        label_prefix = "Coluna"
        sum_header = r"\sum_{i \neq j} |a_{\mathrm{ij}}|"
        margin_header = r"|\mathrm{diag}| - \mathrm{soma}"
    else:
        raise ValueError("Parâmetro 'kind' deve ser 'row' ou 'col'.")

    rows_tex: list[str] = []
    for idx in range(len(diag)):
        d_val = float(diag[idx])
        s_val = float(off_sums[idx])
        margin = d_val - s_val
        is_dom = d_val > s_val

        status_tex = r"\checkmark" if is_dom else r"\times"
        margin_str = _fmt_num(margin, decimals)
        if margin > 0:
            margin_str = f"+{margin_str}"

        line = (
            f"\\text{{{label_prefix} {idx + 1}}} & "
            f"{_fmt_num(d_val, decimals)} & "
            f"{_fmt_num(s_val, decimals)} & "
            f"{margin_str} & "
            f"{status_tex}"
        )
        rows_tex.append(line)

    body = " \\\\\n".join(rows_tex)

    return (
        "\\begin{array}{lrrrr}\n"
        "\\hline\n"
        f"\\text{{Índice}} & |a_{{\\mathrm{{ii}}}}| & {sum_header} & {margin_header} & \\text{{Dominante}} \\\\\n"
        "\\hline\n"
        f"{body} \\\\\n"
        "\\hline\n"
        "\\end{array}"
    )


def display_diagonal_dominance(
    A: np.ndarray,
    *,
    decimals: int = 2,
    matrix_symbol: str = r"\mathbf{A}",
    caption: str | None = None,
) -> dict[str, np.ndarray | bool]:
    """
    Calcula e exibe em LaTeX minimalista a análise de dominância diagonal
    estrita (|a_ii| > soma fora da diagonal) por linhas e por colunas,
    utilizando símbolos '\\checkmark' e '\\times' sem itálicos.
    """
    mat = np.asarray(A, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Esperada matriz quadrada; recebido shape {mat.shape}.")

    diagonal = np.abs(np.diag(mat))
    off = np.abs(mat).copy()
    np.fill_diagonal(off, 0.0)

    somas_linhas = np.sum(off, axis=1)
    somas_colunas = np.sum(off, axis=0)

    dom_linhas = diagonal > somas_linhas
    dom_colunas = diagonal > somas_colunas

    row_table = _build_dominance_table(diagonal, somas_linhas, "row", decimals)
    col_table = _build_dominance_table(diagonal, somas_colunas, "col", decimals)

    global_row = bool(np.all(dom_linhas))
    global_col = bool(np.all(dom_colunas))

    if global_row and global_col:
        resumo_tex = (
            f"\\text{{Diagnóstico para }}{matrix_symbol}\\text{{: "
            f"estritamente diagonalmente dominante por linhas e por colunas.}}"
        )
    elif global_row:
        resumo_tex = (
            f"\\text{{Diagnóstico para }}{matrix_symbol}\\text{{: "
            f"estritamente diagonalmente dominante apenas por linhas.}}"
        )
    elif global_col:
        resumo_tex = (
            f"\\text{{Diagnóstico para }}{matrix_symbol}\\text{{: "
            f"estritamente diagonalmente dominante apenas por colunas.}}"
        )
    else:
        resumo_tex = (
            f"\\text{{Diagnóstico para }}{matrix_symbol}\\text{{: "
            f"não é estritamente diagonalmente dominante em todas as linhas ou colunas.}}"
        )

    tex_output = (
        "$$\n"
        "\\begin{array}{c}\n"
        "\\text{Análise por linhas} \\\\\n"
        f"{row_table} \\\\[1.2em]\n"
        "\\text{Análise por colunas} \\\\\n"
        f"{col_table} \\\\[1.0em]\n"
        f"{resumo_tex}\n"
        "\\end{array}\n"
        "$$"
    )

    if caption:
        html_caption = (
            f"<div style='text-align: center; font-family: \"Times New Roman\", Georgia, serif; "
            f"font-size: 0.92em; color: #333333; margin-top: -0.5em; margin-bottom: 1.2em;'>"
            f"{caption}</div>"
        )
        display(Latex(tex_output + "\n" + html_caption))
    else:
        display(Latex(tex_output))

    return {
        "diagonal": diagonal,
        "somas_linhas": somas_linhas,
        "somas_colunas": somas_colunas,
        "dominante_linhas": dom_linhas,
        "dominante_colunas": dom_colunas,
        "estritamente_dominante_linhas": global_row,
        "estritamente_dominante_colunas": global_col,
    }