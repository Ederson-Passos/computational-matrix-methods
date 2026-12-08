from __future__ import annotations

import re
import numpy as np
from IPython.display import Latex, Math, display


def _format_number(val: complex | float, decimals: int) -> str:
    """Formata um escalar real ou complexo evitando -0.0 e ruído imaginário residual."""
    cval = complex(val)
    tol = 10 ** (-decimals - 2)

    re = 0.0 if abs(cval.real) < tol else cval.real
    im = 0.0 if abs(cval.imag) < tol else cval.imag

    re_str = f"{re:.{decimals}f}"
    if im == 0.0:
        return re_str

    sign = "+" if im >= 0.0 else "-"
    im_str = f"{abs(im):.{decimals}f}"
    return f"{re_str} {sign} {im_str}i"


def _array_to_bmatrix(arr: np.ndarray, decimals: int) -> str:
    """Converte um ndarray 1D ou 2D em ambiente LaTeX bmatrix com alinhamento à direita."""
    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat.reshape(-1, 1)
    elif mat.ndim != 2:
        raise ValueError(f"Esperado array 1D ou 2D; recebido {mat.ndim}D.")

    cols = mat.shape[1]
    col_spec = "r" * cols

    rows_tex = []
    for row in mat:
        formatted_entries = [_format_number(val, decimals) for val in row]
        rows_tex.append(" & ".join(formatted_entries))

    body = " \\\\\n".join(rows_tex)
    return (
        f"\\left[\\begin{{array}}{{{col_spec}}}\n"
        f"{body}\n"
        f"\\end{{array}}\\right]"
    )


def _normalize_caption_math(caption: str) -> str:
    """
    Garante que comandos matemáticos como \\mathbf{...} não fiquem dentro de
    \\text{...} e converte trechos entre $...$ para expressão matemática limpa.
    """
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

    cleaned = re.sub(
        r"\\text\{([^{}]*\\mathbf\{[^{}]*\}[^{}]*)\}",
        _split_text_math,
        caption,
    )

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


def display_matrix(
    M: np.ndarray,
    *,
    symbol: str = r"\mathbf{R}_J",
    decimals: int = 6,
    caption: str | None = None,
) -> None:
    """
    Exibe uma matriz M em LaTeX com estética minimalista para Jupyter Notebooks.
    """
    M_tex = _array_to_bmatrix(M, decimals)
    equation_block = f"$$\n{symbol} = {M_tex}\n$$"

    display(Latex(equation_block))
    if caption:
        display(Math(r"\scriptstyle " + _normalize_caption_math(caption)))


def display_linear_system(
    A: np.ndarray,
    b: np.ndarray,
    *,
    decimals: int = 2,
    matrix_symbol: str = r"\mathbf{A}",
    vector_symbol: str = r"\mathbf{b}",
    caption: str | None = None,
) -> None:
    """
    Exibe a matriz A e o vetor b lado a lado em LaTeX com estética minimalista.
    """
    A_tex = _array_to_bmatrix(A, decimals)
    b_tex = _array_to_bmatrix(b, decimals)

    equation_block = (
        f"$$\n"
        f"{matrix_symbol} = {A_tex}"
        f"\\qquad\n"
        f"{vector_symbol} = {b_tex}\n"
        f"$$"
    )

    display(Latex(equation_block))
    if caption:
        display(Math(r"\scriptstyle " + _normalize_caption_math(caption)))