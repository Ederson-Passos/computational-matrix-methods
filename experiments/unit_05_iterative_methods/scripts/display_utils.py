from __future__ import annotations

import numpy as np
from IPython.display import Latex, display


def _format_number(val: float, decimals: int) -> str:
    """Formata um escalar em ponto flutuante evitando zero negativo (-0.0)."""
    if abs(val) < 10 ** (-decimals - 2):
        val = 0.0
    return f"{val:.{decimals}f}"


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
    # Utiliza array dentro de colchetes para garantir alinhamento à direita (r)
    return (
        f"\\left[\\begin{{array}}{{{col_spec}}}\n"
        f"{body}\n"
        f"\\end{{array}}\\right]"
    )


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
    Exibe a matriz A e o vetor b lado a lado em LaTeX com estética minimalista
    para Jupyter Notebooks (padrão editorial científico / Edward Tufte).

    Parâmetros
    ----------
    A : np.ndarray
        Matriz de coeficientes (n x m).
    b : np.ndarray
        Vetor do lado direito (n,) ou (n x 1).
    decimals : int, opcional
        Número de casas decimais exibidas (padrão: 2).
    matrix_symbol : str, opcional
        Símbolo LaTeX da matriz (padrão: r'\\mathbf{A}').
    vector_symbol : str, opcional
        Símbolo LaTeX do vetor (padrão: r'\\mathbf{b}').
    caption : str | None, opcional
        Legenda editorial discreta exibida abaixo da expressão.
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

    if caption:
        html_caption = (
            f"<div style='text-align: center; font-family: \"Times New Roman\", Georgia, serif; "
            f"font-size: 0.92em; color: #333333; margin-top: -0.6em; margin-bottom: 1.2em;'>"
            f"{caption}</div>"
        )
        display(Latex(equation_block + "\n" + html_caption))
    else:
        display(Latex(equation_block))