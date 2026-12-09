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


def display_sor_setup(
    x0: np.ndarray,
    epsilon: float,
    omega_values: np.ndarray,
    *,
    decimals: int = 1,
    initial_symbol: str = r"\mathbf{x}^{(0)}",
    tol_symbol: str = r"\epsilon",
    omega_symbol: str = r"\omega",
    caption: str | None = None,
) -> None:
    """
    Exibe de forma minimalista em LaTeX os parâmetros iniciais do experimento SOR:
    aproximação inicial x^(0), tolerância epsilon e conjunto de valores de omega.
    """
    x0_arr = np.asarray(x0, dtype=np.float64).ravel()
    omegas = np.asarray(omega_values, dtype=np.float64).ravel()

    if x0_arr.size == 0:
        raise ValueError("O vetor inicial x0 não pode ser vazio.")
    if omegas.size == 0:
        raise ValueError("O vetor omega_values não pode ser vazio.")

    x0_tex = _array_to_bmatrix(x0_arr, decimals=decimals)
    tol_tex = f"{float(epsilon):.0e}"
    omega_list_tex = ",\\; ".join(f"{val:.1f}" for val in omegas)

    params_table = (
        "\\begin{array}{lr}\n"
        "\\hline\n"
        "\\text{Parâmetro} & \\text{Especificação} \\\\\n"
        "\\hline\n"
        f"\\text{{Aproximação inicial }}\\, ({initial_symbol}) & {x0_tex} \\\\\n"
        f"\\text{{Tolerância de parada }}\\, ({tol_symbol}) & {tol_tex} \\\\\n"
        f"\\text{{Parâmetros de relaxamento }}\\, ({omega_symbol}) & \\{{{omega_list_tex}\\}} \\\\\n"
        "\\hline\n"
        "\\end{array}"
    )

    full_tex = (
        "$$\n"
        "\\begin{array}{c}\n"
        "\\text{Configuração experimental — Método SOR} \\\\[1.0em]\n"
        f"{params_table}\n"
        "\\end{array}\n"
        "$$"
    )

    display(Latex(full_tex))

    if caption:
        display(Math(r"\scriptstyle " + _normalize_caption_math(caption)))


def display_matrix_audit(
    A: np.ndarray,
    *,
    matrix_symbol: str = r"\mathbf{A}_2",
    decimals: int = 2,
    caption: str | None = None,
) -> dict:
    """
    Audita propriedades estruturais de uma matriz quadrada A (dimensão, diagonal
    não nula, simetria e margens de dominância diagonal estrita por linhas e
    colunas) e exibe um resumo minimalista em LaTeX.
    """
    mat = np.asarray(A, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"A matriz deve ser quadrada; recebido shape {mat.shape}.")

    n = mat.shape[0]
    diagonal = np.abs(np.diag(mat))

    off_diagonal = np.abs(mat).copy()
    np.fill_diagonal(off_diagonal, 0.0)

    row_sums = np.sum(off_diagonal, axis=1)
    col_sums = np.sum(off_diagonal, axis=0)

    row_margins = diagonal - row_sums
    col_margins = diagonal - col_sums

    nonzero_diag = bool(np.all(diagonal > 0.0))
    is_symmetric = bool(np.allclose(mat, mat.T))
    strict_row_dom = bool(np.all(row_margins > 0.0))
    strict_col_dom = bool(np.all(col_margins > 0.0))

    summary_rows = (
        "\\begin{array}{lr}\n"
        "\\hline\n"
        "\\text{Propriedade estrutural} & \\text{Resultado} \\\\\n"
        "\\hline\n"
        f"\\text{{Dimensão}} & {n} \\times {n} \\\\\n"
        f"\\text{{Diagonal sem zeros}} & \\text{{{nonzero_diag}}} \\\\\n"
        f"\\text{{Simétrica }}\\, ({matrix_symbol} = {matrix_symbol}^\\top) & \\text{{{is_symmetric}}} \\\\\n"
        f"\\text{{Dominância estrita por linhas}} & \\text{{{strict_row_dom}}} \\\\\n"
        f"\\text{{Dominância estrita por colunas}} & \\text{{{strict_col_dom}}} \\\\\n"
        "\\hline\n"
        "\\end{array}"
    )

    row_lines = [
        f"{i + 1} & {_format_number(diagonal[i], decimals)} & {_format_number(row_sums[i], decimals)} & {row_margins[i]:+.{decimals}f} \\\\"
        for i in range(n)
    ]
    row_table = (
        "\\begin{array}{crrr}\n"
        "\\hline\n"
        "\\text{Linha } i & |a_{ii}| & \\sum_{j \\neq i} |a_{ij}| & \\text{Margem} \\\\\n"
        "\\hline\n"
        + "\n".join(row_lines)
        + "\n\\hline\n"
        "\\end{array}"
    )

    col_lines = [
        f"{j + 1} & {_format_number(diagonal[j], decimals)} & {_format_number(col_sums[j], decimals)} & {col_margins[j]:+.{decimals}f} \\\\"
        for j in range(n)
    ]
    col_table = (
        "\\begin{array}{crrr}\n"
        "\\hline\n"
        "\\text{Coluna } j & |a_{jj}| & \\sum_{i \\neq j} |a_{ij}| & \\text{Margem} \\\\\n"
        "\\hline\n"
        + "\n".join(col_lines)
        + "\n\\hline\n"
        "\\end{array}"
    )

    full_tex = (
        "$$\n"
        "\\begin{array}{c}\n"
        f"\\text{{Auditoria estrutural da matriz }} {matrix_symbol} \\\\[1.0em]\n"
        f"{summary_rows} \\\\[1.6em]\n"
        "\\text{Auditoria por linhas} \\\\[0.5em]\n"
        f"{row_table} \\\\[1.6em]\n"
        "\\text{Auditoria por colunas} \\\\[0.5em]\n"
        f"{col_table}\n"
        "\\end{array}\n"
        "$$"
    )

    display(Latex(full_tex))

    if caption:
        display(Math(r"\scriptstyle " + _normalize_caption_math(caption)))

    return {
        "shape": mat.shape,
        "nonzero_diagonal": nonzero_diag,
        "is_symmetric": is_symmetric,
        "row_margins": row_margins,
        "col_margins": col_margins,
        "strict_row_dominance": strict_row_dom,
        "strict_col_dominance": strict_col_dom,
    }


def _fmt_optional_sci(val: float, sig_digits: int = 4) -> str:
    """Formata um escalar em notação científica LaTeX ou retorna travessão se não finito."""
    fval = float(val)
    if not np.isfinite(fval):
        return r"\text{—}"
    if fval == 0.0:
        return "0.0000 \\times 10^{0}"
    exp = int(np.floor(np.log10(abs(fval))))
    mantissa = fval / (10.0 ** exp)
    return f"{mantissa:.{sig_digits}f} \\times 10^{{{exp}}}"


def display_sor_experiments_summary(
    sor_results: dict,
    *,
    err_sig_digits: int = 4,
    caption: str | None = None,
) -> None:
    """
    Exibe de forma minimalista em LaTeX um quadro consolidado dos experimentos
    SOR para cada omega: situação final, iterações, erro final e resíduo final.
    """
    if not sor_results:
        raise ValueError("O dicionário sor_results está vazio.")

    status_labels = {
        "converged": r"\text{Convergiu}",
        "non_finite": r"\text{Falha numérica (não finito)}",
        "max_iter": r"\text{Limite de iterações}",
    }

    rows: list[str] = []
    for omega, entry in sor_results.items():
        omega_tex = f"{float(omega):.1f}"
        status_key = str(entry.get("status", ""))
        status_tex = status_labels.get(status_key, f"\\text{{{status_key}}}")
        iters_tex = str(int(entry.get("iterations", 0)))
        err_tex = _fmt_optional_sci(entry.get("last_error", np.nan), sig_digits=err_sig_digits)
        res_tex = _fmt_optional_sci(entry.get("residual", np.nan), sig_digits=err_sig_digits)

        rows.append(
            f"{omega_tex} & {status_tex} & {iters_tex} & {err_tex} & {res_tex} \\\\"
        )

    table_tex = (
        "\\begin{array}{clrrr}\n"
        "\\hline\n"
        "\\omega & \\text{Situação} & \\text{Iterações} & \\|\\mathbf{x}^{(k+1)} - \\mathbf{x}^{(k)}\\|_\\infty & \\|\\mathbf{b}_2 - \\mathbf{A}_2\\mathbf{x}\\|_\\infty \\\\\n"
        "\\hline\n"
        + "\n".join(rows)
        + "\n\\hline\n"
        "\\end{array}"
    )

    full_tex = (
        "$$\n"
        "\\begin{array}{c}\n"
        "\\text{Resumo consolidado dos experimentos SOR} \\\\[1.0em]\n"
        f"{table_tex}\n"
        "\\end{array}\n"
        "$$"
    )

    display(Latex(full_tex))

    if caption:
        display(Math(r"\scriptstyle " + _normalize_caption_math(caption)))


def display_sor_comparison_table(
    sor_results: dict,
    A: np.ndarray,
    b: np.ndarray,
    *,
    err_sig_digits: int = 4,
    caption: str | None = None,
) -> None:
    """
    Exibe de forma minimalista em LaTeX a tabela comparativa consolidada dos
    experimentos SOR para cada omega, calculando o resíduo na norma infinito
    apenas para as execuções que satisfizeram o critério de parada.
    """
    if not sor_results:
        raise ValueError("O dicionário sor_results está vazio.")

    A_mat = np.asarray(A, dtype=np.float64)
    b_vec = np.asarray(b, dtype=np.float64).ravel()

    rows: list[str] = []
    failure_notes: list[str] = []

    for omega, result in sor_results.items():
        omega_val = float(omega)
        omega_tex = f"{omega_val:.1f}"
        converged = bool(result.get("converged", False))
        recorded_iters = int(result.get("iterations", 0))

        if converged:
            status_tex = r"\text{Critério satisfeito}"
            iters_tex = str(recorded_iters)
            error_tex = _fmt_optional_sci(
                result.get("last_error", np.nan),
                sig_digits=err_sig_digits,
            )

            x_vec = np.asarray(result["x"], dtype=np.float64).ravel()
            with np.errstate(over="ignore", invalid="ignore"):
                residual = float(np.linalg.norm(b_vec - A_mat @ x_vec, ord=np.inf))

            residual_tex = _fmt_optional_sci(residual, sig_digits=err_sig_digits)
        else:
            status_tex = r"\text{Falha numérica}"
            iters_tex = f"{recorded_iters}^* "
            error_tex = r"\text{—}"
            residual_tex = r"\text{—}"
            failure_notes.append(
                f"\\omega = {omega_tex}:\\; {recorded_iters}\\; \\text{{atualizações finitas; falha na tentativa }}\\; {recorded_iters + 1}"
            )

        rows.append(
            f"{omega_tex} & {status_tex} & {iters_tex} & {error_tex} & {residual_tex} \\\\"
        )

    table_tex = (
        "\\begin{array}{clrrr}\n"
        "\\hline\n"
        "\\omega & \\text{Situação} & \\text{Atualizações registradas} & \\text{Erro final} & \\text{Resíduo} \\\\\n"
        "\\hline\n"
        + "\n".join(rows)
        + "\n\\hline\n"
        "\\end{array}"
    )

    footnote_tex = ""
    if failure_notes:
        joined_notes = ";\\; ".join(failure_notes)
        footnote_tex = (
            " \\\\[1.0em]\n"
            f"\\scriptstyle ^*\\text{{Apenas atualizações finitas registradas: }}\\; {joined_notes}."
        )

    full_tex = (
        "$$\n"
        "\\begin{array}{c}\n"
        "\\text{Comparação consolidada dos experimentos SOR} \\\\[1.0em]\n"
        f"{table_tex}"
        f"{footnote_tex}\n"
        "\\end{array}\n"
        "$$"
    )

    display(Latex(full_tex))

    if caption:
        display(Math(r"\scriptstyle " + _normalize_caption_math(caption)))


def display_sor_spectral_table(
    sor_spectral_results: dict,
    *,
    rho_decimals: int = 10,
    err_sig_digits: int = 3,
    caption: str | None = None,
) -> None:
    """
    Exibe de forma minimalista em LaTeX a tabela espectral do método SOR para
    cada omega: raio espectral rho(R_omega), classificação, erro da equação
    matricial e iterações do algoritmo QR com deslocamento.
    """
    if not sor_spectral_results:
        raise ValueError("O dicionário sor_spectral_results está vazio.")

    rows: list[str] = []
    for omega, entry in sor_spectral_results.items():
        omega_tex = f"{float(omega):.1f}"
        rho_tex = f"{float(entry['rho']):.{rho_decimals}f}"
        class_tex = f"\\text{{{entry['classification']}}}"
        err_tex = _fmt_optional_sci(
            float(entry["construction_error"]),
            sig_digits=err_sig_digits,
        )
        qr_iters_tex = str(int(entry["qr_iterations"]))

        rows.append(
            f"{omega_tex} & {rho_tex} & {class_tex} & {err_tex} & {qr_iters_tex} \\\\"
        )

    table_tex = (
        "\\begin{array}{rrlrr}\n"
        "\\hline\n"
        "\\omega & \\rho(\\mathbf{R}_\\omega) & \\text{Classificação} & \\text{Erro de construção} & \\text{Iterações QR} \\\\\n"
        "\\hline\n"
        + "\n".join(rows)
        + "\n\\hline\n"
        "\\end{array}"
    )

    full_tex = (
        "$$\n"
        "\\begin{array}{c}\n"
        "\\text{Análise espectral da matriz de iteração do método SOR} \\\\[1.0em]\n"
        f"{table_tex}\n"
        "\\end{array}\n"
        "$$"
    )

    display(Latex(full_tex))

    if caption:
        display(Math(r"\scriptstyle " + _normalize_caption_math(caption)))

def display_sor_rho_classification_table(
    sor_spectral_results: dict,
    *,
    rho_decimals: int = 8,
    caption: str | None = None,
) -> None:
    """
    Exibe de forma minimalista em LaTeX a tabela comparativa de omega,
    raio espectral rho(R_omega) e classificação de convergência do método SOR.
    """
    if not sor_spectral_results:
        raise ValueError("O dicionário sor_spectral_results está vazio.")

    rows: list[str] = []
    for omega, result in sor_spectral_results.items():
        omega_tex = f"{float(omega):.1f}"
        rho_tex = f"{float(result['rho']):.{rho_decimals}f}"
        class_tex = f"\\text{{{result['classification']}}}"

        rows.append(
            f"{omega_tex} & {rho_tex} & {class_tex} \\\\"
        )

    table_tex = (
        "\\begin{array}{rrl}\n"
        "\\hline\n"
        "\\omega & \\rho(\\mathbf{R}_\\omega) & \\text{Classificação} \\\\\n"
        "\\hline\n"
        + "\n".join(rows)
        + "\n\\hline\n"
        "\\end{array}"
    )

    full_tex = (
        "$$\n"
        "\\begin{array}{c}\n"
        "\\text{Raios espectrais e classificação do método SOR} \\\\[1.0em]\n"
        f"{table_tex}\n"
        "\\end{array}\n"
        "$$"
    )

    display(Latex(full_tex))

    if caption:
        display(Math(r"\scriptstyle " + _normalize_caption_math(caption)))