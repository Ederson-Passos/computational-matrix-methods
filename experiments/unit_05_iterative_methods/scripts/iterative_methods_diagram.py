"""Gerador vetorial (SVG e PDF) do fluxograma conceitual de métodos iterativos.

Ilustra a transição de métodos diretos para métodos iterativos estacionários na
resolução de sistemas lineares Ax = b, conectando a geração da sequência
{x^(k)} e seu critério de convergência às decomposições de A (Jacobi e
Gauss-Seidel), seguindo a notação das lâminas da disciplina e estética editorial
monocromática inspirada em Edward Tufte e periódicos científicos clássicos.

Uso em célula de Jupyter Notebook
---------------------------------
1. Importando como módulo (com reload para refletir edições no script):
   >>> import importlib, iterative_methods_diagram as imd
   >>> importlib.reload(imd)
   >>> paths = imd.generate_iterative_methods_diagram()

2. Executando diretamente na célula:
   >>> %run iterative_methods_diagram.py

3. Colando o arquivo inteiro em uma célula de código e executando normalmente.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle


# ---------------------------------------------------------------------------
# Configuração tipográfica e visual (estética Tufte / periódico 1980-1990)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DiagramStyle:
    """Parâmetros monocromáticos, tipográficos e geométricos do diagrama."""

    # Largura em polegadas (altura calculada de baixo para cima sem sobreposições)
    fig_width: float = 9.60

    # Paleta estritamente monocromática
    bg_white: str = "#FFFFFF"
    ink_black: str = "#000000"
    ink_dark: str = "#262626"
    ink_muted: str = "#4A4A4A"
    ink_light: str = "#6E6E6E"
    rule_mid: str = "#8C8C8C"
    rule_subtle: str = "#CCCCCC"
    matrix_bg: str = "#F5F5F5"
    matrix_light: str = "#D4D4D4"
    matrix_dark: str = "#7A7A7A"

    # Espessuras de linha contidas (em pontos tipográficos)
    lw_accent: float = 1.25
    lw_primary: float = 0.78
    lw_secondary: float = 0.62
    lw_hairline: float = 0.42
    lw_arrow: float = 0.80
    lw_arrow_sub: float = 0.60

    # Tipografia científica serifa (STIX acompanha o Matplotlib e cobre pt-BR)
    font_serif: tuple[str, ...] = (
        "STIXGeneral",
        "Times New Roman",
        "DejaVu Serif",
    )
    mathtext_fontset: str = "stix"
    use_tex: bool = False

    # Controle de fontes vetoriais na exportação
    # 'path' garante renderização idêntica no VS Code/Jupyter/navegadores sem
    # depender de STIX instalado no sistema; 'none' preserva texto editável.
    svg_fonttype: Literal["path", "none"] = "path"
    pdf_fonttype: int = 42


DEFAULT_STYLE = DiagramStyle()

_DEFAULT_CAPTIONS: dict[str, str] = {
    "BC": (
        r"$\mathbf{Figura\ 1.}$ Fluxo conceitual da transição de métodos diretos "
        r"para métodos iterativos estacionários na resolução de $A\mathbf{x}=\mathbf{b}$. "
        r"Métodos diretos encerram em número finito de operações (sujeitos a "
        r"arredondamento em ponto flutuante), ao passo que métodos iterativos "
        r"constroem $\{\mathbf{x}^{(k)}\}_{k \geq 0}$ a partir de $\mathbf{x}^{(0)}$ "
        r"mediante partição $A = B - C$ ($B$ invertível) e decomposição aditiva "
        r"$A = D - L - U$ (convenção das lâminas: $-L$ e $-U$ denotam as partes "
        r"estritamente triangulares inferior e superior de $A$). Na prática, "
        r"interrompe-se o refinamento por tolerância $\epsilon > 0$; assintoticamente, "
        r"$\mathbf{x}^{(k)} \to \mathbf{x}$ para todo $\mathbf{x}^{(0)}$ se, e "
        r"somente se, $\rho(R) < 1$."
    ),
    "MN": (
        r"$\mathbf{Figura\ 1.}$ Fluxo conceitual da transição de métodos diretos "
        r"para métodos iterativos estacionários na resolução de $A\mathbf{x}=\mathbf{b}$. "
        r"Métodos diretos encerram em número finito de operações (sujeitos a "
        r"arredondamento em ponto flutuante), ao passo que métodos iterativos "
        r"constroem $\{\mathbf{x}^{(k)}\}_{k \geq 0}$ a partir de $\mathbf{x}^{(0)}$ "
        r"mediante partição $A = M - N$ ($M$ invertível) e decomposição aditiva "
        r"$A = D - L - U$ (onde $-L$ e $-U$ denotam as partes estritamente "
        r"triangulares inferior e superior de $A$). Na prática, interrompe-se o "
        r"refinamento por tolerância $\epsilon > 0$; assintoticamente, "
        r"$\mathbf{x}^{(k)} \to \mathbf{x}$ para todo $\mathbf{x}^{(0)}$ se, e "
        r"somente se, $\rho(R) < 1$."
    ),
}


# ---------------------------------------------------------------------------
# Primitivas vetoriais minimalistas
# ---------------------------------------------------------------------------

def _draw_box(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    edge: str,
    lw: float,
    top_lw: float | None = None,
    top_color: str | None = None,
    facecolor: str = "#FFFFFF",
    linestyle: str | tuple = "-",
    zorder: float = 2.0,
) -> None:
    """Desenha bloco retangular de cantos retos com fio superior opcional (booktabs)."""
    rect = Rectangle(
        (x, y),
        w,
        h,
        facecolor=facecolor,
        edgecolor=edge,
        linewidth=lw,
        linestyle=linestyle,
        joinstyle="miter",
        zorder=zorder,
    )
    ax.add_patch(rect)
    if top_lw is not None:
        ax.plot(
            [x, x + w],
            [y + h, y + h],
            color=top_color or edge,
            linewidth=top_lw,
            solid_capstyle="butt",
            zorder=zorder + 0.2,
        )


def _draw_arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = "#000000",
    lw: float = 0.80,
    linestyle: str | tuple = "-",
    mutation_scale: float = 9.0,
    arrowstyle: str = "-|>",
    zorder: float = 3.0,
) -> None:
    """Desenha seta vetorial reta com ponta limpa e precisa."""
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=arrowstyle,
        mutation_scale=mutation_scale,
        linewidth=lw,
        linestyle=linestyle,
        color=color,
        shrinkA=0.0,
        shrinkB=0.0,
        joinstyle="miter",
        capstyle="butt",
        zorder=zorder,
    )
    ax.add_patch(patch)


def _draw_polyline_arrow(
    ax: Axes,
    points: list[tuple[float, float]],
    *,
    color: str = "#000000",
    lw: float = 0.80,
    linestyle: str | tuple = "-",
    mutation_scale: float = 9.0,
    zorder: float = 3.0,
) -> None:
    """Desenha conector ortogonal por segmentos terminando em seta limpa."""
    if len(points) < 2:
        raise ValueError("São necessários ao menos dois pontos.")
    if len(points) > 2:
        xs = [p[0] for p in points[:-1]]
        ys = [p[1] for p in points[:-1]]
        ax.plot(
            xs,
            ys,
            color=color,
            linewidth=lw,
            linestyle=linestyle,
            solid_joinstyle="miter",
            solid_capstyle="projecting",
            zorder=zorder,
        )
    _draw_arrow(
        ax,
        points[-2],
        points[-1],
        color=color,
        lw=lw,
        linestyle=linestyle,
        mutation_scale=mutation_scale,
        zorder=zorder,
    )


def _draw_stage_label(
    ax: Axes,
    x_right: float,
    y_mid: float,
    roman: str,
    title: str,
    subtitle: str,
    style: DiagramStyle,
) -> None:
    """Adiciona rótulo marginal discreto na coluna esquerda (padrão Tufte)."""
    ax.text(
        x_right,
        y_mid + 0.085,
        f"{roman}  ·  {title}",
        ha="right",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color=style.ink_muted,
        zorder=4,
    )
    ax.text(
        x_right,
        y_mid - 0.075,
        subtitle,
        ha="right",
        va="center",
        fontsize=6.7,
        fontstyle="italic",
        color=style.ink_light,
        zorder=4,
    )
    # Pequena marca de registro horizontal alinhada à margem do bloco
    ax.plot(
        [x_right + 0.06, x_right + 0.13],
        [y_mid, y_mid],
        color=style.rule_subtle,
        linewidth=style.lw_hairline,
        zorder=1,
    )


def _draw_matrix_glyph(
    ax: Axes,
    cx: float,
    cy: float,
    size: float,
    *,
    kind: Literal["full", "diag", "lower", "upper", "offdiag", "diag_lower"],
    style: DiagramStyle,
    label: str | None = None,
    label_fontsize: float = 7.4,
    diag_color: str | None = None,
    lower_color: str | None = None,
    upper_color: str | None = None,
) -> None:
    """Desenha miniatura estrutural n x n (alto data-ink) para D, L, U e partições."""
    x0 = cx - size / 2.0
    y0 = cy - size / 2.0
    pad = size * 0.095  # folga limpa para indicar triangularidade estrita

    bg = style.matrix_bg if kind == "full" else style.bg_white
    ax.add_patch(
        Rectangle(
            (x0, y0),
            size,
            size,
            facecolor=bg,
            edgecolor=style.ink_dark,
            linewidth=0.52,
            joinstyle="miter",
            zorder=3.0,
        )
    )

    if kind in ("lower", "offdiag", "diag_lower"):
        tri_l = Polygon(
            [
                (x0 + pad * 0.35, y0 + size - pad * 1.15),
                (x0 + pad * 0.35, y0 + pad * 0.35),
                (x0 + size - pad * 1.15, y0 + pad * 0.35),
            ],
            closed=True,
            facecolor=lower_color or style.matrix_light,
            edgecolor="none",
            zorder=3.1,
        )
        ax.add_patch(tri_l)

    if kind in ("upper", "offdiag"):
        tri_u = Polygon(
            [
                (x0 + pad * 1.15, y0 + size - pad * 0.35),
                (x0 + size - pad * 0.35, y0 + size - pad * 0.35),
                (x0 + size - pad * 0.35, y0 + pad * 1.15),
            ],
            closed=True,
            facecolor=upper_color or style.matrix_light,
            edgecolor="none",
            zorder=3.1,
        )
        ax.add_patch(tri_u)

    if kind in ("full", "diag", "diag_lower"):
        dc = diag_color or (style.ink_muted if kind == "full" else style.ink_black)
        dlw = 0.72 if kind == "full" else 1.45
        ax.plot(
            [x0 + pad * 0.35, x0 + size - pad * 0.35],
            [y0 + size - pad * 0.35, y0 + pad * 0.35],
            color=dc,
            linewidth=dlw,
            solid_capstyle="butt",
            zorder=3.3,
        )

    if kind in ("lower", "upper", "offdiag"):
        # Diagonal tracejada sutil para enfatizar entradas nulas na diagonal
        ax.plot(
            [x0 + pad * 0.35, x0 + size - pad * 0.35],
            [y0 + size - pad * 0.35, y0 + pad * 0.35],
            color=style.rule_mid,
            linewidth=0.35,
            linestyle=(0, (2, 2)),
            zorder=3.2,
        )

    if label is not None:
        ax.text(
            cx,
            y0 - 0.055,
            label,
            ha="center",
            va="top",
            fontsize=label_fontsize,
            color=style.ink_dark,
            zorder=4,
        )


def _draw_wrapped_caption(
    ax: Axes,
    x_left: float,
    y_top: float,
    max_width_in: float,
    text: str,
    *,
    fontsize: float,
    color: str,
    line_spacing: float = 1.38,
) -> None:
    """Quebra a legenda editorial em linhas respeitando largura exata em polegadas."""
    fig = ax.figure
    # Garante renderer inicializado para medir largura real dos glifos/mathtext
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    dpi = fig.dpi
    max_px = max_width_in * dpi

    # Tokeniza preservando expressões matemáticas delimitadas por $...$
    tokens: list[str] = []
    buf: list[str] = []
    in_math = False
    for ch in text:
        if ch == "$":
            in_math = not in_math
            buf.append(ch)
        elif ch == " " and not in_math:
            if buf:
                tokens.append("".join(buf))
                buf = []
        else:
            buf.append(ch)
    if buf:
        tokens.append("".join(buf))

    probe = ax.text(
        x_left,
        y_top,
        "",
        fontsize=fontsize,
        color=color,
        ha="left",
        va="top",
        alpha=0.0,
    )

    lines: list[str] = []
    current = ""
    for tok in tokens:
        candidate = f"{current} {tok}".strip()
        probe.set_text(candidate)
        bbox = probe.get_window_extent(renderer=renderer)
        if bbox.width <= max_px or not current:
            current = candidate
        else:
            lines.append(current)
            current = tok
    if current:
        lines.append(current)
    probe.remove()

    dy = (fontsize / 72.0) * line_spacing
    for i, line in enumerate(lines):
        ax.text(
            x_left,
            y_top - i * dy,
            line,
            ha="left",
            va="top",
            fontsize=fontsize,
            color=color,
            zorder=4,
        )


def _build_rc_overrides(style: DiagramStyle) -> dict[str, object]:
    """Retorna o dicionário de rcParams isolado (sem poluir o estado global)."""
    return {
        "font.family": "serif",
        "font.serif": list(style.font_serif),
        "mathtext.fontset": style.mathtext_fontset,
        "text.usetex": style.use_tex,
        "svg.fonttype": style.svg_fonttype,
        "svg.hashsalt": "iterative-methods-flow-v1",
        "pdf.fonttype": style.pdf_fonttype,
        "ps.fonttype": 42,
        "figure.facecolor": style.bg_white,
        "axes.facecolor": style.bg_white,
        "savefig.facecolor": style.bg_white,
        "savefig.edgecolor": "none",
    }


# ---------------------------------------------------------------------------
# Cotas verticais exatas (em polegadas, calculadas a partir da base)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _VerticalLayout:
    """Cotas verticais pré-verificadas para garantir respiro sem sobreposição."""

    fig_h: float
    caption_top: float
    bottom_rule: float
    b5_y: float
    b5_h: float
    b4_y: float
    b4_h: float
    b3_y: float
    b3_h: float
    b2_y: float
    b2_h: float
    b1_y: float
    b1_h: float
    header_sub_rule: float
    header_top_rule: float


def _compute_vertical_layout(show_caption: bool) -> _VerticalLayout:
    """Calcula de baixo para cima cada faixa com espaçamentos rigorosos."""
    if show_caption:
        bottom_margin = 0.20
        caption_h = 0.62
        caption_gap = 0.12
        bottom_rule = bottom_margin + caption_h + caption_gap
        caption_top = bottom_rule - caption_gap
        b5_y = bottom_rule + 0.20
    else:
        bottom_rule = 0.22
        caption_top = 0.0
        b5_y = bottom_rule + 0.18

    b5_h = 2.02  # Jacobi & Gauss-Seidel (matricial + escalar com somatórios amplos)
    gap_45 = 0.40  # forquilha de instanciação
    b4_y = b5_y + b5_h + gap_45
    b4_h = 1.24  # Decomposição geral + D - L - U com miniaturas matriciais
    gap_34 = 0.36  # conector regra de refinamento -> decomposição
    b3_y = b4_y + b4_h + gap_34
    b3_h = 1.32  # Sequência iterativa + critério de parada + horizonte assintótico
    gap_23 = 0.46  # conector Iterativos -> Sequência (e término de Diretos)
    b2_y = b3_y + b3_h + gap_23
    b2_h = 1.14  # Bifurcação: Diretos vs Iterativos
    gap_12 = 0.42  # forquilha de Ax = b
    b1_y = b2_y + b2_h + gap_12
    b1_h = 0.78  # Problema alvo Ax = b
    header_sub_rule = b1_y + b1_h + 0.24
    header_top_rule = header_sub_rule + 0.27
    fig_h = header_top_rule + 0.22

    return _VerticalLayout(
        fig_h=fig_h,
        caption_top=caption_top,
        bottom_rule=bottom_rule,
        b5_y=b5_y,
        b5_h=b5_h,
        b4_y=b4_y,
        b4_h=b4_h,
        b3_y=b3_y,
        b3_h=b3_h,
        b2_y=b2_y,
        b2_h=b2_h,
        b1_y=b1_y,
        b1_h=b1_h,
        header_sub_rule=header_sub_rule,
        header_top_rule=header_top_rule,
    )


def build_diagram_figure(
    *,
    show_caption: bool = True,
    caption: str | None = None,
    splitting_notation: Literal["BC", "MN"] = "BC",
    style: DiagramStyle = DEFAULT_STYLE,
) -> Figure:
    """Constrói e retorna a figura Matplotlib do fluxograma conceitual.

    Parâmetros
    ----------
    show_caption : bool, opcional
        Se True (padrão), inclui a legenda editorial *Figura 1.* no rodapé.
        Defina como False ao reutilizar o PDF dentro de ``\\begin{figure}``
        com ``\\caption{...}`` nativo em LaTeX.
    caption : str | None, opcional
        Texto customizado da legenda (aceita mathtext/LaTeX). Quando None,
        emprega a legenda padrão coerente com ``splitting_notation``.
    splitting_notation : {'BC', 'MN'}, opcional
        Convenção algébrica da partição linear geral:
        - ``'BC'`` (padrão): $A = B - C$, conforme as lâminas da disciplina.
        - ``'MN'``: $A = M - N$, notação alternativa recorrente na literatura.
    style : DiagramStyle, opcional
        Paleta monocromática, espessuras e parâmetros tipográficos.
    """
    if splitting_notation not in ("BC", "MN"):
        raise ValueError("splitting_notation deve ser 'BC' ou 'MN'.")

    sp_lhs, sp_rhs = ("B", "C") if splitting_notation == "BC" else ("M", "N")
    alt_note = (
        r"notação alternativa na literatura: $A = M - N$ ($M$ invertível)"
        if splitting_notation == "BC"
        else r"notação das lâminas: $A = B - C$ ($B$ invertível)"
    )

    rc_overrides = _build_rc_overrides(style)

    W = style.fig_width
    ly = _compute_vertical_layout(show_caption=show_caption)
    H = ly.fig_h

    with plt.rc_context(rc_overrides):
        fig = plt.figure(figsize=(W, H), dpi=150, facecolor=style.bg_white)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, W)
        ax.set_ylim(0.0, H)
        ax.set_aspect("equal")
        ax.axis("off")

        # Fundo branco explícito no SVG/PDF (preserva contraste em tema escuro)
        ax.add_patch(
            Rectangle(
                (0.0, 0.0),
                W,
                H,
                facecolor=style.bg_white,
                edgecolor="none",
                zorder=0,
            )
        )

        # Grade horizontal principal (em polegadas)
        x_margin_l = 0.24
        x_stage_r = 1.24
        x_left = 1.44
        x_right = 9.36
        main_w = x_right - x_left  # 7.92 in
        x_mid = 0.5 * (x_left + x_right)  # 5.40 in

        # -------------------------------------------------------------------
        # Cabeçalho editorial minimalista (estilo periódico 1980–1990)
        # -------------------------------------------------------------------
        ax.plot(
            [x_margin_l, x_right],
            [ly.header_top_rule, ly.header_top_rule],
            color=style.ink_black,
            linewidth=0.90,
            solid_capstyle="butt",
        )
        y_hdr_mid = 0.5 * (ly.header_top_rule + ly.header_sub_rule)
        ax.text(
            x_margin_l,
            y_hdr_mid,
            "SISTEMAS LINEARES   ·   TRANSIÇÃO DE MÉTODOS DIRETOS PARA ITERATIVOS",
            ha="left",
            va="center",
            fontsize=7.3,
            fontweight="bold",
            color=style.ink_dark,
        )
        ax.text(
            x_right,
            y_hdr_mid,
            "Decomposições de A: Jacobi e Gauss–Seidel",
            ha="right",
            va="center",
            fontsize=7.4,
            fontstyle="italic",
            color=style.ink_light,
        )
        ax.plot(
            [x_margin_l, x_right],
            [ly.header_sub_rule, ly.header_sub_rule],
            color=style.rule_subtle,
            linewidth=style.lw_hairline,
            solid_capstyle="butt",
        )

        # -------------------------------------------------------------------
        # FAIXA I — Problema Alvo: Ax = b
        # -------------------------------------------------------------------
        b1_w = 4.20
        b1_x = x_mid - b1_w / 2.0

        _draw_stage_label(
            ax, x_stage_r, ly.b1_y + ly.b1_h / 2.0, "I", "PROBLEMA", "sistema alvo", style
        )
        _draw_box(
            ax,
            b1_x,
            ly.b1_y,
            b1_w,
            ly.b1_h,
            edge=style.ink_black,
            lw=style.lw_primary,
            top_lw=style.lw_accent,
        )
        ax.text(
            x_mid,
            ly.b1_y + ly.b1_h - 0.145,
            "PROBLEMA ALVO",
            ha="center",
            va="center",
            fontsize=6.9,
            fontweight="bold",
            color=style.ink_muted,
        )
        ax.text(
            x_mid,
            ly.b1_y + 0.39,
            r"$A\mathbf{x} = \mathbf{b}$",
            ha="center",
            va="center",
            fontsize=14.2,
            color=style.ink_black,
        )
        ax.text(
            x_mid,
            ly.b1_y + 0.14,
            r"$A \in \mathbb{R}^{n \times n}$ invertível,   $a_{ii} \neq 0$,   $\mathbf{b} \in \mathbb{R}^n$",
            ha="center",
            va="center",
            fontsize=8.0,
            color=style.ink_muted,
        )

        # -------------------------------------------------------------------
        # FAIXA II — Bifurcação Conceitual (Diretos vs. Iterativos)
        # -------------------------------------------------------------------
        dir_w = 3.12
        gap_2 = 0.60
        itr_w = main_w - dir_w - gap_2  # 4.20 in

        dir_x = x_left
        dir_cx = dir_x + dir_w / 2.0  # 3.00 in
        itr_x = dir_x + dir_w + gap_2  # 5.16 in
        itr_cx = itr_x + itr_w / 2.0  # 7.26 in

        _draw_stage_label(
            ax, x_stage_r, ly.b2_y + ly.b2_h / 2.0, "II", "PARADIGMA", "bifurcação", style
        )

        # Forquilha ortogonal saindo de Ax = b
        y_fork_1 = ly.b1_y - 0.21
        ax.plot(
            [x_mid, x_mid],
            [ly.b1_y, y_fork_1],
            color=style.ink_black,
            linewidth=style.lw_arrow,
            solid_capstyle="butt",
        )
        _draw_polyline_arrow(
            ax,
            [(x_mid, y_fork_1), (dir_cx, y_fork_1), (dir_cx, ly.b2_y + ly.b2_h)],
            color=style.ink_light,
            lw=style.lw_arrow_sub,
            mutation_scale=8.2,
        )
        _draw_polyline_arrow(
            ax,
            [(x_mid, y_fork_1), (itr_cx, y_fork_1), (itr_cx, ly.b2_y + ly.b2_h)],
            color=style.ink_black,
            lw=style.lw_arrow,
            mutation_scale=8.8,
        )
        ax.text(
            0.5 * (dir_cx + x_mid),
            y_fork_1 + 0.055,
            "resolução finita",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontstyle="italic",
            color=style.ink_light,
        )
        ax.text(
            0.5 * (x_mid + itr_cx),
            y_fork_1 + 0.055,
            "refinamento sucessivo",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontstyle="italic",
            color=style.ink_dark,
        )

        # --- Bloco Esquerdo: Métodos Diretos ---
        _draw_box(
            ax,
            dir_x,
            ly.b2_y,
            dir_w,
            ly.b2_h,
            edge=style.ink_light,
            lw=style.lw_secondary,
            top_lw=0.95,
            top_color=style.ink_muted,
        )
        ax.text(
            dir_x + 0.15,
            ly.b2_y + ly.b2_h - 0.18,
            "Métodos Diretos",
            ha="left",
            va="center",
            fontsize=9.7,
            fontweight="bold",
            color=style.ink_dark,
        )
        ax.text(
            dir_x + 0.15,
            ly.b2_y + ly.b2_h - 0.34,
            r"ex.: Eliminação de Gauss, fatorações $LU$ e Cholesky",
            ha="left",
            va="center",
            fontsize=7.35,
            fontstyle="italic",
            color=style.ink_light,
        )
        ax.plot(
            [dir_x + 0.14, dir_x + dir_w - 0.14],
            [ly.b2_y + ly.b2_h - 0.445, ly.b2_y + ly.b2_h - 0.445],
            color=style.rule_subtle,
            linewidth=style.lw_hairline,
        )
        direct_items = [
            "–  Solução exata em número finito de passos",
            "–  Sujeita a arredondamento em ponto flutuante",
            "–  Sem sequência iterativa assintótica",
        ]
        for idx, line in enumerate(direct_items):
            ax.text(
                dir_x + 0.15,
                ly.b2_y + 0.525 - idx * 0.18,
                line,
                ha="left",
                va="center",
                fontsize=7.7,
                color=style.ink_muted,
            )

        # Marcador terminal sob Métodos Diretos (encerra sem limite k -> inf)
        y_term_bar = ly.b2_y - 0.165
        ax.plot(
            [dir_cx, dir_cx],
            [ly.b2_y, y_term_bar],
            color=style.ink_light,
            linewidth=style.lw_hairline,
            linestyle=(0, (2.4, 2.0)),
        )
        ax.plot(
            [dir_cx - 0.14, dir_cx + 0.14],
            [y_term_bar, y_term_bar],
            color=style.ink_light,
            linewidth=0.80,
            solid_capstyle="butt",
        )
        ax.text(
            dir_cx,
            y_term_bar - 0.045,
            r"término direto: $\hat{\mathbf{x}} \approx \mathbf{x}$ (custo típico $\mathcal{O}(n^3)$)",
            ha="center",
            va="top",
            fontsize=6.9,
            fontstyle="italic",
            color=style.ink_light,
        )

        # Seta horizontal discreta de transição conceitual (Diretos -> Iterativos)
        y_trans = ly.b2_y + ly.b2_h * 0.50
        _draw_arrow(
            ax,
            (dir_x + dir_w + 0.06, y_trans),
            (itr_x - 0.06, y_trans),
            color=style.rule_mid,
            lw=0.58,
            linestyle=(0, (2.8, 2.2)),
            mutation_scale=7.5,
        )
        ax.text(
            dir_x + dir_w + gap_2 / 2.0,
            y_trans + 0.065,
            "transição",
            ha="center",
            va="bottom",
            fontsize=6.55,
            fontstyle="italic",
            color=style.ink_light,
        )
        ax.text(
            dir_x + dir_w + gap_2 / 2.0,
            y_trans - 0.075,
            "alternativa",
            ha="center",
            va="top",
            fontsize=6.35,
            fontstyle="italic",
            color=style.ink_light,
        )

        # --- Bloco Direito: Métodos Iterativos (ramo principal) ---
        _draw_box(
            ax,
            itr_x,
            ly.b2_y,
            itr_w,
            ly.b2_h,
            edge=style.ink_black,
            lw=style.lw_primary,
            top_lw=style.lw_accent,
        )
        ax.text(
            itr_x + 0.16,
            ly.b2_y + ly.b2_h - 0.18,
            "Métodos Iterativos",
            ha="left",
            va="center",
            fontsize=9.8,
            fontweight="bold",
            color=style.ink_black,
        )
        ax.text(
            itr_x + 0.16,
            ly.b2_y + ly.b2_h - 0.34,
            "menor uso de memória; adequados a matrizes grandes e esparsas",
            ha="left",
            va="center",
            fontsize=7.35,
            fontstyle="italic",
            color=style.ink_muted,
        )
        ax.plot(
            [itr_x + 0.15, itr_x + itr_w - 0.15],
            [ly.b2_y + ly.b2_h - 0.445, ly.b2_y + ly.b2_h - 0.445],
            color=style.rule_subtle,
            linewidth=style.lw_hairline,
        )
        iter_items = [
            r"–  Partem de uma aproximação inicial (chute inicial) $\mathbf{x}^{(0)} \in \mathbb{R}^n$",
            r"–  Geram sequência $\mathbf{x}^{(0)}, \mathbf{x}^{(1)}, \mathbf{x}^{(2)}, \ldots, \mathbf{x}^{(k)}$ por refinamento",
            r"–  Usam a aproximação atual $\mathbf{x}^{(k)}$ para produzir $\mathbf{x}^{(k+1)}$ melhor",
        ]
        for idx, line in enumerate(iter_items):
            ax.text(
                itr_x + 0.16,
                ly.b2_y + 0.525 - idx * 0.18,
                line,
                ha="left",
                va="center",
                fontsize=7.7,
                color=style.ink_dark,
            )

        # -------------------------------------------------------------------
        # FAIXA III — Sequência Iterativa, Critério de Parada e Convergência
        # -------------------------------------------------------------------
        seq_w = 5.06
        gap_3 = 0.44
        lim_w = main_w - seq_w - gap_3  # 2.42 in

        seq_x = x_left
        lim_x = seq_x + seq_w + gap_3  # 6.94 in
        lim_cx = lim_x + lim_w / 2.0  # 8.15 in

        _draw_stage_label(
            ax,
            x_stage_r,
            ly.b3_y + ly.b3_h / 2.0,
            "III",
            "SEQUÊNCIA",
            "e convergência",
            style,
        )

        # Conector ortogonal exclusivo de Métodos Iterativos -> Faixa III
        # Entra à direita do marcador terminal de Métodos Diretos, sem cruzamentos.
        y_spine_23 = ly.b3_y + ly.b3_h + 0.21
        x_entry_seq = seq_x + 3.12  # ~4.56 in (livre sob a lacuna e à direita de dir_cx)
        _draw_polyline_arrow(
            ax,
            [
                (itr_cx, ly.b2_y),
                (itr_cx, y_spine_23),
                (x_entry_seq, y_spine_23),
                (x_entry_seq, ly.b3_y + ly.b3_h),
            ],
            color=style.ink_black,
            lw=style.lw_arrow,
            mutation_scale=8.8,
        )
        ax.text(
            0.5 * (x_entry_seq + itr_cx),
            y_spine_23 + 0.05,
            r"inicia em $\mathbf{x}^{(0)}$ e gera a sequência",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontstyle="italic",
            color=style.ink_dark,
        )

        # --- Sub-bloco Esquerdo: Sequência x^(0) -> ... -> x^(k+1) + parada ---
        _draw_box(
            ax,
            seq_x,
            ly.b3_y,
            seq_w,
            ly.b3_h,
            edge=style.ink_black,
            lw=style.lw_primary,
            top_lw=style.lw_accent,
        )
        ax.text(
            seq_x + 0.15,
            ly.b3_y + ly.b3_h - 0.15,
            "SEQUÊNCIA DE APROXIMAÇÕES E CRITÉRIO DE PARADA",
            ha="left",
            va="center",
            fontsize=6.8,
            fontweight="bold",
            color=style.ink_muted,
        )

        y_node = ly.b3_y + 0.80
        node_h = 0.29
        node_specs = [
            (seq_x + 0.45, 0.50, r"$\mathbf{x}^{(0)}$"),
            (seq_x + 1.21, 0.50, r"$\mathbf{x}^{(1)}$"),
            (seq_x + 1.97, 0.50, r"$\mathbf{x}^{(2)}$"),
            (seq_x + 3.22, 0.50, r"$\mathbf{x}^{(k)}$"),
            (seq_x + 4.44, 0.62, r"$\mathbf{x}^{(k+1)}$"),
        ]
        for cx_n, nw, label_n in node_specs:
            _draw_box(
                ax,
                cx_n - nw / 2.0,
                y_node - node_h / 2.0,
                nw,
                node_h,
                edge=style.ink_black,
                lw=0.65,
            )
            ax.text(
                cx_n,
                y_node,
                label_n,
                ha="center",
                va="center",
                fontsize=9.3,
                color=style.ink_black,
            )

        ax.text(
            node_specs[0][0],
            y_node + node_h / 2.0 + 0.04,
            "chute inicial",
            ha="center",
            va="bottom",
            fontsize=6.3,
            fontstyle="italic",
            color=style.ink_light,
        )

        # Setas entre iterados
        _draw_arrow(
            ax,
            (node_specs[0][0] + 0.25, y_node),
            (node_specs[1][0] - 0.25, y_node),
            lw=0.70,
            mutation_scale=7.4,
        )
        _draw_arrow(
            ax,
            (node_specs[1][0] + 0.25, y_node),
            (node_specs[2][0] - 0.25, y_node),
            lw=0.70,
            mutation_scale=7.4,
        )
        x_dots = 0.5 * (node_specs[2][0] + 0.25 + node_specs[3][0] - 0.25)
        ax.plot(
            [node_specs[2][0] + 0.25, x_dots - 0.17],
            [y_node, y_node],
            color=style.ink_black,
            linewidth=0.65,
        )
        ax.text(
            x_dots,
            y_node,
            r"$\cdots$",
            ha="center",
            va="center",
            fontsize=11.0,
            color=style.ink_dark,
        )
        _draw_arrow(
            ax,
            (x_dots + 0.17, y_node),
            (node_specs[3][0] - 0.25, y_node),
            lw=0.70,
            mutation_scale=7.4,
        )

        # Seta destacada de refinamento x^(k) -> x^(k+1)
        x_phi_l = node_specs[3][0] + 0.25
        x_phi_r = node_specs[4][0] - 0.31
        x_phi_mid = 0.5 * (x_phi_l + x_phi_r)  # 5.26 in
        _draw_arrow(
            ax,
            (x_phi_l, y_node),
            (x_phi_r, y_node),
            lw=0.95,
            mutation_scale=8.4,
        )
        ax.text(
            x_phi_mid,
            y_node + 0.06,
            "refinamento",
            ha="center",
            va="bottom",
            fontsize=6.4,
            fontstyle="italic",
            color=style.ink_dark,
        )

        # Caixa do critério de parada (tolerância prática)
        chk_w = 3.58
        chk_h = 0.30
        chk_x = seq_x + 1.12
        chk_y = ly.b3_y + 0.14
        chk_cy = chk_y + chk_h / 2.0
        _draw_box(
            ax,
            chk_x,
            chk_y,
            chk_w,
            chk_h,
            edge=style.ink_muted,
            lw=0.58,
            facecolor=style.matrix_bg,
        )
        ax.text(
            chk_x + chk_w / 2.0,
            chk_cy,
            r"Parada ($\epsilon > 0$):  $\|\mathbf{x}^{(k+1)} - \mathbf{x}^{(k)}\|_\infty \leq \epsilon$  ou  $\|\mathbf{b} - A\mathbf{x}^{(k+1)}\| < \epsilon$",
            ha="center",
            va="center",
            fontsize=6.9,
            color=style.ink_dark,
        )

        # Descida direta x^(k+1) -> topo da caixa de parada
        x_k1 = node_specs[4][0]
        _draw_arrow(
            ax,
            (x_k1, y_node - node_h / 2.0),
            (x_k1, chk_y + chk_h),
            color=style.ink_muted,
            lw=0.64,
            mutation_scale=7.2,
        )

        # Laço de realimentação: saída à esquerda ("não: k <- k + 1") -> x^(k)
        x_k_cx = node_specs[3][0]
        x_loop_l = seq_x + 0.84
        y_loop_mid = ly.b3_y + 0.54
        _draw_polyline_arrow(
            ax,
            [
                (chk_x, chk_cy),
                (x_loop_l, chk_cy),
                (x_loop_l, y_loop_mid),
                (x_k_cx, y_loop_mid),
                (x_k_cx, y_node - node_h / 2.0),
            ],
            color=style.ink_muted,
            lw=0.60,
            linestyle=(0, (3.0, 2.0)),
            mutation_scale=7.0,
        )
        ax.text(
            x_loop_l - 0.06,
            0.5 * (chk_cy + y_loop_mid),
            "não\n" + r"$k \leftarrow k+1$",
            ha="right",
            va="center",
            fontsize=6.15,
            fontstyle="italic",
            color=style.ink_light,
            linespacing=1.18,
        )

        # Conexões contínuas e rastreáveis entre Sequência e Horizonte Assintótico
        # 1. Horizonte assintótico k -> infinito saindo diretamente de x^(k+1)
        _draw_arrow(
            ax,
            (x_k1 + 0.31, y_node),
            (lim_x, y_node),
            color=style.ink_black,
            lw=0.78,
            linestyle=(0, (3.6, 2.2)),
            mutation_scale=8.2,
            zorder=4.0,
        )
        ax.text(
            seq_x + seq_w + gap_3 / 2.0,
            y_node + 0.055,
            r"$k \to \infty$",
            ha="center",
            va="bottom",
            fontsize=7.15,
            color=style.ink_dark,
        )
        # 2. Parada prática ("sim") saindo diretamente da caixa de parada
        _draw_arrow(
            ax,
            (chk_x + chk_w, chk_cy),
            (lim_x, chk_cy),
            color=style.ink_muted,
            lw=0.64,
            mutation_scale=7.2,
            zorder=4.0,
        )
        ax.text(
            seq_x + seq_w + gap_3 / 2.0,
            chk_cy + 0.045,
            "sim",
            ha="center",
            va="bottom",
            fontsize=6.55,
            fontstyle="italic",
            color=style.ink_muted,
        )

        # --- Sub-bloco Direito: Horizonte Assintótico ---
        _draw_box(
            ax,
            lim_x,
            ly.b3_y,
            lim_w,
            ly.b3_h,
            edge=style.ink_black,
            lw=style.lw_secondary,
            top_lw=style.lw_accent,
            linestyle=(0, (4.0, 2.2)),
        )
        ax.plot(
            [lim_x, lim_x + lim_w],
            [ly.b3_y + ly.b3_h - 0.032, ly.b3_y + ly.b3_h - 0.032],
            color=style.ink_black,
            linewidth=0.45,
            solid_capstyle="butt",
        )
        ax.text(
            lim_cx,
            ly.b3_y + ly.b3_h - 0.16,
            "HORIZONTE ASSINTÓTICO",
            ha="center",
            va="center",
            fontsize=6.65,
            fontweight="bold",
            color=style.ink_muted,
        )
        ax.text(
            lim_cx,
            ly.b3_y + 0.80,
            r"$\lim_{k \to \infty}\,\mathbf{x}^{(k)} = \mathbf{x}$",
            ha="center",
            va="center",
            fontsize=11.4,
            color=style.ink_black,
        )
        ax.text(
            lim_cx,
            ly.b3_y + 0.49,
            r"$\mathbf{e}^{(k)} = \mathbf{x} - \mathbf{x}^{(k)} \to \mathbf{0} \;\Longleftrightarrow\; \rho(R) < 1$",
            ha="center",
            va="center",
            fontsize=7.25,
            color=style.ink_dark,
        )
        ax.plot(
            [lim_x + 0.16, lim_x + lim_w - 0.16],
            [chk_y + chk_h, chk_y + chk_h],
            color=style.rule_subtle,
            linewidth=style.lw_hairline,
        )
        ax.text(
            lim_cx,
            chk_cy,
            r"na prática: aceita-se $\mathbf{x}^{(k+1)} \approx \mathbf{x}$",
            ha="center",
            va="center",
            fontsize=7.0,
            fontstyle="italic",
            color=style.ink_muted,
        )

        # -------------------------------------------------------------------
        # FAIXA IV — Decomposição (Splitting) e Estrutura Aditiva de A
        # -------------------------------------------------------------------
        _draw_stage_label(
            ax,
            x_stage_r,
            ly.b4_y + ly.b4_h / 2.0,
            "IV",
            "DECOMPOSIÇÃO",
            "estrutura de A",
            style,
        )

        # Conector vertical central da regra de refinamento -> Decomposição de A
        _draw_arrow(
            ax,
            (x_mid, ly.b3_y),
            (x_mid, ly.b4_y + ly.b4_h),
            color=style.ink_black,
            lw=style.lw_arrow,
            mutation_scale=8.8,
        )
        ax.text(
            x_mid + 0.10,
            0.5 * (ly.b3_y + ly.b4_y + ly.b4_h),
            "regra de refinamento construída via decomposição de A",
            ha="left",
            va="center",
            fontsize=7.2,
            fontstyle="italic",
            color=style.ink_dark,
        )

        _draw_box(
            ax,
            x_left,
            ly.b4_y,
            main_w,
            ly.b4_h,
            edge=style.ink_black,
            lw=style.lw_primary,
            top_lw=style.lw_accent,
        )

        # Divisória vertical interna entre Partição Geral e A = D - L - U
        x_div4 = x_left + 3.82  # esquerda: 3.82 in | direita: 4.10 in
        ax.plot(
            [x_div4, x_div4],
            [ly.b4_y + 0.13, ly.b4_y + ly.b4_h - 0.13],
            color=style.rule_subtle,
            linewidth=0.52,
        )

        # --- Metade Esquerda: Partição linear geral ---
        cx_4l = 0.5 * (x_left + x_div4)
        ax.text(
            cx_4l,
            ly.b4_y + ly.b4_h - 0.155,
            "PARTIÇÃO LINEAR GERAL (LÂMINAS)",
            ha="center",
            va="center",
            fontsize=6.8,
            fontweight="bold",
            color=style.ink_muted,
        )
        ax.text(
            cx_4l,
            ly.b4_y + 0.79,
            rf"$A = {sp_lhs} - {sp_rhs}$     (${sp_lhs}$ invertível)",
            ha="center",
            va="center",
            fontsize=10.4,
            color=style.ink_black,
        )
        ax.text(
            cx_4l,
            ly.b4_y + 0.46,
            rf"${sp_lhs}\,\mathbf{{x}}^{{(k+1)}} = {sp_rhs}\,\mathbf{{x}}^{{(k)}} + \mathbf{{b}}"
            rf"\;\;\Longrightarrow\;\;"
            rf"\mathbf{{x}}^{{(k+1)}} = R\,\mathbf{{x}}^{{(k)}} + {sp_lhs}^{{-1}}\mathbf{{b}}$",
            ha="center",
            va="center",
            fontsize=8.35,
            color=style.ink_dark,
        )
        ax.text(
            cx_4l,
            ly.b4_y + 0.165,
            rf"matriz de iteração: $R = {sp_lhs}^{{-1}}{sp_rhs}$   ·   " + alt_note,
            ha="center",
            va="center",
            fontsize=6.45,
            fontstyle="italic",
            color=style.ink_light,
        )

        # --- Metade Direita: Decomposição aditiva estrutural A = D - L - U ---
        cx_4r = 0.5 * (x_div4 + x_right)
        ax.text(
            cx_4r,
            ly.b4_y + ly.b4_h - 0.155,
            "DECOMPOSIÇÃO ADITIVA ESTRUTURAL ÚNICA",
            ha="center",
            va="center",
            fontsize=6.8,
            fontweight="bold",
            color=style.ink_muted,
        )

        # Equação visual com miniaturas matriciais n x n (alto data-ink)
        g_size = 0.42
        g_y = ly.b4_y + 0.68
        g_step = 0.84
        g_xs = [cx_4r - 1.5 * g_step, cx_4r - 0.5 * g_step, cx_4r + 0.5 * g_step, cx_4r + 1.5 * g_step]

        _draw_matrix_glyph(ax, g_xs[0], g_y, g_size, kind="full", style=style, label=r"$A$")
        _draw_matrix_glyph(ax, g_xs[1], g_y, g_size, kind="diag", style=style, label=r"$D$")
        _draw_matrix_glyph(ax, g_xs[2], g_y, g_size, kind="lower", style=style, label=r"$L$")
        _draw_matrix_glyph(ax, g_xs[3], g_y, g_size, kind="upper", style=style, label=r"$U$")

        for op_x, op_sym in [
            (0.5 * (g_xs[0] + g_xs[1]), r"$=$"),
            (0.5 * (g_xs[1] + g_xs[2]), r"$-$"),
            (0.5 * (g_xs[2] + g_xs[3]), r"$-$"),
        ]:
            ax.text(
                op_x,
                g_y,
                op_sym,
                ha="center",
                va="center",
                fontsize=10.5,
                color=style.ink_black,
            )

        ax.text(
            cx_4r,
            ly.b4_y + 0.165,
            r"$D = \mathrm{diag}(a_{11},\ldots,a_{nn})$   ·   $-L$: estrit. triang. inf.   ·   $-U$: estrit. triang. sup.",
            ha="center",
            va="center",
            fontsize=6.85,
            color=style.ink_muted,
        )

        # -------------------------------------------------------------------
        # FAIXA V — Instanciação: Método de Jacobi e Método de Gauss–Seidel
        # -------------------------------------------------------------------
        gap_5 = 0.40
        card_w = (main_w - gap_5) / 2.0  # 3.76 in
        jac_x = x_left
        jac_cx = jac_x + card_w / 2.0  # 3.32 in
        gs_x = jac_x + card_w + gap_5  # 5.60 in
        gs_cx = gs_x + card_w / 2.0  # 7.48 in

        _draw_stage_label(
            ax,
            x_stage_r,
            ly.b5_y + ly.b5_h / 2.0,
            "V",
            "ESQUEMAS",
            "lâminas clássicas",
            style,
        )

        # Forquilha ortogonal de instanciação
        y_fork_2 = ly.b4_y - 0.19
        ax.plot(
            [x_mid, x_mid],
            [ly.b4_y, y_fork_2],
            color=style.ink_black,
            linewidth=style.lw_arrow,
            solid_capstyle="butt",
        )
        _draw_polyline_arrow(
            ax,
            [(x_mid, y_fork_2), (jac_cx, y_fork_2), (jac_cx, ly.b5_y + ly.b5_h)],
            color=style.ink_black,
            lw=style.lw_arrow,
            mutation_scale=8.6,
        )
        _draw_polyline_arrow(
            ax,
            [(x_mid, y_fork_2), (gs_cx, y_fork_2), (gs_cx, ly.b5_y + ly.b5_h)],
            color=style.ink_black,
            lw=style.lw_arrow,
            mutation_scale=8.6,
        )
        ax.text(
            0.5 * (jac_cx + x_mid),
            y_fork_2 + 0.048,
            rf"${sp_lhs} = D,\;\; {sp_rhs} = L + U$",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color=style.ink_dark,
        )
        ax.text(
            0.5 * (x_mid + gs_cx),
            y_fork_2 + 0.048,
            rf"${sp_lhs} = D - L,\;\; {sp_rhs} = U$",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color=style.ink_dark,
        )

        # --- Cartão Esquerdo: Método de Jacobi ---
        _draw_scheme_card(
            ax=ax,
            x=jac_x,
            y=ly.b5_y,
            w=card_w,
            h=ly.b5_h,
            title="Método de Jacobi",
            tag="1845 · atualização simultânea",
            partition_tex=rf"${sp_lhs} = D, \quad {sp_rhs} = D - A = L + U$",
            iter_mat_tex=r"$R_J = D^{-1}(L + U) = D^{-1}(D - A)$",
            matrix_eq_tex=r"$\mathbf{x}^{(k+1)} = D^{-1}\left[(L + U)\mathbf{x}^{(k)} + \mathbf{b}\right]$",
            scalar_eq_tex=(
                r"$x_i^{(k+1)} = \dfrac{1}{a_{ii}}"
                r"\left(b_i - \sum_{j=1,\; j \neq i}^{n} a_{ij}\,x_j^{(k)}\right)$"
            ),
            footer_note=r"Emprega somente $\mathbf{x}^{(k)}$; componentes independentes no passo $k$.",
            lhs_kind="diag",
            rhs_kind="offdiag",
            lhs_label=rf"${sp_lhs}$",
            rhs_label=rf"${sp_rhs}$",
            style=style,
        )

        # --- Cartão Direito: Método de Gauss–Seidel ---
        _draw_scheme_card(
            ax=ax,
            x=gs_x,
            y=ly.b5_y,
            w=card_w,
            h=ly.b5_h,
            title="Método de Gauss–Seidel",
            tag="1819 / 1874 · atualização sequencial",
            partition_tex=rf"${sp_lhs} = D - L, \quad {sp_rhs} = U$",
            iter_mat_tex=r"$R_{GS} = (D - L)^{-1}U$",
            matrix_eq_tex=r"$\mathbf{x}^{(k+1)} = (D - L)^{-1}\left(U\mathbf{x}^{(k)} + \mathbf{b}\right)$",
            scalar_eq_tex=(
                r"$x_i^{(k+1)} = \dfrac{1}{a_{ii}}"
                r"\left(b_i - \sum_{j=1}^{i-1} a_{ij}\,x_j^{(k+1)}"
                r" - \sum_{j=i+1}^{n} a_{ij}\,x_j^{(k)}\right)$"
            ),
            footer_note=r"Reutiliza $x_1^{(k+1)}, \ldots, x_{i-1}^{(k+1)}$ imediatamente na mesma iteração.",
            lhs_kind="diag_lower",
            rhs_kind="upper",
            lhs_label=rf"${sp_lhs}$",
            rhs_label=rf"${sp_rhs}$",
            style=style,
        )

        # -------------------------------------------------------------------
        # Fio inferior e legenda editorial (padrão Figure 1)
        # -------------------------------------------------------------------
        ax.plot(
            [x_margin_l, x_right],
            [ly.bottom_rule, ly.bottom_rule],
            color=style.ink_black,
            linewidth=0.65,
            solid_capstyle="butt",
        )

        if show_caption:
            cap_text = caption if caption is not None else _DEFAULT_CAPTIONS[splitting_notation]
            _draw_wrapped_caption(
                ax,
                x_left=x_margin_l,
                y_top=ly.caption_top,
                max_width_in=x_right - x_margin_l,
                text=cap_text,
                fontsize=7.85,
                color=style.ink_dark,
                line_spacing=1.38,
            )

        return fig


def _draw_scheme_card(
    *,
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    tag: str,
    partition_tex: str,
    iter_mat_tex: str,
    matrix_eq_tex: str,
    scalar_eq_tex: str,
    footer_note: str,
    lhs_kind: Literal["diag", "diag_lower"],
    rhs_kind: Literal["offdiag", "upper"],
    lhs_label: str,
    rhs_label: str,
    style: DiagramStyle,
) -> None:
    """Desenha um bloco editorial simétrico para Jacobi ou Gauss–Seidel."""
    _draw_box(
        ax,
        x,
        y,
        w,
        h,
        edge=style.ink_black,
        lw=style.lw_primary,
        top_lw=style.lw_accent,
    )

    # Cabeçalho do bloco
    y_hdr = y + h - 0.195
    ax.text(
        x + 0.16,
        y_hdr,
        title,
        ha="left",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color=style.ink_black,
    )
    ax.text(
        x + w - 0.16,
        y_hdr,
        tag,
        ha="right",
        va="center",
        fontsize=6.85,
        fontstyle="italic",
        color=style.ink_light,
    )
    ax.plot(
        [x + 0.14, x + w - 0.14],
        [y + h - 0.35, y + h - 0.35],
        color=style.rule_mid,
        linewidth=style.lw_hairline,
    )

    # Linha superior: partição & matriz de iteração alinhadas tabularmente + miniaturas B | C
    x_val = x + 0.76
    ax.text(
        x + 0.16,
        y + h - 0.525,
        "Partição:",
        ha="left",
        va="center",
        fontsize=7.7,
        fontweight="bold",
        color=style.ink_dark,
    )
    ax.text(
        x_val,
        y + h - 0.525,
        partition_tex,
        ha="left",
        va="center",
        fontsize=7.8,
        color=style.ink_dark,
    )
    ax.text(
        x + 0.16,
        y + h - 0.725,
        "Iteração:",
        ha="left",
        va="center",
        fontsize=7.7,
        fontweight="bold",
        color=style.ink_dark,
    )
    ax.text(
        x_val,
        y + h - 0.725,
        iter_mat_tex,
        ha="left",
        va="center",
        fontsize=7.7,
        color=style.ink_dark,
    )

    # Miniaturas matriciais B (escuro, LHS invertível) e C (claro, RHS)
    ms = 0.255
    my = y + h - 0.585
    mx_r = x + w - 0.28
    mx_l = mx_r - 0.38
    _draw_matrix_glyph(
        ax,
        mx_l,
        my,
        ms,
        kind=lhs_kind,
        style=style,
        label=lhs_label,
        label_fontsize=6.4,
        diag_color=style.ink_black,
        lower_color=style.matrix_dark,
    )
    ax.plot(
        [0.5 * (mx_l + mx_r), 0.5 * (mx_l + mx_r)],
        [my - ms * 0.62, my + ms * 0.62],
        color=style.rule_subtle,
        linewidth=0.38,
    )
    _draw_matrix_glyph(
        ax,
        mx_r,
        my,
        ms,
        kind=rhs_kind,
        style=style,
        label=rhs_label,
        label_fontsize=6.4,
        lower_color=style.matrix_light,
        upper_color=style.matrix_light,
    )

    # Separador fino antes das equações
    ax.plot(
        [x + 0.14, x + w - 0.14],
        [y + h - 0.895, y + h - 0.895],
        color=style.rule_subtle,
        linewidth=style.lw_hairline,
        linestyle=(0, (2.5, 2.0)),
    )

    # Forma matricial
    ax.text(
        x + 0.16,
        y + 0.995,
        "Forma matricial:",
        ha="left",
        va="center",
        fontsize=6.9,
        fontstyle="italic",
        color=style.ink_light,
    )
    ax.text(
        x + w / 2.0,
        y + 0.81,
        matrix_eq_tex,
        ha="center",
        va="center",
        fontsize=9.3,
        color=style.ink_black,
    )

    # Forma escalar (por componentes)
    ax.text(
        x + 0.16,
        y + 0.615,
        r"Forma escalar ($i = 1, \ldots, n$):",
        ha="left",
        va="center",
        fontsize=6.9,
        fontstyle="italic",
        color=style.ink_light,
    )
    ax.text(
        x + w / 2.0,
        y + 0.395,
        scalar_eq_tex,
        ha="center",
        va="center",
        fontsize=8.55,
        color=style.ink_dark,
    )

    # Rodapé interpretativo discreto
    ax.plot(
        [x + 0.14, x + w - 0.14],
        [y + 0.19, y + 0.19],
        color=style.rule_subtle,
        linewidth=0.35,
    )
    ax.text(
        x + w / 2.0,
        y + 0.095,
        footer_note,
        ha="center",
        va="center",
        fontsize=6.75,
        fontstyle="italic",
        color=style.ink_muted,
    )


# ---------------------------------------------------------------------------
# Persistência (sobrescrita a cada execução) e exibição em notebook
# ---------------------------------------------------------------------------

def _is_ipython_notebook() -> bool:
    """Detecta se o código está executando em kernel interativo Jupyter/IPython."""
    try:
        from IPython import get_ipython  # type: ignore[import-not-found]

        shell = get_ipython()
        return shell is not None and shell.__class__.__name__ == "ZMQInteractiveShell"
    except Exception:
        return False


def _display_svg_inline(svg_path: Path) -> None:
    """Exibe o SVG salvo na célula com fundo branco explícito e ajuste responsivo."""
    from IPython.display import HTML, display  # type: ignore[import-not-found]

    svg_markup = svg_path.read_text(encoding="utf-8")
    # Remove declaração XML inicial para embutir inline de forma limpa em HTML
    if svg_markup.lstrip().startswith("<?xml"):
        svg_markup = svg_markup.split("?>", 1)[1].lstrip()
    if svg_markup.lstrip().startswith("<!DOCTYPE"):
        svg_markup = svg_markup.split(">", 1)[1].lstrip()

    html = (
        "<div style='background:#FFFFFF; padding:8px; display:block; "
        "text-align:center; border:1px solid #E5E5E5;'>"
        "<style>.imd-svg-wrap svg{width:100%;max-width:960px;height:auto;display:block;margin:0 auto;}</style>"
        "<div class='imd-svg-wrap'>"
        f"{svg_markup}"
        "</div></div>"
    )
    display(HTML(html))


def generate_iterative_methods_diagram(
    *,
    output_dir: str | Path = "./figures",
    stem: str = "iterative_methods_flow",
    formats: tuple[str, ...] = ("svg", "pdf"),
    show_caption: bool = True,
    caption: str | None = None,
    splitting_notation: Literal["BC", "MN"] = "BC",
    show: bool = True,
    verbose: bool = True,
    style: DiagramStyle = DEFAULT_STYLE,
) -> dict[str, Path]:
    """Regera, sobrescreve e exibe o diagrama vetorial (SVG e PDF) a cada execução.

    Parâmetros
    ----------
    output_dir : str | Path, opcional
        Diretório de saída onde os arquivos serão salvos/sobrescritos
        (padrão: ``'./figures'``).
    stem : str, opcional
        Nome-base dos arquivos sem extensão (padrão: ``'iterative_methods_flow'``).
    formats : tuple[str, ...], opcional
        Extensões vetoriais a gerar (padrão: ``('svg', 'pdf')``).
    show_caption : bool, opcional
        Inclui a legenda editorial *Figura 1.* no rodapé (padrão: True).
    caption : str | None, opcional
        Legenda customizada opcional.
    splitting_notation : {'BC', 'MN'}, opcional
        Convenção da partição linear geral: ``'BC'`` ($A=B-C$, lâminas) ou
        ``'MN'`` ($A=M-N$, literatura).
    show : bool, opcional
        Quando True e em Jupyter Notebook, exibe o diagrama salvo na saída da célula.
    verbose : bool, opcional
        Imprime confirmação com caminhos, tamanhos e carimbo de atualização.
    style : DiagramStyle, opcional
        Configuração visual e tipográfica monocromática.

    Retorna
    -------
    dict[str, Path]
        Mapeamento ``{formato: caminho_absoluto}`` dos arquivos gravados.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    saved: dict[str, Path] = {}
    with plt.rc_context(_build_rc_overrides(style)):
        fig = build_diagram_figure(
            show_caption=show_caption,
            caption=caption,
            splitting_notation=splitting_notation,
            style=style,
        )
        try:
            for fmt in formats:
                ext = fmt.lower().lstrip(".")
                target = (out_path / f"{stem}.{ext}").resolve()
                save_kwargs: dict[str, object] = {
                    "format": ext,
                    "facecolor": style.bg_white,
                    "edgecolor": "none",
                    "bbox_inches": "tight",
                    "pad_inches": 0.04,
                }
                if ext == "pdf":
                    save_kwargs["metadata"] = {
                        "Title": "Transição de Métodos Diretos para Métodos Iterativos (Ax = b)",
                        "Subject": "Decomposições de A: Jacobi e Gauss-Seidel",
                        "Creator": "Matplotlib (iterative_methods_diagram.py)",
                    }
                elif ext == "svg":
                    save_kwargs["metadata"] = {
                        "Title": "Transição de Métodos Diretos para Métodos Iterativos (Ax = b)",
                        "Date": None,
                    }
                fig.savefig(target, **save_kwargs)
                saved[ext] = target
        finally:
            # Fecha a figura para impedir exibição duplicada ou acúmulo de memória
            plt.close(fig)

    if show and _is_ipython_notebook():
        if "svg" in saved:
            _display_svg_inline(saved["svg"])
        else:
            from IPython.display import Image, display  # type: ignore[import-not-found]

            fallback = build_diagram_figure(
                show_caption=show_caption,
                caption=caption,
                splitting_notation=splitting_notation,
                style=style,
            )
            display(fallback)
            plt.close(fallback)

    if verbose:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"Diagrama vetorial atualizado com sucesso ({timestamp}):")
        for ext, path in saved.items():
            size_kb = path.stat().st_size / 1024.0
            try:
                rel = path.relative_to(Path.cwd().resolve())
                display_path = f"./{rel.as_posix()}"
            except ValueError:
                display_path = str(path)
            print(f"  [{ext.upper()}] {display_path}  ({size_kb:.1f} KB)  ->  {path}")

    return saved


if __name__ == "__main__":
    # Garante backend não-interativo fora de notebooks para geração limpa em lote
    if not _is_ipython_notebook():
        matplotlib.use("Agg", force=False)
    generate_iterative_methods_diagram()
