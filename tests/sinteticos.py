"""Gera gráficos de cinemática no estilo de livro didático, com valores conhecidos."""
from __future__ import annotations

import io

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CASOS = [
    # nome, xs, ys, rótulo x, rótulo y, marcas x, marcas y, vírgula decimal, grade
    ("posicao_mru", [0, 4], [0, 8], "t (s)", "x (m)", [0, 1, 2, 3, 4], [0, 2, 4, 6, 8], False, False),
    ("velocidade_trapezio", [0, 2, 4, 6], [0, 3, 3, 0], "t (s)", "v (m/s)", [0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 3], False, True),
    ("posicao_decimal", [0, 1, 3, 4], [1.0, 3.0, 3.0, 2.0], "t (s)", "x (m)", [0, 1, 2, 3, 4], [1.0, 2.0, 3.0, 4.0], True, False),
    ("velocidade_freando", [0, 10, 20], [20, 20, 0], "t (s)", "v (m/s)", [0, 5, 10, 15, 20], [0, 5, 10, 15, 20], False, True),
]


def desenhar(xs, ys, rot_x, rot_y, mx, my, virgula, grade, tamanho=(5, 3.6), dpi=110,
             outras=(), guias=True) -> np.ndarray:
    """Desenha o gráfico. ``outras``: linhas a mais, como pares (xs, ys); ``guias``: tracejados até os eixos."""
    fig, ax = plt.subplots(figsize=tamanho, dpi=dpi)
    ax.plot(xs, ys, color="black", linewidth=2.2, zorder=3, clip_on=False)
    for oxs, oys in outras:
        ax.plot(oxs, oys, color="black", linewidth=2.2)
    for x, y in zip(xs[1:-1] if guias else [], ys[1:-1] if guias else []):
        ax.plot([x, x], [my[0], y], "k--", linewidth=0.8)
        ax.plot([mx[0], x], [y, y], "k--", linewidth=0.8)
    ax.set_xlim(mx[0], mx[-1] + (mx[1] - mx[0]) * 0.6)
    ax.set_ylim(my[0], my[-1] + (my[1] - my[0]) * 0.6)
    ax.set_xticks(mx)
    ax.set_yticks(my)
    fmt = (lambda v: f"{v:.1f}".replace(".", ",")) if virgula else (lambda v: f"{v:g}")
    ax.set_xticklabels([fmt(v) for v in mx], fontsize=11)
    ax.set_yticklabels([fmt(v) for v in my], fontsize=11)
    if grade:
        ax.grid(True, color="#999999", linewidth=0.6)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_linewidth(1.6)
    ax.annotate(rot_x, xy=(1.0, 0), xycoords="axes fraction", xytext=(6, 0), textcoords="offset points", ha="left", va="center", fontsize=12, annotation_clip=False)
    ax.annotate(rot_y, xy=(0, 1.0), xycoords="axes fraction", xytext=(6, -4), textcoords="offset points", ha="left", va="top", fontsize=12)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    return cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)
