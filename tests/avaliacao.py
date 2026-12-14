"""Avaliação da leitura com gráficos sintéticos aleatórios.

Uso: python -m tests.avaliacao [quantidade] [semente]

Cada gráfico é uma linha poligonal de 2 a 4 vértices, com escala, grade,
tracejados, cor, tamanho e compressão sorteados. Um gráfico conta como acerto
quando todos os vértices esperados aparecem na leitura com erro de até 1/5 da
marcação e não há mais de 2 pontos sobrando.
"""
from __future__ import annotations

import io
import random
import sys
from collections import Counter

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from app.leitura import ler_grafico  # noqa: E402

ROTULOS = [("t (s)", "x (m)"), ("t (s)", "v (m/s)"), ("t (h)", "v (km/h)"), ("t (s)", "a (m/s²)"), ("t (min)", "s (km)")]


def sortear(r: random.Random):
    passo_x = r.choice([1, 1, 2, 5, 10, 0.5])
    passo_y = r.choice([1, 2, 5, 10, 20, 0.5])
    n_x = r.randint(4, 8)
    n_y = r.randint(3, 6)
    negativo = r.random() < 0.2
    my = [passo_y * k for k in range(-n_y if negativo else 0, n_y + 1)]
    mx = [passo_x * k for k in range(0, n_x + 1)]
    n_v = r.randint(2, 4)
    xs = sorted(r.sample(mx, n_v))
    ys = [r.choice(my) for _ in xs]
    while all(y == 0 for y in ys):  # linha inteira sobre o eixo X: não dá para ver
        ys = [r.choice(my) for _ in xs]
    return dict(
        xs=xs, ys=ys, mx=mx, my=my,
        rotulos=r.choice(ROTULOS),
        virgula=r.random() < 0.5 and (passo_x < 1 or passo_y < 1 or r.random() < 0.3),
        grade=r.random() < 0.4,
        guias=r.random() < 0.5,
        cor=r.choice(["black", "black", "#C00000", "#1F4E9C", "#555555"]),
        espessura=r.choice([1.5, 2.2, 3.0]),
        tamanho=r.choice([(4, 3), (5, 3.6), (6.5, 4.5)]),
        dpi=r.choice([60, 80, 110, 150]),
        jpeg=r.choice([None, 85, 60]),
    )


def desenhar(c) -> np.ndarray:
    fig, ax = plt.subplots(figsize=c["tamanho"], dpi=c["dpi"])
    ax.plot(c["xs"], c["ys"], color=c["cor"], linewidth=c["espessura"], zorder=3, clip_on=False)  # como numa figura impressa: linha inteira, por cima dos eixos
    if c["guias"]:
        for x, y in zip(c["xs"], c["ys"]):
            if y != 0:
                ax.plot([x, x], [0, y], "k--", linewidth=0.8)
            if x != 0:
                ax.plot([0, x], [y, y], "k--", linewidth=0.8)
    mx, my = c["mx"], c["my"]
    ax.set_xlim(mx[0], mx[-1] + (mx[1] - mx[0]) * 0.6)
    ax.set_ylim(my[0], my[-1] + (my[1] - my[0]) * 0.6)
    ax.set_xticks(mx)
    ax.set_yticks(my)
    fmt = (lambda v: f"{v:.1f}".replace(".", ",")) if c["virgula"] else (lambda v: f"{v:g}")
    ax.set_xticklabels([fmt(v) for v in mx], fontsize=10)
    ax.set_yticklabels([fmt(v) for v in my], fontsize=10)
    if c["grade"]:
        ax.grid(True, color="#AAAAAA", linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_position(("data", 0))
    for lado in ("left", "bottom"):
        ax.spines[lado].set_linewidth(1.5)
    rx, ry = c["rotulos"]
    ax.annotate(rx, xy=(1.0, 0), xycoords=("axes fraction", "data"), xytext=(6, 0), textcoords="offset points",
                ha="left", va="center", fontsize=11, annotation_clip=False)
    ax.annotate(ry, xy=(0, 1.0), xycoords="axes fraction", xytext=(6, -4), textcoords="offset points",
                ha="left", va="top", fontsize=11)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    img = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if c["jpeg"]:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, c["jpeg"]])[1], cv2.IMREAD_COLOR)
    return img


def avaliar(c, r) -> str | None:
    """None se acertou; senão, o motivo da falha."""
    if not r.x_data:
        return "sem leitura: " + "; ".join(r.avisos)[:60]
    if r.valores_estimados:
        return "escala estimada (números não lidos)"
    px = c["mx"][1] - c["mx"][0]
    py = c["my"][1] - c["my"][0]
    pontos = list(zip(r.x_data, r.y_data))
    # Vértices no meio de uma reta (colineares) não precisam aparecer.
    vx, vy = list(c["xs"]), list(c["ys"])
    k = 1
    while k < len(vx) - 1:
        (x0, y0), (x1, y1), (x2, y2) = (vx[k - 1], vy[k - 1]), (vx[k], vy[k]), (vx[k + 1], vy[k + 1])
        if abs((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)) < 1e-9:
            del vx[k], vy[k]
        else:
            k += 1
    for x, y in zip(vx, vy):
        if not any(abs(a - x) <= px / 5 and abs(b - y) <= py / 5 for a, b in pontos):
            return "vértice errado"
    if len(pontos) > len(vx) + 2:
        return "pontos sobrando"
    return None


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    semente = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    r = random.Random(semente)
    falhas = Counter()
    exemplos = {}
    for i in range(n):
        c = sortear(r)
        img = desenhar(c)
        motivo = avaliar(c, ler_grafico(img))
        if motivo:
            chave = motivo.split(":")[0]
            falhas[chave] += 1
            exemplos.setdefault(chave, []).append(i)
            cv2.imwrite(f"/tmp/aval-falha-{i}.png", img)
    acertos = n - sum(falhas.values())
    print(f"acertos: {acertos}/{n} ({100 * acertos / n:.0f}%)")
    for motivo, q in falhas.most_common():
        print(f"  {motivo}: {q}  ex.: {exemplos[motivo][:6]}")


if __name__ == "__main__":
    main()
