"""Testes das correções da versões 1.1.0 e 1.2.0."""
import io

import cv2
import matplotlib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import app.main as api  # noqa: E402
from app.leitura import _limpar_rotulo, girar, ler_grafico  # noqa: E402
from tests.sinteticos import CASOS, desenhar  # noqa: E402

cliente = TestClient(api.app)


def acerta(caso, r) -> bool:
    _, xs, ys, _, _, mx, my, *_ = caso
    px, py = mx[1] - mx[0], my[1] - my[0]
    return bool(r.x_data) and all(
        any(abs(a - x) <= px / 5 and abs(b - y) <= py / 5 for a, b in zip(r.x_data, r.y_data))
        for x, y in zip(xs, ys)
    )


# ---------------------------------------------------------------- 1. bomba de descompressão

def test_recusa_imagem_enorme_sem_decodificar(monkeypatch):
    # 40 KB de arquivo, 144 milhões de pixels: a resolução é lida no cabeçalho e o arquivo
    # nunca chega a ser decodificado (decodificar consumiria cerca de 430 MB).
    buf = io.BytesIO()
    Image.new("1", (12000, 12000), 1).save(buf, "PNG")

    def nao_decodificar(*_):
        raise AssertionError("a imagem não deveria ser decodificada")

    monkeypatch.setattr(api.cv2, "imdecode", nao_decodificar)
    resp = cliente.post("/ler-grafico/", files={"file": ("b.png", buf.getvalue(), "image/png")})
    assert resp.status_code == 413


def test_arquivo_corrompido_continua_415():
    assert cliente.post("/ler-grafico/", files={"file": ("a.png", b"\x89PNG\r\n\x1a\nlixo", "image/png")}).status_code == 415


# ---------------------------------------------------------------- 2. inclinação

@pytest.mark.parametrize("graus", [-12, -5, -2, 3, 8, 12])
@pytest.mark.parametrize("caso", CASOS[:2], ids=[c[0] for c in CASOS[:2]])
def test_foto_torta_e_endireitada(caso, graus):
    _, xs, ys, rx, ry, mx, my, v, g = caso
    r = ler_grafico(girar(desenhar(xs, ys, rx, ry, mx, my, v, g), graus))
    assert acerta(caso, r), (graus, r)
    assert any("inclinada" in a for a in r.avisos)


def test_grafico_reto_nao_e_girado():
    _, xs, ys, rx, ry, mx, my, v, g = CASOS[0]
    r = ler_grafico(desenhar(xs, ys, rx, ry, mx, my, v, g))
    assert not any("inclinada" in a for a in r.avisos)


# ---------------------------------------------------------------- 3. mais de uma linha

@pytest.mark.parametrize("outra", [([0, 4], [8, 2]), ([0, 4], [0, 4])], ids=["cruzando", "paralela"])
def test_avisa_mais_de_uma_linha(outra):
    r = ler_grafico(desenhar([0, 4], [2, 8], "t (s)", "x (m)", [0, 1, 2, 3, 4], [0, 2, 4, 6, 8], False, False, outras=[outra]))
    assert any("mais de uma linha" in a for a in r.avisos), r.avisos


@pytest.mark.parametrize("caso", CASOS, ids=[c[0] for c in CASOS])
def test_uma_linha_nao_gera_aviso_de_varias(caso):
    _, xs, ys, rx, ry, mx, my, v, g = caso
    r = ler_grafico(desenhar(xs, ys, rx, ry, mx, my, v, g))
    assert not any("mais de uma linha" in a for a in r.avisos), r.avisos


# ---------------------------------------------------------------- 4. escala logarítmica

def _grafico_log() -> np.ndarray:
    fig, ax = plt.subplots(figsize=(5, 3.6), dpi=110)
    ax.plot([0, 4], [1, 1000], color="black", linewidth=2.2)
    ax.set_yscale("log")
    ax.set_xlim(0, 4.6)
    ax.set_ylim(1, 3000)
    ax.set_yticks([1, 10, 100, 1000])
    ax.set_yticklabels(["1", "10", "100", "1000"])
    ax.minorticks_off()
    ax.set_xticks([0, 1, 2, 3, 4])
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    return cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)


def test_avisa_escala_logaritmica():
    r = ler_grafico(_grafico_log())
    assert any("logarítmica" in a for a in r.avisos), r.avisos


@pytest.mark.parametrize("caso", CASOS, ids=[c[0] for c in CASOS])
def test_escala_linear_nao_gera_aviso_de_log(caso):
    _, xs, ys, rx, ry, mx, my, v, g = caso
    r = ler_grafico(desenhar(xs, ys, rx, ry, mx, my, v, g))
    assert not any("logarítmica" in a for a in r.avisos)


# ---------------------------------------------------------------- 5. curvas

@pytest.mark.parametrize("nome,f,t_max,mx,my", [
    ("x = t²", lambda t: t ** 2, 4, [0, 1, 2, 3, 4], [0, 4, 8, 12, 16]),
    ("x = 8t - t²", lambda t: 8 * t - t ** 2, 4, [0, 1, 2, 3, 4], [0, 4, 8, 12, 16]),
    ("v = 5 - t²", lambda t: 5 - t ** 2, 2, [0, 0.5, 1, 1.5, 2], [0, 1, 2, 3, 4, 5]),
])
def test_curva_ganha_pontos_intermediarios(nome, f, t_max, mx, my):
    t = np.linspace(0, t_max, 80)
    r = ler_grafico(desenhar(list(t), list(f(t)), "t (s)", "x (m)", mx, my, False, False, guias=False))
    passo = my[1] - my[0]
    assert len(r.x_data) >= 5, (nome, r)
    # Cada ponto lido está sobre a curva, e a poligonal não se afasta dela.
    assert max(abs(y - f(x)) for x, y in zip(r.x_data, r.y_data)) <= 0.08 * passo, (nome, r)
    xs = np.linspace(min(r.x_data), max(r.x_data), 200)
    assert max(abs(np.interp(xs, r.x_data, r.y_data) - f(xs))) <= 0.1 * passo, (nome, r)


@pytest.mark.parametrize("caso", CASOS, ids=[c[0] for c in CASOS])
def test_retas_continuam_com_um_ponto_por_canto(caso):
    _, xs, ys, rx, ry, mx, my, v, g = caso
    r = ler_grafico(desenhar(xs, ys, rx, ry, mx, my, v, g))
    assert len(r.x_data) <= len(xs) + 2, r


# ---------------------------------------------------------------- 6. rótulos

@pytest.mark.parametrize("lido,esperado", [
    ("4 t (s)", "t (s)"), ("4t(s)", "t (s)"), ("t (s) 5", "t (s)"), ("10v (m/s)", "v (m/s)"),
    ("2,5 s (km)", "s (km)"), ("t(s)A", "t (s)"),
    ("t (s)", "t (s)"), ("a (m/s²)", "a (m/s²)"), ("v (km/h)", "v (km/h)"), ("4", "4"), ("t", "t"),
])
def test_limpa_numero_grudado_no_rotulo(lido, esperado):
    assert _limpar_rotulo(lido) == esperado


# ---------------------------------------------------------------- 7. versão

# ---------------------------------------------------------------- 1.2.0: linha sobre o eixo X
PARADOS = [
    ("para_no_fim", [0, 2, 4, 7], [6, 6, 0, 0]),       # o móvel para: v = 0 de 4 a 7 s
    ("parte_parado", [0, 3, 6], [0, 0, 6]),           # começa parado e depois acelera
    ("para_e_volta", [0, 2, 5, 7], [4, 0, 0, 4]),      # trecho parado no meio
]


@pytest.mark.parametrize("cor", ["black", "#1F4E9C", "#555555"])
@pytest.mark.parametrize("nome,xs,ys", PARADOS, ids=[p[0] for p in PARADOS])
def test_trecho_sobre_o_eixo_x_e_lido(nome, xs, ys, cor):
    fig, ax = plt.subplots(figsize=(5, 3.6), dpi=110)
    ax.plot(xs, ys, color=cor, linewidth=2.2, zorder=3, clip_on=False)
    ax.set_xlim(0, 8.6); ax.set_ylim(0, 8.6)
    ax.set_xticks(range(0, 9)); ax.set_yticks(range(0, 9, 2))
    ax.set_xlabel("t (s)"); ax.set_ylabel("v (m/s)")
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig)
    img = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    r = ler_grafico(img)
    lidos = list(zip(r.x_data, r.y_data))
    for x, y in zip(xs, ys):
        assert any(abs(a - x) <= 0.2 and abs(b - y) <= 0.4 for a, b in lidos), (x, y, lidos)
    assert len(lidos) - len(xs) <= 2, lidos


@pytest.mark.parametrize("caso", CASOS, ids=[c[0] for c in CASOS])
def test_sem_trecho_sobre_o_eixo_nada_e_inventado(caso):
    # Gráficos que nunca tocam o eixo X por um trecho não ganham pontos em y = 0.
    _, xs, ys, *_ = caso
    r = ler_grafico(desenhar(*caso[1:]))
    zeros_esperados = sum(1 for y in ys if y == 0)
    assert sum(1 for y in r.y_data if abs(y) < 1e-9) <= zeros_esperados + 1


def test_versao():
    assert cliente.get("/").json()["versao"] == "1.2.0"
