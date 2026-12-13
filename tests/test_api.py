import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.leitura import como_numero, ler_grafico
from app.main import app
from tests.sinteticos import CASOS, desenhar

AQUI = Path(__file__).resolve().parent
cliente = TestClient(app)

# Imagens de questões reais ficam só na máquina de quem desenvolve (tests/imagens/ está no
# .gitignore): os direitos não são do projeto. Sem elas, esses testes são pulados.
IMAGENS = AQUI / "imagens"
SEM_MODELO = pytest.mark.skipif(not (AQUI.parent / "modelos" / "ML1.onnx").exists(), reason="modelo ONNX ausente")


def requer_imagem(nome):
    return pytest.mark.skipif(not (IMAGENS / nome).exists(), reason=f"tests/imagens/{nome} ausente (não distribuída)")


def png(img):
    return cv2.imencode(".png", img)[1].tobytes()


@pytest.mark.parametrize("texto,esperado", [("3,0", 3.0), ("4", 4.0), ("-2.5", -2.5), ("O", 0.0), ("t(s)", None)])
def test_como_numero(texto, esperado):
    assert como_numero(texto) == esperado


@pytest.mark.parametrize("caso", CASOS, ids=[c[0] for c in CASOS])
def test_le_grafico_sintetico(caso):
    _, xs, ys, rot_x, rot_y, mx, my, virgula, grade = caso
    r = ler_grafico(desenhar(xs, ys, rot_x, rot_y, mx, my, virgula, grade))
    assert r.x_data, r.avisos
    passo_x, passo_y = mx[1] - mx[0], my[1] - my[0]
    # Cada vértice esperado precisa aparecer na leitura (com folga de 1/5 do passo).
    for x, y in zip(xs, ys):
        assert any(abs(a - x) <= passo_x / 5 and abs(b - y) <= passo_y / 5 for a, b in zip(r.x_data, r.y_data)), (x, y, r)
    assert len(r.x_data) <= len(xs) + 2, r
    assert r.x_axis_label_text.replace(" ", "") == rot_x.replace(" ", "")
    assert r.y_axis_label_text.replace(" ", "") == rot_y.replace(" ", "")


def test_rota_ler_grafico():
    _, xs, ys, rx, ry, mx, my, v, g = CASOS[0]
    resp = cliente.post("/ler-grafico/", files={"file": ("g.png", png(desenhar(xs, ys, rx, ry, mx, my, v, g)), "image/png")})
    assert resp.status_code == 200
    assert resp.json()["x_data"]


def test_rejeita_arquivo_que_nao_e_imagem():
    resp = cliente.post("/ler-grafico/", files={"file": ("a.txt", b"oi", "text/plain")})
    assert resp.status_code == 415


def test_token(monkeypatch):
    monkeypatch.setenv("API_TOKEN", "segredo")
    img = png(np.full((50, 50, 3), 255, np.uint8))
    assert cliente.post("/ler-grafico/", files={"file": ("g.png", img)}).status_code == 401
    ok = cliente.post("/ler-grafico/", files={"file": ("g.png", img)}, headers={"Authorization": "Bearer segredo"})
    assert ok.status_code == 200


@SEM_MODELO
@requer_imagem("image.png")
def test_detecta_graficos_na_questao():
    dados = (IMAGENS / "image.png").read_bytes()
    resp = cliente.post("/detectar-grafico/", files={"file": ("q.png", dados, "image/png")})
    assert resp.status_code == 200
    assert len(resp.json()["results"]) == 4


# Questões reais (tests/imagens/image.png): leitura esperada de cada gráfico.
ESPERADO_QUESTAO = [
    ([0, 22], [100, 320]),                               # s x t (Mogi-SP)
    ([0, 2, 2, 3, 3, 6], [30, 30, 0, 0, 60, 60]),        # v x t em km/h (Fuvest)
    None,                                                # sem números: leitura manual
    ([0, 8], [-16, 16]),                                 # v x t com valores negativos
]


@SEM_MODELO
@requer_imagem("image.png")
def test_processa_questao_real():
    dados = (IMAGENS / "image.png").read_bytes()
    resp = cliente.post("/processar/?incluir_recortes=false", files={"file": ("q.png", dados, "image/png")})
    graficos = resp.json()["graficos"]
    assert len(graficos) == len(ESPERADO_QUESTAO)
    for g, esperado in zip(graficos, ESPERADO_QUESTAO):
        leitura = g["leitura"]
        if esperado is None:
            assert leitura["valores_estimados"] and leitura["x_data"] and leitura["avisos"]
        else:
            assert (leitura["x_data"], leitura["y_data"]) == (esperado[0], esperado[1])


@SEM_MODELO
@requer_imagem("sem-numeros.webp")
def test_grafico_sem_numeros_e_estimado_e_recorte_estendido():
    # O YOLO corta o topo deste gráfico; o recorte precisa seguir o eixo Y até o S0.
    dados = (IMAGENS / "sem-numeros.webp").read_bytes()
    g = cliente.post("/processar/?incluir_recortes=false", files={"file": ("g.webp", dados)}).json()["graficos"]
    assert len(g) == 1
    leitura = g[0]["leitura"]
    assert leitura["valores_estimados"]
    assert leitura["x_data"][0] == 0 and leitura["y_data"][0] > 6   # começa alto, em S0
    assert leitura["y_data"][-1] < 0                                 # termina abaixo do eixo t


@requer_imagem("com-moldura.jpg")
def test_grafico_com_moldura_desenhada():
    # Recorte com a caixa azul da detecção desenhada em volta: a moldura não é eixo nem curva.
    img = cv2.imread(str(IMAGENS / "com-moldura.jpg"))
    r = ler_grafico(img)
    assert (r.x_data, r.y_data) == ([0, 2, 4], [1, 1, 0])
    assert (r.x_axis_label_text, r.y_axis_label_text) == ("t (s)", "v (m/s)")


def test_avaliacao_sintetica_minima():
    # Amostra pequena da avaliação aleatória: protege contra regressões grandes.
    import random
    from tests.avaliacao import avaliar, desenhar, sortear
    r = random.Random(3)
    casos = [sortear(r) for _ in range(30)]
    acertos = sum(avaliar(c, ler_grafico(desenhar(c))) is None for c in casos)
    assert acertos >= 26, acertos
