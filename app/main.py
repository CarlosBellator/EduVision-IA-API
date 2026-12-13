"""EduVision-IA API: detecção e leitura de gráficos de cinemática.

Rotas:
- GET  /                    estado da API
- GET  /teste               página para testar no navegador
- POST /detectar-grafico/   localiza os gráficos (formato compatível com o site atual)
- POST /ler-grafico/        lê valores e rótulos de um gráfico já recortado
- POST /processar/          detecta, recorta e lê todos os gráficos de uma imagem

Autenticação: se a variável API_TOKEN existir, toda rota POST exige
"Authorization: Bearer <token>" ou "X-API-Key: <token>".
"""
from __future__ import annotations

import base64
import hmac
import io
import os
import warnings
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image, UnidentifiedImageError

from app.deteccao import DetectorML1
from app.leitura import achar_eixos, ler_grafico

VERSAO = "1.2.0"
TAMANHO_MAXIMO = 10 * 1024 * 1024  # 10 MB
PIXELS_MAXIMOS = 40_000_000
CLASSE_GRAFICO = os.environ.get("CLASSE_GRAFICO", "grafico")

app = FastAPI(
    title="EduVision-IA API",
    version=VERSAO,
    description="Detecção (YOLOv8) e leitura (OpenCV + OCR) de gráficos de cinemática.",
)


@lru_cache(maxsize=1)
def detector() -> DetectorML1:
    return DetectorML1()


def autorizar(authorization: str | None = Header(default=None), x_api_key: str | None = Header(default=None)):
    esperado = os.environ.get("API_TOKEN")
    if not esperado:
        return
    recebido = x_api_key or ""
    if authorization and authorization.lower().startswith("bearer "):
        recebido = authorization[7:].strip()
    if not hmac.compare_digest(recebido.encode(), esperado.encode()):
        raise HTTPException(status_code=401, detail="Token inválido ou ausente.")


def dimensoes(dados: bytes) -> tuple[int, int]:
    """Largura e altura lidas só do cabeçalho do arquivo, sem decodificar a imagem.

    Um arquivo pequeno pode declarar uma resolução enorme ("bomba de descompressão"):
    decodificá-lo antes de conferir o tamanho consumiria gigabytes de memória.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)  # o limite é conferido abaixo
            with Image.open(io.BytesIO(dados)) as im:
                return im.size
    except Image.DecompressionBombError:
        raise HTTPException(status_code=413, detail="Imagem com resolução grande demais.") from None
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=415, detail="Arquivo não é uma imagem válida.") from None


async def ler_imagem(arquivo: UploadFile) -> np.ndarray:
    dados = await arquivo.read(TAMANHO_MAXIMO + 1)
    if len(dados) > TAMANHO_MAXIMO:
        raise HTTPException(status_code=413, detail="Imagem maior que 10 MB.")
    largura, altura = dimensoes(dados)
    if largura * altura > PIXELS_MAXIMOS:
        raise HTTPException(status_code=413, detail="Imagem com resolução grande demais.")
    img = cv2.imdecode(np.frombuffer(dados, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=415, detail="Arquivo não é uma imagem válida.")
    if img.shape[0] * img.shape[1] > PIXELS_MAXIMOS:  # cabeçalho que mente sobre o tamanho
        raise HTTPException(status_code=413, detail="Imagem com resolução grande demais.")
    return img


def recorte_do_grafico(img: np.ndarray, d) -> tuple[int, int, int, int]:
    """Caixa (x1, y1, x2, y2) do recorte: a detecção com margem, estendida até o fim dos eixos.

    O YOLO às vezes corta o topo do eixo Y ou a ponta do eixo X; aí o recorte
    acompanha o traço do eixo na imagem inteira até ele acabar.
    """
    alt, larg = img.shape[:2]
    mx, my = int(0.08 * (d.x2 - d.x1)), int(0.08 * (d.y2 - d.y1))
    x1, y1 = max(0, d.x1 - mx), max(0, d.y1 - my)
    x2, y2 = min(larg, d.x2 + mx), min(alt, d.y2 + my)
    cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binaria = cv2.threshold(cinza, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    eixos = achar_eixos(binaria[y1:y2, x1:x2])
    if eixos is None:
        return x1, y1, x2, y2

    def seguir(fixo: int, inicio: int, passo: int, vertical: bool) -> int:
        """Anda pelo traço do eixo enquanto ele continua (tolera falhas de até 3 px)."""
        pos, falhas, ultimo = inicio, 0, inicio
        limite = alt if vertical else larg
        while 0 <= pos < limite and falhas <= 3:
            faixa = binaria[pos, max(0, fixo - 2):fixo + 3] if vertical else binaria[max(0, fixo - 2):fixo + 3, pos]
            if (faixa > 127).any():
                ultimo, falhas = pos, 0
            else:
                falhas += 1
            pos += passo
        return ultimo

    folga = int(0.12 * max(d.x2 - d.x1, d.y2 - d.y1))  # espaço para rótulos e setas
    eixo_y, eixo_x = x1 + int(eixos.x_eixo_y), y1 + int(eixos.y_eixo_x)
    if eixos.y_topo <= 3:  # eixo Y encosta no topo do recorte
        y1 = max(0, seguir(eixo_y, y1, -1, True) - folga)
    if eixos.y_base >= (y2 - y1) - 4:  # encosta embaixo
        y2 = min(alt, seguir(eixo_y, y2 - 1, 1, True) + folga)
    if eixos.x_fim >= (x2 - x1) - 4:  # eixo X encosta na direita
        x2 = min(larg, seguir(eixo_x, x2 - 1, 1, False) + folga)
    return x1, y1, x2, y2


@app.get("/")
def estado():
    return {"servico": "EduVision-IA API", "versao": VERSAO, "status": "ok"}


@app.get("/teste", response_class=HTMLResponse, include_in_schema=False)
def pagina_de_teste():
    """Página simples para enviar uma imagem e ver a leitura."""
    return (Path(__file__).parent / "teste.html").read_text(encoding="utf-8")


@app.post("/detectar-grafico/", dependencies=[Depends(autorizar)])
async def detectar_grafico(
    file: UploadFile = File(...),
    todas_as_classes: bool = Query(False, description="Inclui enunciados e outras classes."),
    confianca_minima: float = Query(0.5, ge=0.05, le=0.95),
):
    img = await ler_imagem(file)
    deteccoes = detector().detectar(img, conf_min=confianca_minima)
    if not todas_as_classes:
        deteccoes = [d for d in deteccoes if d.classe == CLASSE_GRAFICO]
    return {"results": [d.como_dict() for d in deteccoes]}


@app.post("/ler-grafico/", dependencies=[Depends(autorizar)])
async def ler(file: UploadFile = File(...)):
    img = await ler_imagem(file)
    return asdict(ler_grafico(img))


@app.post("/processar/", dependencies=[Depends(autorizar)])
async def processar(
    file: UploadFile = File(...),
    incluir_recortes: bool = Query(True, description="Devolve cada recorte em JPEG base64."),
    confianca_minima: float = Query(0.5, ge=0.05, le=0.95),
):
    img = await ler_imagem(file)
    graficos = []
    for d in detector().detectar(img, conf_min=confianca_minima):
        if d.classe != CLASSE_GRAFICO:
            continue
        rx1, ry1, rx2, ry2 = recorte_do_grafico(img, d)
        recorte = img[ry1:ry2, rx1:rx2]
        if recorte.size == 0:
            continue
        item = d.como_dict()
        item["leitura"] = asdict(ler_grafico(recorte))
        if incluir_recortes:
            ok, jpg = cv2.imencode(".jpg", recorte, [cv2.IMWRITE_JPEG_QUALITY, 90])
            item["recorte_jpeg_base64"] = base64.b64encode(jpg.tobytes()).decode() if ok else None
        graficos.append(item)
    return {"graficos": graficos}
