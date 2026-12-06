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
import os
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse

from app.deteccao import DetectorML1
from app.leitura import ler_grafico

VERSAO = "1.0.0"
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


async def ler_imagem(arquivo: UploadFile) -> np.ndarray:
    dados = await arquivo.read(TAMANHO_MAXIMO + 1)
    if len(dados) > TAMANHO_MAXIMO:
        raise HTTPException(status_code=413, detail="Imagem maior que 10 MB.")
    img = cv2.imdecode(np.frombuffer(dados, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=415, detail="Arquivo não é uma imagem válida.")
    if img.shape[0] * img.shape[1] > PIXELS_MAXIMOS:
        raise HTTPException(status_code=413, detail="Imagem com resolução grande demais.")
    return img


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
        # Margem de 8%: o rótulo do eixo Y às vezes fica fora da caixa detectada.
        mx, my = int(0.08 * (d.x2 - d.x1)), int(0.08 * (d.y2 - d.y1))
        recorte = img[max(0, d.y1 - my):d.y2 + my, max(0, d.x1 - mx):d.x2 + mx]
        if recorte.size == 0:
            continue
        item = d.como_dict()
        item["leitura"] = asdict(ler_grafico(recorte))
        if incluir_recortes:
            ok, jpg = cv2.imencode(".jpg", recorte, [cv2.IMWRITE_JPEG_QUALITY, 90])
            item["recorte_jpeg_base64"] = base64.b64encode(jpg.tobytes()).decode() if ok else None
        graficos.append(item)
    return {"graficos": graficos}
