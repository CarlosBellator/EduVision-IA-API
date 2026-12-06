---
title: EduVision-IA API
emoji: 📈
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# EduVision-IA API

API do EduVision IA. Encontra gráficos de cinemática numa imagem e lê os valores e os rótulos dos eixos, **sem IA generativa e sem serviços externos**:

| Etapa | Como é feita |
|---|---|
| Detecção dos gráficos | Modelo próprio **ML1** (YOLOv8), exportado para ONNX |
| Números e rótulos dos eixos | OCR com **RapidOCR** (ONNX) |
| Eixos, curva e escala | **OpenCV**: eixos por morfologia, escala por ajuste robusto (tipo RANSAC), curva por componentes conectados, sem grade e sem tracejados |

O resultado é um ponto de partida: os valores devem ser conferidos pelo usuário antes de gerar a peça. Quando alguma etapa falha, a resposta traz `avisos`.

## Rotas

| Rota | Entrada | Saída |
|---|---|---|
| `GET /` | | estado da API |
| `POST /detectar-grafico/` | `file` (imagem da questão) | `{"results": [{"class", "confidence", "box": {x1, y1, x2, y2}}]}`, formato que o site já usa |
| `POST /ler-grafico/` | `file` (gráfico recortado) | `x_data`, `y_data`, `x_axis_label_text`, `y_axis_label_text`, `marcas_x`, `marcas_y`, `avisos` |
| `POST /processar/` | `file` (imagem da questão) | cada gráfico com a caixa, a leitura e o recorte em JPEG base64 |

A documentação interativa fica em `/docs`.

**Autenticação:** se a variável `API_TOKEN` estiver definida, as rotas `POST` exigem `Authorization: Bearer <token>` ou `X-API-Key: <token>`.

```bash
curl -H "Authorization: Bearer $API_TOKEN" -F file=@questao.png "http://localhost:7860/processar/?incluir_recortes=false"
```

## Rodar localmente

```bash
uv venv -p 3.12 .venv
uv pip install -p .venv -r requirements-dev.txt
.venv/bin/uvicorn app.main:app --port 7860
.venv/bin/python -m pytest -q
```

Ou com Docker: `docker build -t eduvision-api . && docker run -p 7860:7860 -e API_TOKEN=... eduvision-api`.

## Modelo

`modelos/ML1.onnx` foi exportado do `MLs/ML1.pt` do repositório [EduVision-IA](https://github.com/CarlosBellator/EduVision-IA) (classes `grafico` e `enunciado`, entrada 640×640):

```python
from ultralytics import YOLO
YOLO("ML1.pt").export(format="onnx", imgsz=640, simplify=True, opset=12)
```

## Limitações conhecidas

- Gráficos sem números nos eixos não podem ser lidos: a API devolve um aviso para digitação manual.
- Trechos da linha sobre o eixo X são deduzidos pelas pontas e geram aviso.
- O OCR às vezes erra rótulos em itálico (por exemplo, `t (s)`).
- Testado com gráficos de livros e vestibulares e com gráficos sintéticos; fotos tortas ou com sombra ainda não foram avaliadas.
