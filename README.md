---
title: EduVision-IA API
emoji: 📈
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: agpl-3.0
---

# EduVision-IA API

API do EduVision IA. Encontra gráficos de cinemática numa imagem e lê os valores e os rótulos dos eixos, **sem IA generativa e sem serviços externos**:

| Etapa | Como é feita |
|---|---|
| Detecção dos gráficos | Modelo próprio **ML1** (YOLOv8), exportado para ONNX |
| Números e rótulos dos eixos | OCR com **RapidOCR** (ONNX) |
| Eixos, curva e escala | **OpenCV**: endireita fotos tortas, eixos por morfologia, escala por ajuste robusto (tipo RANSAC), curva por componentes conectados, sem grade e sem tracejados |

As mudanças de cada versão estão no [CHANGELOG](CHANGELOG.md).

O resultado é um ponto de partida: os valores devem ser conferidos pelo usuário antes de gerar a peça. Quando alguma etapa falha, a resposta traz `avisos`.

## Rotas

| Rota | Entrada | Saída |
|---|---|---|
| `GET /` | | estado da API |
| `GET /teste` | | página para enviar uma imagem e ver a leitura no navegador |
| `POST /detectar-grafico/` | `file` (imagem da questão) | `{"results": [{"class", "confidence", "box": {x1, y1, x2, y2}}]}`, formato que o site já usa |
| `POST /ler-grafico/` | `file` (gráfico recortado) | `x_data`, `y_data`, `x_axis_label_text`, `y_axis_label_text`, `marcas_x`, `marcas_y`, `valores_estimados`, `avisos` |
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
.venv/bin/python -m tests.avaliacao 200 7   # 200 gráficos sintéticos aleatórios
```

Ou com Docker: `docker build -t eduvision-api . && docker run -p 7860:7860 -e API_TOKEN=... eduvision-api`.

## Modelo

`modelos/ML1.onnx` foi exportado do `MLs/ML1.pt` do repositório [EduVision-IA](https://github.com/CarlosBellator/EduVision-IA) (classes `grafico` e `enunciado`, entrada 640×640):

```python
from ultralytics import YOLO
YOLO("ML1.pt").export(format="onnx", imgsz=640, simplify=True, opset=12)
```

## Limitações conhecidas

- Sem números nos eixos, a escala é estimada pelas marcações ou pela grade (cada intervalo vale 1) e, sem elas, de 0 a 10. A resposta traz `valores_estimados: true` e um aviso.
- Trechos da linha sobre o eixo X são deduzidos pelas pontas e geram aviso.
- Fotos tortas até 12° são endireitadas, com aviso; acima disso, a foto precisa ser refeita.
- Com mais de uma linha no gráfico, só uma é lida, e a resposta avisa. Em escala logarítmica, a leitura supõe escala linear e também avisa.
- O OCR às vezes erra rótulos em itálico (por exemplo, `t (s)`).
- Acerta 92–94% dos gráficos sintéticos de `tests/avaliacao.py` (187 de 200 com a semente 7). Também foi testada com questões de vestibular; fotos tortas ou com sombra ainda não foram avaliadas.

## Licença

Copyright © 2026 Carlos Eduardo Dias Carneiro e Pedro Miguel Moreira Loures.

O código e o modelo `modelos/ML1.onnx` são distribuídos sob a [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0). Quem modificar o programa e oferecê-lo como serviço pela rede deve disponibilizar o código-fonte da versão modificada aos usuários. O modelo foi treinado com o [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), que também usa a AGPL-3.0.

As imagens usadas no treinamento e as questões reais dos testes (`tests/imagens/`) vieram de livros didáticos, listas de exercícios e provas, e não são redistribuídas neste repositório. Sem elas, os testes que dependem dessas imagens são pulados; os demais usam gráficos sintéticos (`tests/sinteticos.py`).
