"""Detecção de gráficos com o modelo ML1 (YOLOv8) exportado para ONNX."""
from __future__ import annotations

import ast
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODELO = Path(os.environ.get("MODELO_ML1", Path(__file__).resolve().parent.parent / "modelos" / "ML1.onnx"))


@dataclass
class Deteccao:
    classe: str
    confianca: float
    x1: int
    y1: int
    x2: int
    y2: int

    def como_dict(self) -> dict:
        return {
            "class": self.classe,
            "confidence": round(self.confianca, 4),
            "box": {"x1": self.x1, "y1": self.y1, "x2": self.x2, "y2": self.y2},
        }


class DetectorML1:
    def __init__(self, caminho: Path = MODELO):
        self.sessao = ort.InferenceSession(str(caminho), providers=["CPUExecutionProvider"])
        entrada = self.sessao.get_inputs()[0]
        self.nome_entrada = entrada.name
        self.tamanho = int(entrada.shape[2])
        meta = self.sessao.get_modelmeta().custom_metadata_map
        nomes = meta.get("names", "{}")
        try:
            self.nomes = {int(k): str(v) for k, v in ast.literal_eval(nomes).items()}
        except (ValueError, SyntaxError):
            self.nomes = {}

    def _preparar(self, img: np.ndarray):
        alt, larg = img.shape[:2]
        r = min(self.tamanho / alt, self.tamanho / larg)
        nova = cv2.resize(img, (round(larg * r), round(alt * r)), interpolation=cv2.INTER_LINEAR)
        tela = np.full((self.tamanho, self.tamanho, 3), 114, np.uint8)
        dy = (self.tamanho - nova.shape[0]) // 2
        dx = (self.tamanho - nova.shape[1]) // 2
        tela[dy:dy + nova.shape[0], dx:dx + nova.shape[1]] = nova
        x = cv2.cvtColor(tela, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255
        return x, r, dx, dy

    def detectar(self, img_bgr: np.ndarray, conf_min: float = 0.5, iou: float = 0.45) -> list[Deteccao]:
        alt, larg = img_bgr.shape[:2]
        x, r, dx, dy = self._preparar(img_bgr)
        saida = self.sessao.run(None, {self.nome_entrada: x})[0][0]  # (4 + classes, N)
        saida = saida.T
        caixas, pontuacoes = saida[:, :4], saida[:, 4:]
        classes = pontuacoes.argmax(1)
        confs = pontuacoes.max(1)
        ok = confs >= conf_min
        caixas, classes, confs = caixas[ok], classes[ok], confs[ok]
        if not len(caixas):
            return []
        cx, cy, w, h = caixas.T
        x1 = (cx - w / 2 - dx) / r
        y1 = (cy - h / 2 - dy) / r
        x2 = (cx + w / 2 - dx) / r
        y2 = (cy + h / 2 - dy) / r
        resultado = []
        for c in np.unique(classes):
            idx = np.where(classes == c)[0]
            rects = [[float(x1[i]), float(y1[i]), float(x2[i] - x1[i]), float(y2[i] - y1[i])] for i in idx]
            manter = cv2.dnn.NMSBoxes(rects, confs[idx].tolist(), conf_min, iou)
            for k in np.array(manter).flatten():
                i = idx[k]
                resultado.append(Deteccao(
                    classe=self.nomes.get(int(c), str(int(c))),
                    confianca=float(confs[i]),
                    x1=int(max(0, min(larg, x1[i]))), y1=int(max(0, min(alt, y1[i]))),
                    x2=int(max(0, min(larg, x2[i]))), y2=int(max(0, min(alt, y2[i]))),
                ))
        # Ordem de leitura: de cima para baixo, da esquerda para a direita.
        resultado.sort(key=lambda d: (round(d.y1 / max(1, alt) * 10), d.x1))
        return resultado
