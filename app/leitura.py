"""Leitura de gráficos de cinemática sem IA generativa.

Etapas, para um gráfico já recortado:
1. OCR (RapidOCR) encontra os textos: números das marcações e rótulos dos eixos.
2. OpenCV encontra os eixos (a linha horizontal e a vertical mais longas).
3. Os números abaixo do eixo X e à esquerda do eixo Y calibram a conversão
   de pixel para valor (regressão linear).
4. A curva é o maior traçado contínuo dentro da área do gráfico, sem eixos,
   textos, grade e linhas tracejadas.
5. A curva é simplificada (Ramer-Douglas-Peucker) e convertida para valores.

O resultado sempre deve ser conferido pelo usuário: a função devolve avisos
quando alguma etapa não tem informação suficiente.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import cv2
import numpy as np

# ---------------------------------------------------------------- OCR

_ocr = None


def _motor_ocr():
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr = RapidOCR()
    return _ocr


@dataclass
class Texto:
    texto: str
    x1: float
    y1: float
    x2: float
    y2: float
    confianca: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2


def ler_textos(img_bgr: np.ndarray) -> list[Texto]:
    """Textos da imagem, separando os que o OCR juntou (como "1234t(s)").

    O OCR às vezes lê os números de um eixo como uma palavra só. Com a caixa de
    cada caractere, o texto é dividido onde há um espaço grande entre eles.
    """
    try:
        resultado, _ = _motor_ocr()(img_bgr, return_word_box=True)
    except TypeError:  # versão sem caixas por caractere
        resultado, _ = _motor_ocr()(img_bgr)
    textos = []
    for item in resultado or []:
        caixa, texto, conf = item[0], item[1], float(item[2])
        partes = _dividir(item) if len(item) >= 5 else None
        if partes:
            textos += [Texto(t, x1, y1, x2, y2, conf) for t, x1, y1, x2, y2 in partes]
            continue
        xs = [p[0] for p in caixa]
        ys = [p[1] for p in caixa]
        textos.append(Texto(texto.strip(), min(xs), min(ys), max(xs), max(ys), conf))
    return textos


def _dividir(item) -> list[tuple[str, float, float, float, float]] | None:
    caixas, caracteres = item[3], item[4]
    if not caixas or len(caixas) != len(caracteres):
        return None
    pedacos = []
    for cx, ch in zip(caixas, caracteres):
        xs = [p[0] for p in cx]
        ys = [p[1] for p in cx]
        pedacos.append((ch, min(xs), min(ys), max(xs), max(ys)))
    altura = float(np.median([y2 - y1 for _, _, y1, _, y2 in pedacos]))
    grupos = [[pedacos[0]]]
    for anterior, atual in zip(pedacos, pedacos[1:]):
        if atual[1] - anterior[3] > 0.55 * altura:
            grupos.append([])
        grupos[-1].append(atual)
    # Números com vírgula colados ("0,05,010,0"): separa pelo padrão dígitos,dígito.
    separados = []
    for g in grupos:
        texto = "".join(c for c, *_ in g)
        if texto.count(",") + texto.count(".") >= 2 and re.fullmatch(r"(?:-?\d+[.,]\d)+", texto):
            k = 0
            for m in re.finditer(r"-?\d+[.,]\d", texto):
                separados.append(g[k:k + len(m.group())])
                k += len(m.group())
        else:
            separados.append(g)
    if len(separados) == 1:
        return None
    return [("".join(c for c, *_ in g).strip(), min(p[1] for p in g), min(p[2] for p in g),
             max(p[3] for p in g), max(p[4] for p in g)) for g in separados]


_NUMERO = re.compile(r"^[−–-]?\d+(?:[.,]\d+)?$")


def como_numero(texto: str) -> float | None:
    t = texto.replace(" ", "").replace("O", "0").replace("o", "0")
    t = t.replace("−", "-").replace("–", "-")
    if not _NUMERO.match(t):
        return None
    return float(t.replace(",", "."))


# ---------------------------------------------------------------- eixos

@dataclass
class Eixos:
    x_eixo_y: int      # coluna do eixo Y (vertical)
    y_eixo_x: int      # linha do eixo X (horizontal)
    x_fim: int         # ponta direita do eixo X
    y_topo: int        # ponta de cima do eixo Y
    y_base: int        # ponta de baixo do eixo Y (abaixo do eixo X quando há valores negativos)
    x_inicio: int = 0  # ponta esquerda do eixo X
    faixa_x: tuple[int, int] = (0, 0)  # linhas ocupadas pelo traço do eixo X
    faixa_y: tuple[int, int] = (0, 0)  # colunas ocupadas pelo traço do eixo Y


def _segmentos(binaria: np.ndarray, horizontal: bool, minimo: int) -> list[tuple[int, int, int]]:
    """Linhas retas longas: (posição, início, fim). Para horizontais, posição = y."""
    if horizontal:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (minimo, 1))
    else:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, minimo))
    linhas = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, kernel)
    n, _, stats, _ = cv2.connectedComponentsWithStats(linhas, connectivity=8)
    segs = []
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        if horizontal:
            segs.append((y + h // 2, x, x + w))
        else:
            segs.append((x + w // 2, y, y + h))
    return segs


def _faixa(binaria: np.ndarray, pos: int, inicio: int, fim: int, horizontal: bool) -> tuple[int, int]:
    """Primeira e última linha (ou coluna) ocupadas pelo traço do eixo."""
    limite = binaria.shape[0] if horizontal else binaria.shape[1]

    def cheia(k):
        if not 0 <= k < limite:
            return False
        trecho = binaria[k, inicio:fim] if horizontal else binaria[inicio:fim, k]
        return trecho.size > 0 and (trecho > 127).mean() > 0.6

    a = b = pos
    while cheia(a - 1) and pos - a < 15:
        a -= 1
    while cheia(b + 1) and b - pos < 15:
        b += 1
    return a, b


def achar_eixos(binaria: np.ndarray, textos: list[Texto] | None = None) -> Eixos | None:
    """Encontra os eixos.

    Com o OCR disponível, o eixo X é a linha comprida com mais números logo abaixo
    e o eixo Y, a com mais números à esquerda. Isso evita confundir os eixos com
    molduras, caixas desenhadas em volta do gráfico ou linhas da grade. Sem números,
    vale a linha mais comprida.
    """
    alt, larg = binaria.shape
    hs = _segmentos(binaria, True, max(15, larg // 5))
    vs = _segmentos(binaria, False, max(15, alt // 5))
    if not hs or not vs:
        return None
    numeros = [t for t in (textos or []) if como_numero(t.texto) is not None]

    def nums_esquerda(s):
        x, yi, yf = s
        return sum(1 for t in numeros
                   if x - 3 * (t.y2 - t.y1) - 25 <= t.x2 <= x + 4 and yi - 10 <= t.cy <= yf + 10)

    def nums_abaixo(s):
        y, xi, xf = s
        return sum(1 for t in numeros
                   if y - 4 <= t.y1 <= y + 2.5 * (t.y2 - t.y1) + 4 and xi - 10 <= t.cx <= xf + 10)

    def espessura(s):
        y, i, f = s
        faixa = binaria[max(0, y - 4):y + 5, i:f]
        return int((faixa.mean(axis=1) > 127).sum())

    # Eixo Y.
    maior_v = max(f - i for _, i, f in vs)
    candidatos_v = [s for s in vs if s[2] - s[1] >= 0.4 * maior_v]
    if max(map(nums_esquerda, candidatos_v)) >= 2:
        x_eixo, yi, yf = max(candidatos_v, key=lambda s: (nums_esquerda(s), s[2] - s[1]))
    else:
        # Sem números: a linha vertical mais comprida; em empate, a mais à esquerda.
        x_eixo, yi, yf = min((s for s in candidatos_v if s[2] - s[1] >= 0.85 * maior_v), key=lambda s: s[0])
    # Eixo X: linha horizontal que cruza ou toca o eixo Y.
    maior_h = max(f - i for _, i, f in hs)
    candidatos_h = [s for s in hs if s[2] - s[1] >= 0.4 * maior_h
                    and s[1] <= x_eixo + 10 and s[2] > x_eixo + 10 and yi - 5 <= s[0] <= yf + 5]
    if not candidatos_h:
        candidatos_h = [s for s in hs if s[2] - s[1] >= 0.6 * maior_h]
    if max(map(nums_abaixo, candidatos_h)) >= 2:
        y_eixo, xi, xf = max(candidatos_h, key=lambda s: (nums_abaixo(s), s[2] - s[1]))
    else:
        # Sem números (ou grade): a mais grossa; em empate, a mais baixa.
        compridas = [s for s in candidatos_h if s[2] - s[1] >= 0.6 * max(f - i for _, i, f in candidatos_h)]
        y_eixo, xi, xf = max(compridas, key=lambda s: (espessura(s), s[0]))
    return Eixos(
        x_eixo_y=x_eixo, y_eixo_x=y_eixo, x_fim=xf, y_topo=yi, y_base=yf, x_inicio=xi,
        faixa_x=_faixa(binaria, y_eixo, xi, xf, True),
        faixa_y=_faixa(binaria, x_eixo, yi, yf, False),
    )


# ---------------------------------------------------------------- calibração

@dataclass
class Escala:
    a: float  # valor = a * pixel + b
    b: float
    marcas: list[tuple[float, float]]  # (pixel, valor)

    def valor(self, pixel: float) -> float:
        return self.a * pixel + self.b


def _ajustar(pares: list[tuple[float, float]]) -> Escala | None:
    """Reta pixel -> valor, robusta a números lidos errado (tipo RANSAC).

    Testa a reta de cada par de marcações e fica com a que concorda com mais
    marcações (distância menor que 1/4 do espaçamento em pixels).
    """
    if len(pares) < 2:
        return None
    px = np.array([p for p, _ in pares], float)
    vl = np.array([v for _, v in pares], float)
    if np.ptp(px) < 5:
        return None
    espaco = np.diff(np.sort(px))
    espaco = espaco[espaco > 3]
    tol_px = 0.25 * (np.median(espaco) if len(espaco) else np.ptp(px))
    melhor = None
    for i in range(len(px)):
        for j in range(i + 1, len(px)):
            if abs(px[i] - px[j]) < 3 or vl[i] == vl[j]:
                continue
            a = (vl[j] - vl[i]) / (px[j] - px[i])
            b = vl[i] - a * px[i]
            ok = np.abs((vl - b) / a - px) <= tol_px
            chave = (ok.sum(), -np.abs((vl[ok] - b) / a - px[ok]).sum())
            if melhor is None or chave > melhor[0]:
                melhor = (chave, ok)
    if melhor is None or melhor[1].sum() < 2:
        return None
    ok = melhor[1]
    a, b = np.polyfit(px[ok], vl[ok], 1)
    return Escala(float(a), float(b), [p for p, k in zip(pares, ok) if k])


def calibrar(textos: list[Texto], eixos: Eixos, alt: int, larg: int):
    tol_x = 0.12 * alt   # distância máxima dos números abaixo do eixo X
    tol_y = 0.18 * larg  # distância máxima dos números à esquerda do eixo Y
    nx, ny = [], []
    origem = None
    for t in textos:
        v = como_numero(t.texto)
        if v is None:
            continue
        h = max(4.0, t.y2 - t.y1)
        # Números de marcação ficam colados ao eixo: no máximo 2,5 alturas de texto.
        abaixo = eixos.faixa_x[1] - 2 <= t.y1 <= min(eixos.faixa_x[1] + 2.5 * h, eixos.y_eixo_x + tol_x)
        esquerda = max(eixos.faixa_y[0] - 2.5 * h, eixos.x_eixo_y - tol_y) <= t.x2 <= eixos.faixa_y[0] + 4
        if abaixo and esquerda:
            origem = (t, v)  # número no canto, normalmente o 0 da origem
            continue
        if abaixo and t.cx > eixos.x_eixo_y:
            nx.append((t.cx, v))
        elif esquerda and eixos.y_topo - 10 <= t.cy <= eixos.y_base + 10:
            ny.append((t.cy, v))
    avisos = []
    if origem is not None:
        _, v = origem
        # O número do canto vale para os dois eixos na origem.
        if not any(abs(p - eixos.x_eixo_y) < 3 for p, _ in nx):
            nx.append((float(eixos.x_eixo_y), v))
        if not any(abs(p - eixos.y_eixo_x) < 3 for p, _ in ny):
            ny.append((float(eixos.y_eixo_x), v))
    ex = _ajustar(nx)
    ey = _ajustar(ny)
    return ex, ey, avisos


def _marcacoes(binaria: np.ndarray, eixos: Eixos, horizontal: bool) -> list[float]:
    """Posições (em pixels) dos risquinhos ou linhas de grade ao longo de um eixo."""
    if horizontal:
        a, b = eixos.faixa_x
        perto = np.vstack([binaria[max(0, a - 8):max(0, a - 2), :], binaria[b + 3:b + 9, :]])
        inicio, fim = eixos.faixa_y[1] + 3, eixos.x_fim - 12
        cheia = (perto > 127).mean(axis=0) > 0.4
    else:
        a, b = eixos.faixa_y
        perto = np.hstack([binaria[:, max(0, a - 8):max(0, a - 2)], binaria[:, b + 3:b + 9]])
        inicio, fim = eixos.y_topo + 12, eixos.faixa_x[0] - 3
        cheia = (perto > 127).mean(axis=1) > 0.4
    posicoes, atual = [], []
    for k in range(max(0, inicio), max(0, fim)):
        if cheia[k]:
            atual.append(k)
        elif atual:
            if len(atual) <= 8:  # risquinho fino, não um bloco de texto ou da curva
                posicoes.append(float(np.mean(atual)))
            atual = []
    return posicoes


def estimar_escala(binaria: np.ndarray, eixos: Eixos, horizontal: bool) -> tuple[Escala, str]:
    origem = eixos.x_eixo_y if horizontal else eixos.y_eixo_x
    sinal = 1 if horizontal else -1  # no eixo Y, o valor cresce para cima
    pos = _marcacoes(binaria, eixos, horizontal)
    if len(pos) >= 2:
        dist = sorted(abs(p - origem) for p in pos)
        espacos = np.diff([0.0] + dist)
        passo = float(np.median(espacos))
        # Marcações regulares: cada intervalo vale 1.
        if passo > 4 and np.all(np.abs(espacos - passo) <= 0.25 * passo):
            a = sinal / passo
            marcas = [(origem + sinal * passo * k, float(k)) for k in range(1, len(dist) + 1)]
            return Escala(a, -a * origem, marcas), "cada marcação do eixo vale 1"
    comprimento = (eixos.x_fim - origem) if horizontal else (origem - eixos.y_topo)
    a = sinal * 10 / max(1, comprimento)
    return Escala(a, -a * origem, []), "escala proporcional de 0 a 10"


def _ocr_faixas_dos_eixos(img_bgr: np.ndarray, eixos: Eixos) -> list[Texto]:
    """OCR ampliado (3x) da faixa abaixo do eixo X e da faixa à esquerda do eixo Y."""
    alt, larg = img_bgr.shape[:2]
    faixas = [
        (max(0, eixos.x_eixo_y - int(0.06 * larg)), eixos.faixa_x[1], larg, min(alt, eixos.faixa_x[1] + int(0.12 * alt))),
        (0, max(0, eixos.y_topo - int(0.04 * alt)), eixos.faixa_y[0] + 3, min(alt, eixos.y_base + int(0.06 * alt))),
    ]
    textos = []
    for x1, y1, x2, y2 in faixas:
        recorte = img_bgr[y1:y2, x1:x2]
        if recorte.size == 0:
            continue
        ampliado = cv2.resize(recorte, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        ampliado = cv2.copyMakeBorder(ampliado, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        for t in ler_textos(ampliado):
            if como_numero(t.texto) is None:
                continue
            textos.append(Texto(t.texto, x1 + (t.x1 - 20) / 3, y1 + (t.y1 - 20) / 3,
                                x1 + (t.x2 - 20) / 3, y1 + (t.y2 - 20) / 3, t.confianca))
    return textos


# ---------------------------------------------------------------- rótulos

def rotulos(textos: list[Texto], eixos: Eixos) -> tuple[str, str]:
    nao_numericos = [t for t in textos if como_numero(t.texto) is None and len(t.texto) <= 20]
    # Eixo X: texto perto da ponta direita do eixo X.
    # O rótulo é o texto mais próximo da ponta do eixo (e não, por exemplo, um
    # título ou uma legenda mais longe).
    def distancia(t, x, y):
        dx = max(t.x1 - x, 0, x - t.x2)
        dy = max(t.y1 - y, 0, y - t.y2)
        return (dx * dx + dy * dy) ** 0.5

    rot_x = ""
    cand_x = [t for t in nao_numericos if t.cx > eixos.x_eixo_y and abs(t.cy - eixos.y_eixo_x) < 0.25 * max(1, eixos.y_eixo_x)]
    if cand_x:
        rot_x = min(cand_x, key=lambda t: distancia(t, eixos.x_fim, eixos.y_eixo_x)).texto
    rot_y = ""
    cand_y = [t for t in nao_numericos if t.cy < eixos.y_eixo_x and abs(t.cx - eixos.x_eixo_y) < 0.3 * max(1, eixos.x_fim - eixos.x_eixo_y)]
    if cand_y:
        rot_y = min(cand_y, key=lambda t: distancia(t, eixos.x_eixo_y, eixos.y_topo)).texto
    return _limpar_rotulo(rot_x), _limpar_rotulo(rot_y)


def _limpar_rotulo(r: str) -> str:
    r = r.replace("（", "(").replace("）", ")")
    r = re.sub(r"\s*\(\s*", " (", r).replace(" )", ")").strip()
    # A ponta da seta do eixo costuma ser lida como "A" ou "^" grudado no rótulo.
    r = re.sub(r"(\))\s*[A^▲△>]+$", r"\1", r)
    r = re.sub(r"^[\^▲△<]+\s*", "", r)
    return r.strip()


# ---------------------------------------------------------------- curva

def extrair_curva(binaria: np.ndarray, eixos: Eixos, textos: list[Texto], cinza: np.ndarray | None = None) -> np.ndarray:
    """Pontos (x, y) em pixels da curva principal, um por coluna."""
    if cinza is None:
        cinza = 255 - binaria
    img = binaria.copy()
    alt, larg = img.shape
    # Apaga os textos.
    for t in textos:
        cv2.rectangle(img, (int(t.x1) - 2, int(t.y1) - 2), (int(t.x2) + 2, int(t.y2) + 2), 0, -1)
    # Limita à área do gráfico (acima do eixo X e à direita do eixo Y).
    area = np.zeros_like(img)
    # Abaixo do eixo X a linha pode continuar mesmo quando o eixo Y não desce (valores negativos).
    fundo = max(eixos.y_base, min(alt, eixos.y_eixo_x + (eixos.y_eixo_x - eixos.y_topo) // 2))
    area[max(0, eixos.y_topo):fundo, eixos.faixa_y[1] + 2:eixos.x_fim] = 255
    img = cv2.bitwise_and(img, area)
    # Apaga o traço do eixo X, com a espessura medida (o eixo Y já está fora da área).
    img[max(0, eixos.faixa_x[0] - 1):eixos.faixa_x[1] + 2, :] = 0
    # Apaga as pontas das setas dos eixos (o triângulo no fim de cada eixo).
    larg_eixo = eixos.x_fim - eixos.x_eixo_y
    alt_eixo = eixos.y_eixo_x - eixos.y_topo
    ry, rx = max(6, int(0.05 * alt)), max(6, int(0.05 * larg))
    img[max(0, eixos.y_eixo_x - ry):eixos.y_eixo_x + ry, max(0, eixos.x_fim - int(0.08 * larg_eixo)):] = 0
    img[:eixos.y_topo + int(0.08 * alt_eixo), max(0, eixos.x_eixo_y - rx):eixos.x_eixo_y + rx] = 0
    # Apaga a grade e molduras: linhas retas que atravessam quase toda a área.
    # Uma linha assim só é mantida se parecer a curva (um trecho constante longo):
    # mais escura e mais grossa que as outras linhas paralelas.
    largura_area = eixos.x_fim - eixos.x_eixo_y
    altura_area = fundo - eixos.y_topo
    for horizontal, minimo in ((True, largura_area), (False, altura_area)):
        linhas = []
        for pos, i, f in _segmentos(img, horizontal, max(15, int(0.8 * minimo))):
            a, b = _faixa(img, pos, i, f, horizontal)
            trecho = cinza[a:b + 1, i:f] if horizontal else cinza[i:f, a:b + 1]
            linhas.append((a, b, i, f, b - a + 1, float(trecho.mean()) if trecho.size else 255.0))
        for a, b, i, f, esp, tom in linhas:
            # Linha que continua para fora dos eixos é moldura ou grade, nunca a curva.
            if horizontal:
                fora = binaria[a:b + 1, max(0, eixos.faixa_y[0] - 15):max(0, eixos.faixa_y[0] - 3)]
            else:
                fora = binaria[max(0, eixos.y_topo - 15):max(0, eixos.y_topo - 3), a:b + 1]
            if fora.size and (fora > 127).mean() > 0.6:
                if horizontal:
                    img[max(0, a - 1):b + 2, i:f] = 0
                else:
                    img[i:f, max(0, a - 1):b + 2] = 0
                continue
            outras = [l for l in linhas if l[0] != a]
            if outras:
                esp_outras = float(np.median([l[4] for l in outras]))
                tom_outras = float(np.median([l[5] for l in outras]))
                parece_curva = esp >= 1.5 * esp_outras and tom <= tom_outras - 25
            else:
                parece_curva = tom < 110  # linha escura sozinha: provavelmente a curva
            if parece_curva:
                continue
            if horizontal:
                img[max(0, a - 1):b + 2, i:f] = 0
            else:
                img[i:f, max(0, a - 1):b + 2] = 0
    # Componentes conectados: cada traço de um tracejado é um pedaço pequeno.
    # (Sem fechamento morfológico, que uniria os traços de tracejados finos.)
    n, rotulos_cc, stats, _ = cv2.connectedComponentsWithStats(img, connectivity=8)
    if n <= 1:
        return np.empty((0, 2))
    tracejados = _tracejados(stats)
    extensao = np.maximum(stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT])
    maior = max((e for i, e in enumerate(extensao) if i + 1 not in tracejados), default=0)
    if maior == 0:
        return np.empty((0, 2))
    manter = [i + 1 for i, e in enumerate(extensao)
              if i + 1 not in tracejados and e >= max(0.08 * maior, 0.05 * largura_area)]
    mascara = np.isin(rotulos_cc, manter)
    return _seguir_linha(mascara)


def _tracejados(stats: np.ndarray) -> set[int]:
    """Componentes que formam linhas tracejadas.

    Um tracejado são vários pedaços retos e finos, alinhados na mesma linha (ou
    coluna) e de tamanho parecido. Um trecho reto da curva fica sozinho, ou é
    muito maior que os pedaços alinhados com ele.
    """
    resultado: set[int] = set()
    for horizontal in (True, False):
        pecas = []
        for i in range(1, len(stats)):
            x, y, w, h, _ = stats[i]
            comp, esp = (w, h) if horizontal else (h, w)
            if esp <= 14 and comp >= 2 * esp:
                centro = y + h / 2 if horizontal else x + w / 2
                pecas.append((centro, comp, i))
        pecas.sort()
        grupo: list[tuple[float, int, int]] = []
        for peca in pecas + [(float("inf"), 0, -1)]:
            if grupo and peca[0] - grupo[-1][0] > 4:
                if len(grupo) >= 2:
                    comps = sorted(c for _, c, _ in grupo)
                    maior, segundo = comps[-1], comps[-2]
                    for _, c, i in grupo:
                        # O maior pedaço só é tracejado se não for muito maior que o segundo.
                        if c < maior or maior <= 3 * segundo:
                            resultado.add(i)
                grupo = []
            grupo.append(peca)
    return resultado


def _seguir_linha(mascara: np.ndarray) -> np.ndarray:
    """Percorre as colunas e, em cada uma, escolhe o traço mais próximo do anterior.

    Assim, sobras de linhas verticais (tracejados, grade) que cruzam a curva não
    puxam o ponto para cima ou para baixo.
    """
    colunas = []
    espessuras = []
    for x in range(mascara.shape[1]):
        ys = np.where(mascara[:, x])[0]
        if not len(ys):
            continue
        quebras = np.where(np.diff(ys) > 1)[0] + 1
        trechos = [(int(t[0]), int(t[-1])) for t in np.split(ys, quebras)]
        colunas.append((x, trechos))
        espessuras += [f - i + 1 for i, f in trechos]
    if not colunas:
        return np.empty((0, 2))
    espessura = float(np.median(espessuras))
    pontos = []
    anterior = None
    for x, trechos in colunas:
        if anterior is None:
            # Começa pelo traço com espessura típica de linha (não por uma vertical).
            i, f = min(trechos, key=lambda t: abs((t[1] - t[0] + 1) - espessura))
            y = (i + f) / 2
        else:
            def distancia(t):
                i, f = t
                return 0 if i <= anterior <= f else min(abs(i - anterior), abs(f - anterior))
            i, f = min(trechos, key=distancia)
            if f - i + 1 > 3 * espessura:
                # Traço vertical: segue pela ponta mais próxima do ponto anterior.
                y = float(min(max(anterior, i + espessura / 2), f - espessura / 2))
            else:
                y = (i + f) / 2
        pontos.append((x, y))
        anterior = y
    return np.array(pontos, float)


def simplificar(pontos: np.ndarray, tolerancia: float) -> np.ndarray:
    if len(pontos) < 3:
        return pontos
    aprox = cv2.approxPolyDP(pontos.astype(np.float32).reshape(-1, 1, 2), tolerancia, False)
    return aprox.reshape(-1, 2)


def _arredondar(v: float, passo: float) -> float:
    """Arredonda para meia marcação quando está perto dela; senão, para 1/10 da marcação."""
    if passo <= 0:
        return round(v, 3)
    meio = passo / 2
    perto = round(v / meio) * meio
    if abs(v - perto) <= 0.12 * passo:
        return round(perto, 6)
    fino = passo / 10
    return round(round(v / fino) * fino, 6)


# ---------------------------------------------------------------- principal

@dataclass
class Resultado:
    x_data: list[float] = field(default_factory=list)
    y_data: list[float] = field(default_factory=list)
    x_axis_label_text: str = ""
    y_axis_label_text: str = ""
    marcas_x: list[float] = field(default_factory=list)
    marcas_y: list[float] = field(default_factory=list)
    valores_estimados: bool = False  # True quando a escala de algum eixo foi estimada
    avisos: list[str] = field(default_factory=list)


def ler_grafico(img_bgr: np.ndarray) -> Resultado:
    res = Resultado()
    # Gráficos pequenos: amplia para o OCR e a morfologia funcionarem melhor.
    alt, larg = img_bgr.shape[:2]
    escala = 1.0
    if max(alt, larg) < 800:
        escala = 800 / max(alt, larg)
        img_bgr = cv2.resize(img_bgr, None, fx=escala, fy=escala, interpolation=cv2.INTER_CUBIC)
        alt, larg = img_bgr.shape[:2]
    cinza = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, binaria = cv2.threshold(cinza, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    textos = ler_textos(img_bgr)
    eixos = achar_eixos(binaria, textos)
    if eixos is None:
        res.avisos.append("Não foi possível encontrar os eixos do gráfico.")
        return res

    res.x_axis_label_text, res.y_axis_label_text = rotulos(textos, eixos)
    ex, ey, avisos = calibrar(textos, eixos, alt, larg)
    if ex is None or ey is None:
        # Números pequenos: lê de novo as faixas dos eixos ampliadas.
        extras = _ocr_faixas_dos_eixos(img_bgr, eixos)
        if extras:
            textos = textos + extras
            ex2, ey2, _ = calibrar(textos, eixos, alt, larg)
            ex, ey = ex or ex2, ey or ey2
    res.avisos += avisos
    if ex:
        res.marcas_x = sorted(v for _, v in ex.marcas)
    if ey:
        res.marcas_y = sorted(v for _, v in ey.marcas)
    if ex is None or ey is None:
        # Sem números suficientes: estima a escala a partir das marcações (risquinhos
        # ou grade) de cada eixo; sem elas, usa uma escala proporcional de 0 a 10.
        res.valores_estimados = True
        for nome, horizontal in (("X", True), ("Y", False)):
            if (ex if horizontal else ey) is not None:
                continue
            escala, como = estimar_escala(binaria, eixos, horizontal)
            if horizontal:
                ex = escala
                res.marcas_x = [round(v, 6) for _, v in escala.marcas]
            else:
                ey = escala
                res.marcas_y = [round(v, 6) for _, v in escala.marcas]
            res.avisos.append(f"O eixo {nome} não tem números: os valores foram estimados ({como}). Confira.")

    curva = extrair_curva(binaria, eixos, textos, cinza)
    if len(curva) < 2:
        res.avisos.append("Não foi possível encontrar a linha do gráfico.")
        return res
    if not res.x_axis_label_text:
        res.avisos.append("Rótulo do eixo X não encontrado.")
    if not res.y_axis_label_text:
        res.avisos.append("Rótulo do eixo Y não encontrado.")

    # Divide a curva onde ela some (trecho sobre o eixo X, que foi apagado).
    tol = max(2.0, 0.01 * max(alt, larg))
    salto = max(6, int(0.02 * larg))
    # Também corta onde a linha pula de altura de uma coluna para a seguinte.
    pulo = max(10, 0.1 * alt)
    cortes = np.where((np.diff(curva[:, 0]) > salto) | (np.abs(np.diff(curva[:, 1])) > pulo))[0] + 1
    margem_eixo = max(8, 3 * (eixos.faixa_x[1] - eixos.faixa_x[0] + 1))
    trechos = [
        t for t in np.split(curva, cortes)
        if len(t) >= max(5, 0.04 * larg)
        # Pedaços colados ao eixo X são sobra do próprio eixo (a ponta da seta, por exemplo).
        and not (np.all(np.abs(t[:, 1] - eixos.y_eixo_x) <= margem_eixo) and np.ptp(t[:, 1]) <= margem_eixo / 2)
    ]
    if not trechos:
        res.avisos.append("Não foi possível encontrar a linha do gráfico.")
        return res
    pontos_lista = []
    for i, trecho in enumerate(trechos):
        if i > 0 and trecho[0][0] - pontos_lista[-1][0] <= salto:
            pass  # salto vertical: liga direto ao trecho seguinte
        elif i > 0:
            fim_ant = pontos_lista[-1]
            ini = trecho[0]
            # A linha some quando está sobre o eixo X (que foi apagado): liga passando por ele.
            pontos_lista.append(np.array([fim_ant[0], eixos.y_eixo_x], float))
            pontos_lista.append(np.array([ini[0], eixos.y_eixo_x], float))
            res.avisos.append(
                "Um trecho da linha não foi encontrado e foi considerado sobre o eixo X "
                f"(entre {ex.valor(fim_ant[0]):.3g} e {ex.valor(ini[0]):.3g}). Confira."
            )
        pontos_lista.extend(simplificar(trecho, tolerancia=tol))
    pontos = np.array(pontos_lista)
    # Se a curva começa colada ao eixo Y, estende o primeiro trecho até ele.
    if len(pontos) >= 2 and 0 < pontos[0][0] - eixos.x_eixo_y <= 0.05 * (eixos.x_fim - eixos.x_eixo_y):
        (x0, y0), (x1, y1) = pontos[0], pontos[1]
        inclinacao = (y1 - y0) / (x1 - x0) if x1 != x0 else 0.0
        pontos[0] = (eixos.x_eixo_y, y0 - inclinacao * (x0 - eixos.x_eixo_y))
    # Sem marcações (escala proporcional de 0 a 10), arredonda para 0,1.
    passo_x = float(np.median(np.diff(res.marcas_x))) if len(res.marcas_x) > 1 else 1.0
    passo_y = float(np.median(np.diff(res.marcas_y))) if len(res.marcas_y) > 1 else 1.0
    xs = [_arredondar(ex.valor(px), passo_x) for px, _ in pontos]
    ys = [_arredondar(ey.valor(py), passo_y) for _, py in pontos]
    # Remove pontos repetidos seguidos.
    for x, y in zip(xs, ys):
        if res.x_data and res.x_data[-1] == x and res.y_data[-1] == y:
            continue
        res.x_data.append(float(x))
        res.y_data.append(float(y))
    return res
