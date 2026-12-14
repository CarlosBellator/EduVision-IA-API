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


# ---------------------------------------------------------------- inclinação

INCLINACAO_MAXIMA = 12.0  # graus; acima disso, a foto precisa ser refeita


def medir_inclinacao(binaria: np.ndarray) -> float | None:
    """Inclinação dos eixos em graus (positiva quando a imagem está girada no sentido horário).

    Usa as linhas retas longas (Hough). Numa foto torta, as linhas quase horizontais
    e as quase verticais giram juntas, pelo mesmo ângulo. Uma linha da curva
    inclinada não tem uma vertical acompanhando, então só conta quando as duas
    direções concordam.
    """
    alt, larg = binaria.shape
    minimo = int(0.3 * min(alt, larg))
    linhas = cv2.HoughLinesP(binaria, 1, np.pi / 720, threshold=max(30, minimo // 2),
                             minLineLength=minimo, maxLineGap=4)
    if linhas is None:
        return None
    horizontais, verticais = [], []
    for x1, y1, x2, y2 in linhas.reshape(-1, 4):
        ang = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        comp = float(np.hypot(x2 - x1, y2 - y1))
        ang = (ang + 90) % 180 - 90  # entre -90 e 90
        if abs(ang) <= INCLINACAO_MAXIMA + 1:
            horizontais.append((ang, comp))
        elif abs(abs(ang) - 90) <= INCLINACAO_MAXIMA + 1:
            verticais.append((ang - 90 if ang > 0 else ang + 90, comp))
    if not horizontais or not verticais:
        return None

    def mediana_ponderada(pares):
        pares = sorted(pares)
        pesos = np.cumsum([c for _, c in pares])
        return pares[int(np.searchsorted(pesos, pesos[-1] / 2))][0]

    h, v = mediana_ponderada(horizontais), mediana_ponderada(verticais)
    if abs(h - v) > 1.5:
        return None
    return (h + v) / 2


def girar(img: np.ndarray, graus: float, fundo=255) -> np.ndarray:
    """Gira a imagem (anti-horário para graus positivos) sem cortar os cantos."""
    alt, larg = img.shape[:2]
    m = cv2.getRotationMatrix2D((larg / 2, alt / 2), graus, 1.0)
    c, s = abs(m[0, 0]), abs(m[0, 1])
    nova_larg, nova_alt = int(alt * s + larg * c), int(alt * c + larg * s)
    m[0, 2] += nova_larg / 2 - larg / 2
    m[1, 2] += nova_alt / 2 - alt / 2
    valor = (fundo,) * 3 if img.ndim == 3 else fundo
    return cv2.warpAffine(img, m, (nova_larg, nova_alt), flags=cv2.INTER_CUBIC, borderValue=valor)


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


def _parece_logaritmica(pares: list[tuple[float, float]]) -> bool:
    """Marcações igualmente espaçadas cujos valores se multiplicam (1, 10, 100 ou 1, 2, 4, 8)."""
    por_valor = sorted({v: p for p, v in pares}.items())
    if len(por_valor) < 3 or por_valor[0][0] <= 0:
        return False
    valores = np.array([v for v, _ in por_valor])
    pixels = np.array([p for _, p in por_valor])
    razoes = valores[1:] / valores[:-1]
    diferencas = np.diff(valores)
    espacos = np.abs(np.diff(pixels))
    return bool(
        razoes.min() >= 1.8 and razoes.max() <= 1.25 * razoes.min()       # razão constante
        and diferencas.max() >= 2 * diferencas.min()                        # diferença não constante
        and espacos.min() > 3 and espacos.max() <= 1.35 * espacos.min()     # marcações regulares
    )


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
    for nome, pares in (("X", nx), ("Y", ny)):
        if _parece_logaritmica(pares):
            avisos.append(f"Os números do eixo {nome} crescem multiplicando (como 1, 10, 100): o eixo parece estar "
                          "em escala logarítmica, e a leitura supõe escala linear. Confira os valores.")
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
    # Número de uma marcação grudado no rótulo ("4 t (s)", "t (s) 5", "10v (m/s)"):
    # só sai quando o que sobra ainda é um rótulo com unidade entre parênteses.
    unidade = r"[^\W\d_][\w²³/]*\s?\(.+\)"
    m = re.fullmatch(rf"[−–-]?\d+(?:[.,]\d+)?\s*({unidade})", r)
    if m:
        r = m.group(1)
    m = re.fullmatch(rf"({unidade})\s*[−–-]?\d+(?:[.,]\d+)?", r)
    if m:
        r = m.group(1)
    return r.strip()


# ---------------------------------------------------------------- curva

def trechos_sobre_eixo_x(binaria: np.ndarray, eixos: Eixos, img_bgr: np.ndarray | None = None) -> list[tuple[int, int]]:
    """Colunas (início, fim) em que a linha do gráfico passa por cima do eixo X.

    Um móvel parado (v = 0 ou x = 0) desenha a linha sobre o eixo, e apagar o eixo
    apagaria esse trecho junto. Ali, a faixa do eixo fica diferente do resto dele:
    mais grossa (linha mais espessa que o eixo) ou de outra cor (linha colorida ou
    cinza sobre o eixo preto). Risquinhos, grade e tracejados também engrossam o
    eixo, mas só por poucas colunas; por isso só contam trechos compridos.
    """
    alt, larg = binaria.shape
    a, b = eixos.faixa_x
    inicio = eixos.faixa_y[1] + 4
    fim = eixos.x_fim - max(8, int(0.08 * (eixos.x_fim - eixos.x_eixo_y)))  # sem a ponta da seta
    if fim - inicio < 20:
        return []
    cols = np.arange(inicio, fim)
    # Espessura do traço escuro que contém o eixo, em cada coluna. Os limites vêm da
    # imagem binária; a espessura soma a escuridão em tons de cinza (com fração de
    # pixel), para que a borda suavizada de um eixo fino não pareça engrossar.
    y0 = max(0, a - 15)
    janela = binaria[y0:min(alt, b + 16), inicio:fim] > 127
    if img_bgr is not None:
        cinza = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        cinza = 255 - binaria
    escuro = (255.0 - cinza[y0:min(alt, b + 16), inicio:fim].astype(float)) / 255.0
    centro = (a + b) // 2 - y0
    espessura = np.zeros(len(cols))
    for k in range(len(cols)):
        col = janela[:, k]
        if not col[centro]:
            continue
        cima = centro
        while cima > 0 and col[cima - 1]:
            cima -= 1
        baixo = centro
        while baixo < len(col) - 1 and col[baixo + 1]:
            baixo += 1
        espessura[k] = escuro[max(0, cima - 2):baixo + 3, k].sum()
    base = float(np.median(espessura[espessura > 0])) if (espessura > 0).any() else float(b - a + 1)
    # Se a linha cobre quase todo o eixo, a mediana já é a espessura dela: os dois eixos
    # costumam ter a mesma espessura, e o eixo Y fica fora da área da linha.
    ya, yb = eixos.faixa_y
    alt_y = eixos.y_eixo_x - eixos.y_topo
    linhas_y = range(max(0, eixos.y_topo + alt_y // 10), min(alt, eixos.y_eixo_x - alt_y // 10))
    esp_y = float(np.median([(255.0 - cinza[r, max(0, ya - 2):yb + 3].astype(float)).sum() / 255.0
                             for r in linhas_y])) if len(linhas_y) > 5 else base
    if base - esp_y >= max(2.5, 0.6 * esp_y):
        base = esp_y
    marcado = espessura >= base + max(0.8, 0.25 * base)
    # Cor: compara o pixel mais escuro de cada coluna da faixa do eixo X com o mais
    # escuro do eixo Y, que a linha não cobre (em eixos finos o miolo suavizado varia).
    if img_bgr is not None and len(linhas_y) > 5:
        def mais_escuro(trecho: np.ndarray) -> np.ndarray:  # (n, m, 3) -> (n, 3), escuro ao longo de m
            idx = trecho.sum(axis=2).argmin(axis=1)
            return trecho[np.arange(trecho.shape[0]), idx].astype(float)
        cor_eixo = np.median(mais_escuro(img_bgr[list(linhas_y), max(0, ya - 1):yb + 2]), axis=0)
        faixa = img_bgr[max(0, a - 1):b + 2, inicio:fim].transpose(1, 0, 2)  # (colunas, linhas, 3)
        diferenca = np.linalg.norm(mais_escuro(faixa) - cor_eixo, axis=1)
        marcado |= diferenca > 70
    # Só trechos compridos (une falhas de até 3 colunas).
    minimo = max(10, int(0.04 * (eixos.x_fim - eixos.x_eixo_y)))
    trechos, atual, falhas = [], None, 0
    for k, m in enumerate(marcado):
        if m:
            atual = [k, k] if atual is None else [atual[0], k]
            falhas = 0
        elif atual is not None:
            falhas += 1
            if falhas > 3:
                trechos.append(atual)
                atual, falhas = None, 0
    if atual is not None:
        trechos.append(atual)
    return [(int(cols[i]), int(cols[f])) for i, f in trechos if f - i + 1 >= minimo]


def extrair_curva(binaria: np.ndarray, eixos: Eixos, textos: list[Texto], cinza: np.ndarray | None = None,
                  info: dict | None = None, img_bgr: np.ndarray | None = None) -> np.ndarray:
    """Pontos (x, y) em pixels da curva principal, um por coluna.

    Em ``info["varias_linhas"]`` fica True quando o gráfico parece ter mais de uma linha,
    e em ``info["sobre_eixo_x"]``, os trechos em que a linha passa por cima do eixo X.
    """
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
    # Devolve os trechos em que a linha passa por cima do eixo X (apagados junto com ele).
    sobre_eixo = trechos_sobre_eixo_x(binaria, eixos, img_bgr)
    if info is not None:
        info["sobre_eixo_x"] = sobre_eixo
    meia = max(1, (eixos.faixa_x[1] - eixos.faixa_x[0] + 1) // 2)
    for x0, x1 in sobre_eixo:
        img[max(0, eixos.y_eixo_x - meia):eixos.y_eixo_x + meia + 1, x0:x1 + 1] = 255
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
    if info is not None:
        info["varias_linhas"] = _varias_linhas(mascara)
    return _seguir_linha(mascara)


def _varias_linhas(mascara: np.ndarray) -> bool:
    """True quando muitas colunas têm dois traços finos separados (duas linhas no gráfico).

    Uma linha só tem, em cada coluna, um traço fino ou um traço alto (trecho
    vertical). Duas linhas, cruzando-se ou não, dão dois traços finos na mesma coluna.
    """
    colunas = []
    for x in range(mascara.shape[1]):
        ys = np.where(mascara[:, x])[0]
        if len(ys):
            quebras = np.where(np.diff(ys) > 1)[0] + 1
            colunas.append([(int(t[0]), int(t[-1])) for t in np.split(ys, quebras)])
    if not colunas:
        return False
    espessura = float(np.median([f - i + 1 for trechos in colunas for i, f in trechos]))
    duplas = 0
    for trechos in colunas:
        finos = [(i + f) / 2 for i, f in trechos if f - i + 1 <= 3 * espessura]
        if len(finos) >= 2 and max(finos) - min(finos) > 4 * espessura:
            duplas += 1
    return duplas >= max(10, 0.15 * len(colunas))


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


def _e_arco(trecho: np.ndarray, tolerancia: float) -> bool:
    """True quando o trecho é curvo (uma parábola explica o desvio da reta e a reta não)."""
    if len(trecho) < 8 or np.ptp(trecho[:, 0]) < 5:
        return False
    x, y = trecho[:, 0], trecho[:, 1]
    resto_reta = y - np.polyval(np.polyfit(x, y, 1), x)
    resto_parabola = y - np.polyval(np.polyfit(x, y, 2), x)
    rms_reta = float(np.sqrt(np.mean(resto_reta ** 2)))
    rms_parabola = float(np.sqrt(np.mean(resto_parabola ** 2)))
    return rms_reta > max(1.0, 0.12 * tolerancia) and rms_reta > 3 * rms_parabola


def simplificar_curva(trecho: np.ndarray, tolerancia: float) -> tuple[np.ndarray, list[bool]]:
    """Vértices do trecho e, nos arcos (MUV, parábolas), pontos intermediários.

    Devolve os pontos e, para cada um, se é um ponto intermediário de arco (que
    deve ser arredondado mais fino, porque não cai numa marcação).
    """
    base = simplificar(trecho, tolerancia)
    if len(base) < 2:
        return base, [False] * len(base)
    xs = trecho[:, 0]
    arcos = []
    for a, b in zip(base, base[1:]):
        ia, ib = int(np.searchsorted(xs, a[0])), int(np.searchsorted(xs, b[0]))
        arcos.append(_e_arco(trecho[ia:ib + 1], tolerancia))
    pontos, intermediarios = [base[0]], [False]
    for k, (a, b) in enumerate(zip(base, base[1:])):
        if arcos[k]:
            ia, ib = int(np.searchsorted(xs, a[0])), int(np.searchsorted(xs, b[0]))
            for p in simplificar(trecho[ia:ib + 1], tolerancia / 3)[1:-1]:
                pontos.append(p)
                intermediarios.append(True)
        pontos.append(b)
        # Um vértice no meio do trecho, colado a um arco, também não cai numa marcação.
        intermediarios.append(k + 1 < len(arcos) and (arcos[k] or arcos[k + 1]))
    return np.array(pontos, float), intermediarios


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

    # Foto torta: endireita antes de procurar os eixos.
    inclinacao = medir_inclinacao(binaria)
    if inclinacao is not None and 0.4 <= abs(inclinacao) <= INCLINACAO_MAXIMA + 0.5:  # folga para o erro da medida
        img_bgr = girar(img_bgr, inclinacao)
        alt, larg = img_bgr.shape[:2]
        cinza = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        _, binaria = cv2.threshold(cinza, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        if abs(inclinacao) >= 1:
            res.avisos.append(f"A imagem estava inclinada cerca de {abs(inclinacao):.0f}° e foi endireitada. Confira.")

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
            ex2, ey2, avisos2 = calibrar(textos, eixos, alt, larg)
            ex, ey = ex or ex2, ey or ey2
            avisos += [a for a in avisos2 if a not in avisos]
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

    info: dict = {}
    curva = extrair_curva(binaria, eixos, textos, cinza, info, img_bgr)
    if info.get("varias_linhas"):
        res.avisos.append("O gráfico parece ter mais de uma linha: só uma foi lida. Confira ou digite os valores das outras.")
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
    intermediarios: list[bool] = []
    for i, trecho in enumerate(trechos):
        if i > 0 and trecho[0][0] - pontos_lista[-1][0] <= salto:
            pass  # salto vertical: liga direto ao trecho seguinte
        elif i > 0:
            fim_ant = pontos_lista[-1]
            ini = trecho[0]
            # A linha some quando está sobre o eixo X (que foi apagado): liga passando por ele.
            pontos_lista.append(np.array([fim_ant[0], eixos.y_eixo_x], float))
            pontos_lista.append(np.array([ini[0], eixos.y_eixo_x], float))
            intermediarios += [False, False]
            res.avisos.append(
                "Um trecho da linha não foi encontrado e foi considerado sobre o eixo X "
                f"(entre {ex.valor(fim_ant[0]):.3g} e {ex.valor(ini[0]):.3g}). Confira."
            )
        novos, finos = simplificar_curva(trecho, tol)
        pontos_lista.extend(novos)
        intermediarios += finos
    pontos = np.array(pontos_lista)
    # Se a curva começa colada ao eixo Y, estende o primeiro trecho até ele.
    if len(pontos) >= 2 and 0 < pontos[0][0] - eixos.x_eixo_y <= 0.05 * (eixos.x_fim - eixos.x_eixo_y):
        (x0, y0), (x1, y1) = pontos[0], pontos[1]
        inclinacao = (y1 - y0) / (x1 - x0) if x1 != x0 else 0.0
        pontos[0] = (eixos.x_eixo_y, y0 - inclinacao * (x0 - eixos.x_eixo_y))
    # Sem marcações (escala proporcional de 0 a 10), arredonda para 0,1.
    passo_x = float(np.median(np.diff(res.marcas_x))) if len(res.marcas_x) > 1 else 1.0
    passo_y = float(np.median(np.diff(res.marcas_y))) if len(res.marcas_y) > 1 else 1.0
    # Pontos no meio de um arco não caem em marcações: arredonda para 1/20 da marcação.
    xs = [round(round(ex.valor(px) / (passo_x / 20)) * (passo_x / 20), 6) if fino else _arredondar(ex.valor(px), passo_x)
          for (px, _), fino in zip(pontos, intermediarios)]
    ys = [round(round(ey.valor(py) / (passo_y / 20)) * (passo_y / 20), 6) if fino else _arredondar(ey.valor(py), passo_y)
          for (_, py), fino in zip(pontos, intermediarios)]
    # Remove pontos repetidos seguidos.
    for x, y in zip(xs, ys):
        if res.x_data and res.x_data[-1] == x and res.y_data[-1] == y:
            continue
        res.x_data.append(float(x))
        res.y_data.append(float(y))
    return res
