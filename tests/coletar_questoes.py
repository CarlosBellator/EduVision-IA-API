"""Coleta questões de MUV com gráfico para validar a leitura em questões reais.

Uso: python tests/coletar_questoes.py [pasta_de_saida]

Lê as páginas de exercícios de cinemática do Brasil Escola e do Mundo Educação
(o robots.txt dos dois permite), guarda as questões que têm imagem no
enunciado e baixa essas imagens. A saída padrão é tests/imagens/questoes_muv/,
que está no .gitignore: as questões têm direitos autorais e não são
redistribuídas no repositório.

Gera questoes.json com, para cada questão: site, página, número, banca,
enunciado, alternativas, letra correta, resolução e os arquivos das imagens.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

AGENTE = "Mozilla/5.0 (X11; Linux x86_64) EduVisionValidacao/1.0 (pesquisa academica)"
ESPERA = 2.0  # segundos entre requisições

BE = "https://exercicios.brasilescola.uol.com.br/exercicios-fisica/"
ME = "https://exercicios.mundoeducacao.uol.com.br/exercicios-fisica/"
PAGINAS = [
    BE + "exercicios-sobre-os-graficos-do-muv.htm",
    BE + "exercicios-sobre-movimento-uniformemente-variado.htm",
    BE + "exercicios-sobre-movimento-retilineo-uniformemente-variado-mruv.htm",
    BE + "exercicios-sobre-funcao-horaria-muv.htm",
    BE + "exercicios-sobre-movimento-uniformemente-acelerado-2.htm",
    BE + "exercicios-sobre-aceleracao.htm",
    BE + "exercicios-sobre-aceleracao-escalar.htm",
    BE + "exercicios-sobre-aceleracao-escalar-media-instantanea.htm",
    BE + "exercicios-sobre-equacao-torricelli.htm",
    BE + "exercicios-sobre-torricelli.htm",
    BE + "exercicios-sobre-cinematica.htm",
    BE + "exercicios-sobre-cinematica-escalar.htm",
    BE + "exercicios-sobre-movimento-queda-livre.htm",
    BE + "exercicios-sobre-movimento-progressivo-retrogrado.htm",
    ME + "exercicios-sobre-diagrama-horario-muv.htm",
    ME + "exercicios-sobre-movimento-uniformemente-variado.htm",
    ME + "exercicios-sobre-o-movimento-acelerado-e-retardado.htm",
    ME + "exercicios-sobre-aceleracao.htm",
    ME + "exercicios-sobre-equacao-torricelli.htm",
    ME + "exercicios-sobre-queda-livre.htm",
    ME + "exercicios-sobre-movimento-queda-livre-lancamento-vertical.htm",
]

_ultima = 0.0


def baixar(url: str) -> bytes:
    global _ultima
    espera = ESPERA - (time.monotonic() - _ultima)
    if espera > 0:
        time.sleep(espera)
    if urllib.parse.urlparse(url).scheme not in ("http", "https"):
        raise ValueError(f"esquema não permitido: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": AGENTE})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read()
    finally:
        _ultima = time.monotonic()


def texto(trecho: str) -> str:
    trecho = re.sub(r"<img[^>]*>", " [imagem] ", trecho)
    trecho = re.sub(r"</p>|<br\s*/?>", "\n", trecho)
    trecho = html.unescape(re.sub(r"<[^>]+>", "", trecho))
    linhas = [re.sub(r"[ \t\xa0]+", " ", l).strip() for l in trecho.splitlines()]
    return "\n".join(l for l in linhas if l)


def imagens(pagina: str, trecho: str) -> list[str]:
    """URLs absolutas das imagens; ignora as que não são http(s), como file:///C:/... coladas do Word."""
    urls = (urllib.parse.urljoin(pagina, html.unescape(s)) for s in re.findall(r'<img[^>]*\bsrc="([^"]+)"', trecho))
    return [u for u in urls if urllib.parse.urlparse(u).scheme in ("http", "https")]


def banca(enunciado: str) -> str:
    m = re.match(r"\s*\(([^)]{2,40})\)", enunciado)
    return m.group(1).strip() if m else ""


def entre(fonte: str, inicio: int, padrao_fim: str) -> str:
    m = re.compile(padrao_fim).search(fonte, inicio)
    return fonte[inicio:m.start() if m else len(fonte)]


def brasil_escola(pagina: str, fonte: str) -> list[dict]:
    questoes = []
    cartoes = re.split(r'<li class="questao-card"', fonte)[1:]
    for cartao in cartoes:
        ident = re.search(r'data-q="(\d+)"', cartao)
        correta = re.search(r'data-letra-correta="([A-E])"', cartao)
        num = re.search(r'questao-num">\s*Questão\s*(\d+)', cartao)
        m = re.search(r'<div class="questao-enunciado">', cartao)
        if not (ident and m):
            continue
        enun = entre(cartao, m.end(), r'<ul class="questao-opcoes"|<div class="questao-acoes"')
        alts = {
            l: texto(t)
            for l, t in re.findall(
                r'data-letra="([A-E])">.*?questao-opcao-texto">(.*?)</span>', cartao, re.S)
        }
        r = re.search(r'<div class="questao-resposta-inner">', cartao)
        resol = entre(cartao, r.end(), r"</li>") if r else ""
        questoes.append(dict(
            site="brasilescola", id=ident.group(1), numero=int(num.group(1)) if num else None,
            enunciado=texto(enun), imagens_url=imagens(pagina, enun), alternativas=alts,
            correta=correta.group(1) if correta else "", resolucao=texto(resol),
        ))
    return questoes


def mundo_educacao(pagina: str, fonte: str) -> list[dict]:
    respostas = {}
    for m in re.finditer(r'<div id="resposta-(\d+)" class="resposta-item">', fonte):
        respostas[m.group(1)] = entre(fonte, m.end(), r'<div class="resposta-item_bottom"')
    questoes = []
    for m in re.finditer(r'<div class="question" id="questao-(\d+)">', fonte):
        ident = m.group(1)
        bloco = entre(fonte, m.end(), r'<div class="info-box__bottom"')
        num = re.search(r"Questão\s*(\d+)", bloco)
        e = re.search(r'<div class="exerc-questoes">', bloco)
        enun_html = bloco[e.end():] if e else bloco
        enun = texto(enun_html)
        alts = {}
        for linha in enun.splitlines():
            a = re.match(r"([a-eA-E])\)\s*(.+)", linha)
            if a:
                alts[a.group(1).upper()] = a.group(2)
        resol = texto(respostas.get(ident, ""))
        letra = re.search(r"\b[Ll]etra\s+([A-Ea-e])\b|[Aa]lternativa\s+([A-Ea-e])\b", resol)
        questoes.append(dict(
            site="mundoeducacao", id=ident, numero=int(num.group(1)) if num else None,
            enunciado=enun, imagens_url=imagens(pagina, enun_html), alternativas=alts,
            correta=(letra.group(1) or letra.group(2)).upper() if letra else "",
            resolucao=re.sub(r"^Resposta Questão \d+\n", "", resol),
        ))
    return questoes


def main() -> None:
    saida = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "imagens" / "questoes_muv"
    saida.mkdir(parents=True, exist_ok=True)
    arquivo = saida / "questoes.json"
    todas: list[dict] = []
    vistos_img: dict[str, str] = {}  # hash do conteúdo -> arquivo (mesma figura em duas páginas)
    vistas_q: set[tuple[str, str]] = set()

    for pagina in PAGINAS:
        try:
            fonte = baixar(pagina).decode("utf-8", "replace")
        except Exception as erro:  # página removida ou fora do ar: segue com as outras
            print(f"falhou {pagina}: {erro}")
            continue
        extrair = brasil_escola if "brasilescola" in pagina else mundo_educacao
        qs = [q for q in extrair(pagina, fonte) if q["imagens_url"]]
        print(f"{len(qs):2d} com imagem  {pagina}")
        for q in qs:
            if (q["site"], q["id"]) in vistas_q:
                continue
            vistas_q.add((q["site"], q["id"]))
            q["pagina"] = pagina
            q["banca"] = banca(q["enunciado"])
            q["imagens"] = []
            for i, url in enumerate(q["imagens_url"], 1):
                try:
                    dados = baixar(url)
                except Exception as erro:
                    print(f"   imagem falhou {url}: {erro}")
                    continue
                h = hashlib.sha1(dados).hexdigest()
                if h not in vistos_img:
                    ext = Path(urllib.parse.urlparse(url).path).suffix.lower() or ".jpg"
                    nome = f"{q['site'][:2]}-{q['id']}-{i}{ext}"
                    (saida / nome).write_bytes(dados)
                    vistos_img[h] = nome
                q["imagens"].append(vistos_img[h])
            if q["imagens"]:
                todas.append(q)
        arquivo.write_text(json.dumps(todas, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\n{len(todas)} questões, {len(vistos_img)} imagens em {saida}")


if __name__ == "__main__":
    main()
