"""Roda a API (ML1 + leitura) nas questões coletadas e gera um relatório para conferência.

Uso: python -m tests.validar_questoes [pasta] [gabarito]
     (padrão: tests/imagens/questoes_muv e tests/gabarito_questoes_muv.json)

Precisa do questoes.json gerado por tests/coletar_questoes.py. Para cada imagem
faz o mesmo que a rota /processar/: detecta os gráficos, recorta e lê. Salva
os recortes em recortes/, o resultado em relatorio.json e uma página
relatorio.html que mostra lado a lado a imagem, o recorte, a leitura e o
enunciado, com a resposta oficial, para conferir à mão.

O gabarito ({"arquivo#n": {"x": [...], "y": [...]}, ...}) foi feito à mão,
olhando cada figura; ele só tem os valores dos gráficos, e por isso fica no
repositório, ao contrário das imagens. A leitura é comparada com ele usando o
mesmo critério de tests/avaliacao.py.
"""
from __future__ import annotations

import html
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import cv2

from app.main import CLASSE_GRAFICO, detector, recorte_do_grafico
from app.leitura import ler_grafico


def confere(leitura: dict, esperado: dict) -> bool:
    """Compara a leitura com o gabarito.

    - {"x": [...], "y": [...]}: todos os vértices lidos com erro de até 1/5 da
      marcação (passo_x/passo_y) e no máximo 2 pontos sobrando;
    - {"forma": "sobe"|"desce"}: gráfico sem números; só a tendência conta;
    - {"nao_e_grafico": true}: a detecção foi um falso positivo (sempre erro);
    - {"duas_curvas": true}: o gráfico tem mais de uma curva (a leitura lê só uma: erro).
    """
    pts = list(zip(leitura["x_data"], leitura["y_data"]))
    if esperado.get("nao_e_grafico") or esperado.get("duas_curvas"):
        return False
    if "forma" in esperado:
        if len(pts) < 2:
            return False
        subida = pts[-1][1] - pts[0][1]
        return subida > 0 if esperado["forma"] == "sobe" else subida < 0
    ex, ey = esperado["x"], esperado["y"]
    px = esperado.get("passo_x") or (min(abs(b - a) for a, b in zip(ex, ex[1:]) if b != a) if len(ex) > 1 else 1)
    py = esperado.get("passo_y") or (max(abs(v) for v in ey) or 1) / 4
    for x, y in zip(ex, ey):
        if not any(abs(x - a) <= px / 5 + 1e-9 and abs(y - b) <= py / 5 + 1e-9 for a, b in pts):
            return False
    return len(pts) - len(ex) <= 2


def main() -> None:
    pasta = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "imagens" / "questoes_muv"
    questoes = json.loads((pasta / "questoes.json").read_text(encoding="utf-8"))
    gabarito_arq = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / "gabarito_questoes_muv.json"
    gabarito = json.loads(gabarito_arq.read_text(encoding="utf-8")) if gabarito_arq.exists() else {}
    (pasta / "recortes").mkdir(exist_ok=True)

    itens, tempos = [], []
    for q in questoes:
        for nome in q["imagens"]:
            img = cv2.imread(str(pasta / nome))
            if img is None:
                itens.append(dict(questao=q, arquivo=nome, erro="imagem ilegível", graficos=[]))
                continue
            t0 = time.perf_counter()
            graficos = []
            for d in detector().detectar(img):
                if d.classe != CLASSE_GRAFICO:
                    continue
                x1, y1, x2, y2 = recorte_do_grafico(img, d)
                recorte = img[y1:y2, x1:x2]
                if recorte.size == 0:
                    continue
                n = len(graficos) + 1
                chave = f"{nome}#{n}"
                rec_nome = f"recortes/{Path(nome).stem}-{n}.jpg"
                cv2.imwrite(str(pasta / rec_nome), recorte)
                leitura = asdict(ler_grafico(recorte))
                g = dict(chave=chave, confianca=round(d.confianca, 3), recorte=rec_nome, leitura=leitura)
                if chave in gabarito:
                    g["acertou"] = confere(leitura, gabarito[chave])
                    g["nota"] = gabarito[chave].get("nota", "")
                graficos.append(g)
            tempos.append(time.perf_counter() - t0)
            itens.append(dict(questao=q, arquivo=nome, graficos=graficos))

    imgs = [i for i in itens if "erro" not in i]
    com_grafico = [i for i in imgs if i["graficos"]]
    lidos = [g for i in com_grafico for g in i["graficos"] if g["leitura"]["x_data"]]
    conferidos = [g for i in com_grafico for g in i["graficos"] if "acertou" in g]
    resumo = dict(
        questoes=len(questoes), imagens=len(imgs),
        imagens_com_grafico_detectado=len(com_grafico),
        graficos_detectados=sum(len(i["graficos"]) for i in com_grafico),
        graficos_com_pontos_lidos=len(lidos),
        graficos_com_escala_estimada=sum(1 for g in lidos if g["leitura"]["valores_estimados"]),
        conferidos_com_gabarito=len(conferidos),
        acertos=sum(g["acertou"] for g in conferidos),
        tempo_medio_s=round(sum(tempos) / len(tempos), 2) if tempos else None,
    )
    (pasta / "relatorio.json").write_text(json.dumps(dict(resumo=resumo, itens=itens), ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    (pasta / "relatorio.html").write_text(pagina(resumo, itens), encoding="utf-8")
    for i in itens:
        for g in i["graficos"]:
            if "acertou" in g:
                nota = gabarito[g["chave"]].get("nota", "")
                print(f"{'ok  ' if g['acertou'] else 'ERRO'} {g['chave']:22s} x={g['leitura']['x_data']} y={g['leitura']['y_data']}  {nota}")
        if not i["graficos"]:
            print(f"--   {i['arquivo']:22s} nenhum gráfico detectado")
    print(json.dumps(resumo, ensure_ascii=False, indent=1))
    print(f"relatório: {pasta / 'relatorio.html'}")


def pagina(resumo: dict, itens: list[dict]) -> str:
    e = html.escape
    linhas = []
    for i in itens:
        q = i["questao"]
        gs = "".join(
            f"<div class=g><img src='{e(g['recorte'])}'><pre>{e(json.dumps(g['leitura'], ensure_ascii=False, indent=1))}</pre>"
            f"<p><b>{e(g['chave'])}</b> · confiança {g['confianca']}"
            + (f" · {'acertou' if g['acertou'] else 'errou'}" if "acertou" in g else "")
            + (f" · {e(g['nota'])}" if g.get("nota") else "") + "</p></div>"
            for g in i["graficos"]
        ) or "<p class=nada>Nenhum gráfico detectado.</p>"
        alts = "<br>".join(f"{e(k)}) {e(v)}" for k, v in q["alternativas"].items())
        linhas.append(
            f"<section><h2>{e(i['arquivo'])} · {e(q['banca'] or q['site'])} · questão {q['numero']}</h2>"
            f"<div class=lin><img class=orig src='{e(i['arquivo'])}'><div>{gs}</div>"
            f"<div class=txt><p>{e(q['enunciado']).replace(chr(10), '<br>')}</p><p>{alts}</p>"
            f"<p><b>Correta: {e(q['correta'])}</b></p><p><a href='{e(q['pagina'])}'>fonte</a></p></div></div></section>"
        )
    res = "".join(f"<li>{e(k.replace('_', ' '))}: <b>{v}</b></li>" for k, v in resumo.items())
    return f"""<!DOCTYPE html><html lang=pt-BR><meta charset=utf-8><title>Validação em questões de MUV</title>
<style>body{{font:14px system-ui;margin:24px;max-width:1500px}}section{{border-top:1px solid #ccc;padding:12px 0}}
.lin{{display:grid;grid-template-columns:1fr 1.3fr 1fr;gap:16px;align-items:start}}img{{max-width:100%}}
pre{{font-size:11px;white-space:pre-wrap;background:#f4f4f4;padding:6px}}.nada{{color:#a00}}h2{{font-size:15px}}</style>
<h1>Validação da leitura em questões de MUV</h1><ul>{res}</ul>{''.join(linhas)}</html>"""


if __name__ == "__main__":
    main()
