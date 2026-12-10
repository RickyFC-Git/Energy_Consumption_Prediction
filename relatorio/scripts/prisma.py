"""Gera o diagrama PRISMA da revisão de literatura (relatorio/Figures/Theme/prisma_revisao.png).

Uso: python relatorio/scripts/prisma.py   (de qualquer pasta)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

COR = "#B08A2E"; FUNDO = "#FBF5E3"; BANDA = "#EEDDA8"; BORDA = "#7A5F1E"
fig, ax = plt.subplots(figsize=(8.5, 11.2))
ax.set_xlim(0, 100); ax.set_ylim(0, 132); ax.axis("off")

def caixa(x, y, w, h, texto, fs=9.5, mono=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc="white", ec=BORDA, lw=1))
    ax.text(x + 2, y + h/2, texto, va="center", ha="left", fontsize=fs, linespacing=1.3,
            family="monospace" if mono else None)

def seta(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=COR, lw=1.3))

def fase(y0, y1, nome):
    ax.add_patch(FancyBboxPatch((0, y0), 100, y1 - y0, boxstyle="round,pad=0,rounding_size=1.5", fc=FUNDO, ec="none"))
    ax.add_patch(FancyBboxPatch((0, y0), 6, y1 - y0, boxstyle="round,pad=0,rounding_size=1.5", fc=BANDA, ec="none"))
    ax.text(3, (y0 + y1)/2, nome, rotation=90, va="center", ha="center", fontsize=11, fontweight="bold", color=BORDA)

fase(64, 131, "Identificação")
fase(18, 62, "Triagem")
fase(0, 16, "Incluídos")

E = 10; LE = 42; D = 58; LD = 38

# query usada no Scopus
query = ('Query de pesquisa (Scopus):\n\n'
 'TITLE-ABS-KEY (\n'
 '  ( "load forecasting" OR "energy consumption forecasting"\n'
 '    OR "electricity demand forecasting" OR "energy demand prediction"\n'
 '    OR "consumption prediction" )\n'
 '  AND ( building* OR campus OR universit* )\n'
 '  AND ( "deep learning" OR "neural network*" OR lstm OR gru\n'
 '    OR "recurrent neural" OR "convolutional neural" OR transformer* )\n'
 '  AND ( "short-term" OR "short term" OR "hour-ahead" OR hourly\n'
 '    OR "day-ahead" ) )\n'
 'AND PUBYEAR > 2019 AND DOCTYPE ( ar OR re OR cp )\n'
 'AND LANGUAGE ( english )')
caixa(E, 99, 86, 29, query, fs=7.6, mono=True)
seta(E + LE/2, 99, E + LE/2, 96)

caixa(E, 68, LE, 28, "Registos identificados na base\nde dados Scopus\n(n = 869)\n\nPesquisa em título, resumo e\npalavras-chave; artigos e atas de\nconferência em inglês, desde 2020")
caixa(D, 68, LD, 28, "Registos removidos antes\nda triagem (n = 499)\n\nExcluídos por palavras-chave\nfora do âmbito (smart grids,\nedifícios residenciais, AVAC,\nmeteorologia, otimização, …)")
seta(E + LE, 82, D, 82)

caixa(E, 46, LE, 10, "Registos triados por título\ne resumo (n = 370)")
caixa(D, 46, LD, 10, "Registos excluídos\n(n = 345)")
seta(E + LE/2, 68, E + LE/2, 56)
seta(E + LE, 51, D, 51)

caixa(E, 24, LE, 12, "Artigos lidos na íntegra\ne avaliados (n = 25)")
caixa(D, 24, LD, 12, "Artigos excluídos (n = 1)\nTexto integral não obtido")
seta(E + LE/2, 46, E + LE/2, 36)
seta(E + LE, 30, D, 30)

caixa(E, 4, LE, 8, "Estudos incluídos na revisão\n(n = 24)")
seta(E + LE/2, 24, E + LE/2, 12)

plt.savefig(Path(__file__).resolve().parents[1] / "Figures" / "Theme" / "prisma_revisao.png", dpi=250, bbox_inches="tight")