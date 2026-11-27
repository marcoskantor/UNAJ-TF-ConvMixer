"""Figuras y números del análisis (se agregan a las de figuras.py; sólo necesitan results/*.json, no PyTorch).

Uso:  python figuras_analisis.py

Genera:
  figuras/f_escalera.png       de la CPU a la receta del artículo: qué cambió y cuánto subió la exactitud
  figuras/f_tasa_aprendizaje.png  curva de test de Kaggle junto al programa triangular de tasa de aprendizaje
  figuras/f_ajuste.png          entrenamiento frente a validación/test: sobreajuste (MLP) y subajuste (CNN en CPU)
  presentacion/analisis.tex                  macros LaTeX con los números citados en el análisis
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
RES, FIGS = RAIZ / "results", RAIZ / "figuras"
AZUL, NARANJA, CELESTE, GRIS, ROJO, TINTA = "#003366", "#D9822B", "#5B9BD5", "#8C8C8C", "#C0392B", "#333333"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
coma = lambda x, d=1: f"{x:.{d}f}".replace(".", ",")
leer = lambda n: json.loads((RES / f"{n}.json").read_text(encoding="utf8"))

kag, col, cm9 = leer("kaggle_200ep"), leer("colab_gpu"), leer("cm128_k9")
mlp = leer("clasicos")["mlp"]
acc_k = 100 * np.array([h["acc_test"] for h in kag["historia"]])
acc_c = 100 * np.array([h["acc_test"] for h in col["historia"]])
entr_c = 100 * np.array([h["acc_entr"] for h in col["historia"]])


def lr_triangular(t, epocas, lr_max):
    """Programa del script (colab_receta_paper.py): sube hasta 2/5, baja a lr_max/20 en 4/5 y llega a 0 al final."""
    return np.interp(t, [0, epocas * 2 // 5, epocas * 4 // 5, epocas], [0, lr_max, lr_max / 20, 0])


def fig_escalera():
    pasos = [("CPU propia\n128/8, 10 épocas\nsin RandAugment", 100 * cm9["acc_test"], GRIS),
             ("Colab T4\n256/8, 100 épocas\n+ RandAugment", acc_c[-1], CELESTE),
             ("Kaggle T4\n256/8, 200 épocas\n+ mixup, CutMix, wd 0", acc_k[-1], AZUL)]
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    x = np.arange(len(pasos))
    ax.bar(x, [p[1] for p in pasos], color=[p[2] for p in pasos], width=0.58)
    for i, (_, v, _) in enumerate(pasos):
        ax.text(i, v - 1.6, coma(v, 2 if i == 2 else 1) + " %", ha="center", fontsize=12, fontweight="bold", color="white")
    for i in range(len(pasos) - 1):
        d = pasos[i + 1][1] - pasos[i][1]
        ax.annotate("", xy=(i + 0.72, pasos[i + 1][1] - 0.6), xytext=(i + 0.28, pasos[i][1] - 0.6),
                    arrowprops=dict(arrowstyle="-|>", color=NARANJA, lw=1.6))
        ax.text(i + 0.5, (pasos[i][1] + pasos[i + 1][1]) / 2 - 2.0, f"+{coma(d)}", ha="center", color=NARANJA,
                fontsize=10.5, fontweight="bold")
    ax.axhline(95.21, color=ROJO, lw=1.1, ls=(0, (4, 3)))
    ax.text(0, 95.7, "artículo: 95,21 % (k=5, p=2, 200 épocas)", color=ROJO, fontsize=8.5, ha="center")
    ax.set_xticks(x, [p[0] for p in pasos], fontsize=9)
    ax.set_ylim(75, 99)
    ax.set_ylabel("exactitud de test (%)")
    ax.grid(axis="x", visible=False)
    fig.savefig(FIGS / "f_escalera.png")
    plt.close(fig)


def fig_tasa_aprendizaje():
    ep = np.arange(1, len(acc_k) + 1)
    lr = lr_triangular(ep, len(acc_k), kag["args"]["lr_max"])
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax2 = ax.twinx()
    ax2.fill_between(ep, 0, lr, color=NARANJA, alpha=0.13, lw=0)
    ax2.plot(ep, lr, color=NARANJA, lw=1.2)
    ax2.set_ylim(0, 0.16)
    ax2.set_ylabel("tasa de aprendizaje", color=NARANJA)
    ax2.tick_params(axis="y", colors=NARANJA)
    ax2.spines["right"].set_visible(True)
    ax2.grid(False)
    ax.plot(ep, acc_k, color=AZUL, lw=1.6)
    ax.axhline(95.21, color=ROJO, lw=1, ls=(0, (4, 3)))
    ax.text(3, 95.7, "artículo: 95,21 %", color=ROJO, fontsize=8.5)
    for e, txt, xy in [(80, "tasa máxima:\nla curva oscila", (52, 79)), (100, f"época 100: {coma(acc_k[99])} %", (104, 84)),
                       (len(ep), f"época 200: {coma(acc_k[-1], 2)} %", (150, 89))]:
        ax.annotate(txt, (e, acc_k[e - 1]), xytext=xy, fontsize=8.5, color=TINTA,
                    arrowprops=dict(arrowstyle="-", color=GRIS, lw=0.8))
    ax.set_xlabel("época (Kaggle, receta del artículo)")
    ax.set_ylabel("exactitud de test (%)", color=AZUL)
    ax.set_ylim(60, 100)
    ax.set_xlim(0, len(ep) + 2)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    fig.savefig(FIGS / "f_tasa_aprendizaje.png")
    plt.close(fig)


def fig_ajuste():
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=False)
    h = mlp["historia"][0]
    paneles = [
        (axs[0], [x["epoca"] for x in h], [100 * x["acc_entr"] for x in h], [100 * x["acc_val"] for x in h],
         "MLP (U3), CPU: sobreajuste", "validación"),
        (axs[1], [x["epoca"] for x in cm9["historia"]], [100 * x["acc_entr"] for x in cm9["historia"]],
         [100 * x["acc_val"] for x in cm9["historia"]], "ConvMixer-128/8, CPU: le faltan épocas", "validación"),
        (axs[2], list(range(1, len(entr_c) + 1)), list(entr_c), list(acc_c), "ConvMixer-256/8, GPU (Colab)", "test"),
    ]
    for ax, ep, tr, va, tit, et in paneles:
        ax.plot(ep, tr, color=GRIS, lw=1.6, ls="--", label="entrenamiento")
        ax.plot(ep, va, color=AZUL, lw=1.8, label=et)
        ax.fill_between(ep, va, tr, where=np.array(tr) > np.array(va), color=ROJO, alpha=0.12, lw=0)
        lo, hi = ax.get_ylim()
        ax.text(0.97, 0.30 if ax is axs[0] else 0.42, f"brecha final:\n{coma(tr[-1] - va[-1])} puntos", transform=ax.transAxes,
                ha="right", fontsize=9, color=ROJO)
        ax.set_title(tit, fontsize=10, loc="left")
        ax.set_xlabel("época")
        ax.legend(fontsize=8, frameon=False, loc="lower right" if ax is not axs[0] else "upper left")
    axs[0].set_ylabel("exactitud (%)")
    fig.tight_layout()
    fig.savefig(FIGS / "f_ajuste.png")
    plt.close(fig)


def numeros():
    ultimas = acc_k[-10:]
    h = mlp["historia"][0][-1]
    R = {
        "accKaggleEpCien": coma(acc_k[99]),
        "accKaggleMax": coma(acc_k.max(), 2), "epKaggleMax": str(int(acc_k.argmax()) + 1),
        "mediaKaggleDiez": coma(st.mean(ultimas), 2), "sdKaggleDiez": coma(st.stdev(ultimas), 2),
        "epKaggleNoventa": str(int(np.argmax(acc_k >= 90)) + 1), "epKaggleNoventaCinco": str(int(np.argmax(acc_k >= 95)) + 1),
        "epColabNoventa": str(int(np.argmax(acc_c >= 90)) + 1),
        "entrColab": coma(entr_c[-1]), "brechaColab": coma(entr_c[-1] - acc_c[-1]),
        "entrMLP": coma(100 * h["acc_entr"]), "valMLP": coma(100 * h["acc_val"]),
        "brechaMLP": coma(100 * (h["acc_entr"] - h["acc_val"])),
        "brechaCM": coma(100 * (cm9["historia"][-1]["acc_entr"] - cm9["historia"][-1]["acc_val"])),
        "subidaCPUColab": coma(acc_c[-1] - 100 * cm9["acc_test"]), "subidaColabKaggle": coma(acc_k[-1] - acc_c[-1], 2),
    }
    tex = "% Generado por src/figuras_analisis.py a partir de results/*.json — no editar a mano\n"
    tex += "".join(f"\\providecommand{{\\{k}}}{{{v}}}\n" for k, v in R.items())
    (RAIZ / "presentacion" / "analisis.tex").write_text(tex, encoding="utf8")
    return R


if __name__ == "__main__":
    fig_escalera()
    fig_tasa_aprendizaje()
    fig_ajuste()
    print(json.dumps(numeros(), indent=1, ensure_ascii=False))
