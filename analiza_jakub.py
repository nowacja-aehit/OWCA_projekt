"""Analiza wariantu ResNet B (finetune + augmentacja) względem DINOv2 retrieval.

Czyta wynik compare_methods.py i zapisuje wykresy (SVG) oraz tabele (CSV).
Niczego nie trenuje. Wymaga dodatkowo: pip install matplotlib

Użycie:  python analiza_jakub.py [--json results/jakub_finetune.json] [--out docs/jakub]
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
COLORS = {"finetune": "#257de0", "retrieval": "#f47230"}
LABELS = {"finetune": "ResNet-18 finetune + aug", "retrieval": "DINOv2 retrieval"}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "svg.hashsalt": "owca", "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "axes.titlesize": 12, "figure.facecolor": "white",
})


def pct(x):
    return f"{100 * x:.1f}".replace(".", ",") + "%"


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


def recall(cm):
    cm = np.asarray(cm)
    n = cm.sum(1)
    return np.divide(np.diag(cm), n, out=np.full(len(cm), np.nan), where=n > 0), n


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([header, *rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=ROOT / "results" / "jakub_finetune.json")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "jakub")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    res = json.loads(args.json.read_text(encoding="utf-8"))
    ms, classes, keys = res["methods"], res["classes"], ["finetune", "retrieval"]
    dist = list(ms["finetune"]["test"])

    # 1. Metryki na wszystkich wersjach testu
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for j, k in enumerate(keys):
        v = [100 * ms[k]["test"][d]["top1"] for d in dist]
        bars = ax.bar(np.arange(len(dist)) + (j - 0.5) * 0.38, v, 0.35, color=COLORS[k], label=LABELS[k])
        ax.bar_label(bars, [pct(x / 100) for x in v], padding=2, fontsize=8.5, color=INK)
    ax.set_xticks(range(len(dist)), dist)
    ax.set_ylabel("Top-1 [%]")
    ax.set_title("Top-1 na czystych i zniekształconych klatkach testowych", pad=28)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    save(fig, args.out / "odpornosc.svg")

    # 2. Krzywe uczenia: dwie skale, więc dwa panele
    h = ms["finetune"]["history"]
    ep = [e["epoch"] for e in h]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, ys, title, fmt in [
        (axs[0], [e["loss"] for e in h], "Strata treningowa", lambda y: f"{y:.2f}".replace(".", ",")),
        (axs[1], [100 * e["val_acc"] for e in h], "Top-1 na walidacji [%]", lambda y: pct(y / 100)),
    ]:
        ax.plot(ep, ys, color=COLORS["finetune"], lw=2, marker="o", ms=7)
        for i in (0, -1):
            ax.annotate(fmt(ys[i]), (ep[i], ys[i]), xytext=(0, -18 if i == 0 and ys[0] < ys[-1] else 9),
                        textcoords="offset points", ha="center")
        ax.set(title=title, xlabel="Epoka", xticks=ep)
        ax.margins(y=0.2)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(length=0)
    save(fig, args.out / "krzywe_uczenia.svg")

    # 3. Rozkład skuteczności po odcinkach
    rec = {k: recall(ms[k]["test"]["czysty"]["confusion"]) for k in keys}
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, k in zip(axs, keys):
        r = rec[k][0]
        ax.hist(100 * r[~np.isnan(r)], bins=np.arange(0, 101, 10), color=COLORS[k], edgecolor="white", lw=2)
        ax.set(title=LABELS[k], xlabel="Top-1 w obrębie odcinka [%]", xticks=range(0, 101, 20))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    axs[0].set_ylabel("Liczba odcinków")
    save(fig, args.out / "odcinki.svg")

    # Tabele
    write_csv(args.out / "metryki.csv", ["metoda", "test", "n", "top1", "top5", "macro_f1"],
              [[k, name, m["n"], m["top1"], m["top5"], m["macro_f1"]] for k in keys
               for name, m in [*ms[k]["test"].items(), ("bez klatek wspólnych", ms[k]["test_unique"])]])
    write_csv(args.out / "odcinki.csv", ["odcinek", "n_test", "top1_finetune", "top1_dinov2"],
              [[c, int(rec["finetune"][1][i]), rec["finetune"][0][i], rec["retrieval"][0][i]]
               for i, c in enumerate(classes)])

    # Podsumowanie do konsoli
    print(f"split {res['split']}, val {res['n_val']}, test {res['n_test']}, wspólne {res['test_shared']}")
    for k in keys:
        for name, m in [*ms[k]["test"].items(), ("bez wspólnych", ms[k]["test_unique"])]:
            se = np.sqrt(m["top1"] * (1 - m["top1"]) / m["n"])
            print(f"{k:9} {name:14} n={m['n']} top1={pct(m['top1'])} (±{196 * se:.1f} p.p.) "
                  f"top5={pct(m['top5'])} F1={m['macro_f1']:.3f}")
        cm = np.array(ms[k]["test"]["czysty"]["confusion"])
        np.fill_diagonal(cm, 0)
        order = np.argsort(-cm, axis=None, kind="stable")[:10]
        print("  pomyłki:", [(classes[i // len(classes)], classes[i % len(classes)], int(cm.flat[i])) for i in order])
        r = rec[k][0]
        o = np.argsort(r, kind="stable")
        print("  najsłabsze:", [(classes[i], pct(r[i])) for i in o[:6]], "najlepsze:", [(classes[i], pct(r[i])) for i in o[-6:]])
        print(f"  mediana po odcinkach {pct(np.nanmedian(r))}; czas {ms[k]['train_seconds']:.0f} s; {ms[k]['ms_per_image']:.1f} ms/obraz")
    print("historia:", [(e["epoch"], round(e["loss"], 3), pct(e["val_acc"])) for e in h])
    print(f"Zapisano w {args.out}")


if __name__ == "__main__":
    main()
