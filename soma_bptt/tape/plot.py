"""The figure of the self-grep pilot: needle accuracy by context length and needle depth, one panel per condition, and the
lookup test. Usage: python -m soma_bptt.tape.plot --grids "label=path.json,label=path.json,..." --out docs/figs/tape_needle_grid.png
"""
from __future__ import annotations

import argparse
import json

import numpy as np

BG, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e4e3dd"
SERIES = ("#898781", "#eb6834", "#2a78d6", "#1baf7a")
RAMP = ("#f3f7fc", "#cfe0f5", "#9cc0ea", "#5f9ade", "#2a78d6", "#1a5aa8", "#0f3f7a")


def _label(L: int) -> str:
    return f"{L / 1000:.1f}K".replace(".0K", "K") if L >= 1000 else str(L)


def figure(grids: list[tuple[str, dict]], out: str, note: str = "", bars: bool = True, title: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 10.5})
    cmap = LinearSegmentedColormap.from_list("blue", RAMP)
    n = len(grids)
    if bars:
        fig = plt.figure(figsize=(5.2 * n + 5.6, 7.4), facecolor=BG)
        gs = fig.add_gridspec(1, n + 1, width_ratios=[1.0] * n + [1.25], left=0.045, right=0.985, top=0.83, bottom=0.2, wspace=0.16)
    else:
        fig = plt.figure(figsize=(6.4 * n + 0.6, 7.6), facecolor=BG)
        gs = fig.add_gridspec(1, n, left=0.075, right=0.985, top=0.83, bottom=0.25, wspace=0.1)
    lengths = grids[0][1]["lengths"]
    depths = grids[0][1]["depths"]
    for gi, (label, g) in enumerate(grids):
        ax = fig.add_subplot(gs[0, gi])
        A = np.asarray([[g["cells"].get(f"{L}:{d}", {}).get("acc", np.nan) for L in lengths] for d in depths])
        ax.imshow(A, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(len(depths)):
            for j in range(len(lengths)):
                if np.isfinite(A[i, j]):
                    ax.text(j, i, f"{100 * A[i, j]:.0f}", ha="center", va="center", fontsize=9.5, color="#ffffff" if A[i, j] >= 0.55 else INK)
        ax.set_xticks(range(len(lengths)), [_label(L) for L in lengths], color=INK2)
        ax.set_yticks(range(len(depths)), [f"{int(100 * d)}%" for d in depths] if gi == 0 else [""] * len(depths), color=INK2)
        ax.set_xticks(np.arange(-0.5, len(lengths)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(depths)), minor=True)
        ax.grid(which="minor", color=BG, linewidth=2)
        ax.tick_params(which="both", length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel("context length (tokens)", color=INK2)
        if gi == 0:
            ax.set_ylabel("needle depth (0% = start of the context)", color=INK2)
        mean = float(np.nanmean(A))
        ax.set_title(label, loc="left", fontsize=12.5, fontweight="bold", color=INK, pad=22)
        ax.text(0, 1.012, f"mean over the grid: {100 * mean:.0f}%", transform=ax.transAxes, fontsize=10, color=INK2, va="bottom")
        far = [j for j, L in enumerate(lengths) if L > 4096]
        if far:
            ax.axvline(far[0] - 0.5, color=INK, linewidth=1.2, linestyle=(0, (3, 3)))
    if bars:
        ax = fig.add_subplot(gs[0, n])
        keys = [k for k in grids[0][1].get("mqar", {})]
        keys.sort(key=lambda k: (int(k.split(":")[1]), int(k.split(":")[0])))
        w = 0.8 / max(1, n)
        for gi, (label, g) in enumerate(grids):
            v = [g.get("mqar", {}).get(k, {}).get("acc", np.nan) for k in keys]
            x = np.arange(len(keys)) + (gi - (n - 1) / 2) * w
            ax.bar(x, [100 * a for a in v], width=w * 0.9, color=SERIES[gi % len(SERIES)], label=label, linewidth=0)
            for xi, a in zip(x, v):
                if np.isfinite(a):
                    ax.text(xi, 100 * a + 1.5, f"{100 * a:.0f}", ha="center", va="bottom", fontsize=8.5, color=INK2)
        ax.set_xticks(range(len(keys)), [f"{k.split(':')[0]} pairs\n{'alone' if k.split(':')[1] == '0' else '+ text to ' + _label(int(k.split(':')[1]))}" for k in keys], color=INK2, fontsize=8.5)
        ax.set_ylim(0, 135)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.tick_params(length=0, colors=INK2)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_facecolor(BG)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title("Lookup test: accuracy (%)", loc="left", fontsize=12.5, fontweight="bold", color=INK, pad=22)
        ax.text(0, 1.012, "key => value pairs, then one key is asked for", transform=ax.transAxes, fontsize=10, color=INK2, va="bottom")
        leg = ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.99), frameon=False, fontsize=9.5, ncol=1, handlelength=1.2, borderaxespad=0)
        for t in leg.get_texts():
            t.set_color(INK2)
    left = 0.045 if bars else 0.075
    fig.text(left, 0.955, title or "Needle test: does the model write the 7-digit number it was shown earlier? Accuracy (%) per cell.", fontsize=14, fontweight="bold", color=INK)
    import textwrap
    note = note or ("Each cell: 100 trials, exact match of the 7 digits. Haystack: held-out long documents. The recurrent state restarts every 4,096 tokens, "
                    "so a needle before the last restart cannot be in the state. Dashed line: contexts to its right are longer than 4,096 tokens.")
    fig.text(left, 0.03, "\n".join(textwrap.wrap(note, (60 * n + 70) if bars else 76 * n)), fontsize=9.5, color=INK2, va="bottom", linespacing=1.35)
    fig.savefig(out, dpi=140, facecolor=BG)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--bars", type=int, default=1, help="0 = the heatmaps alone, without the lookup test")
    ap.add_argument("--title", default="")
    a = ap.parse_args(argv)
    grids = []
    for part in a.grids.split(","):
        label, _, path = part.partition("=")
        grids.append((label, json.load(open(path))))
    figure(grids, a.out, a.note, bool(a.bars), a.title)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
