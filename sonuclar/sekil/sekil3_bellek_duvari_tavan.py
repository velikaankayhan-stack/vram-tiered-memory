import pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = "/mnt/user-data/outputs/sonuc/"
U = "/mnt/user-data/uploads/PyCharmMiscProject/Micro Scale LLM 2/sonuclar/csv/"
M = [
    (
        "1.5B",
        6,
        S + "fiziksel_B_Qwen2.5-1.5B_6GB_20261218_2055.csv",
        S + "fiziksel_B_Qwen2.5-1.5B_6GB_tavan18286tok_20261218_2101.csv",
    ),
    (
        "7B",
        18,
        U + "fiziksel_B_Qwen2.5-7B_18GB_20261114_2110.csv",
        S + "fiziksel_B_Qwen2.5-7B_18GB_tavan1000MB_20261218_2022.csv",
    ),
    (
        "14B",
        40,
        S + "fiziksel_B_Qwen2.5-14B_40GB_20261218_2117.csv",
        S + "fiziksel_B_Qwen2.5-14B_40GB_tavan18286tok_20261218_2129.csv",
    ),
    (
        "32B",
        80,
        U + "fiziksel_B_Qwen2.5-32B_20261115_1224.csv",
        S + "fiziksel_B_Qwen2.5-32B_tavan18286tok_20261218_2105.csv",
    ),
]
plt.rcParams.update(
    {"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False}
)
ST = {
    "tam": dict(c="#D55E00", ls="--", m="s", lab="Tam bağlam"),
    "bizim": dict(c="#0072B2", ls="-", m="o", lab="Bizim (tavansız)"),
    "tavan": dict(c="#000000", ls="-", m="^", lab="Bizim + VRAM tavanı"),
}
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.6))
ozet = []
for ax, (m, lim, f0, f1) in zip(axs, M):
    a = pd.read_csv(f0)
    b = pd.read_csv(f1)
    for key, df, mod in [("tam", a, "tam"), ("bizim", a, "bizim"), ("tavan", b, "bizim")]:
        d = df[(df["mod"] == mod) & (df.coktu != True)].groupby("uzunluk").tepe_vram_gb.first()
        s = ST[key]
        ax.plot(
            d.index / 1000, d.values, color=s["c"], ls=s["ls"], marker=s["m"], ms=3.5, lw=1.2, label=s["lab"]
        )
        c = df[(df["mod"] == mod) & (df.coktu == True)]
        if len(c):
            x = c.cokme_token.iloc[0] / 1000
            ax.plot([x], [lim], marker="X", ms=7, color=s["c"], mec="white", mew=0.5, ls="none", zorder=5)
            ozet.append((m, key, int(c.cokme_token.iloc[0])))
        ozet.append((m, key, "son", int(d.index.max()), round(float(d.values[-1]), 2)))
    ax.axhline(lim, color="#6B6B6B", lw=0.8, ls=":")
    ax.text(125, lim, f"{lim} GB sınır", ha="center", va="bottom", fontsize=7, color="#4D4D4D")
    ax.set_title(f"Qwen2.5-{m}", loc="left", fontsize=9)
    ax.set_xlim(10, 210)
    ax.set_xticks([50, 100, 150, 200])
    lo = min(ax.get_ylim()[0], lim * 0.5)
    ax.set_ylim(lo, lim * 1.08)
axs[0].set_ylabel("Tepe VRAM (GB)")
fig.supxlabel("Sohbet uzunluğu (bin token)", fontsize=9)
h, l = axs[1].get_legend_handles_labels()
from matplotlib.lines import Line2D

h.append(Line2D([], [], marker="X", color="#6B6B6B", ls="none", ms=7))
l.append("Çöktü")
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.06), fontsize=8)
fig.tight_layout()
fig.savefig("sekil3_bellek_duvari_tavan.png", dpi=300, bbox_inches="tight")
for o in ozet:
    print(o)
