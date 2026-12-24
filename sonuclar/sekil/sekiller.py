import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

for f in fm.findSystemFonts():
    if 'inter' in f.lower():
        fm.fontManager.addfont(f)
plt.rcParams.update(
    {
        "font.family": "Inter",
        "font.size": 10,
        "axes.edgecolor": "#888",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e3e3e3",
        "axes.axisbelow": True,
        "axes.grid.axis": "y",
        "xtick.color": "#555",
        "ytick.color": "#555",
    }
)
TAM, BIZ = "#D55E00", "#0072B2"
x = [0, 1, 2, 3, 4]
lab = ["1.5B", "3B", "7B", "14B", "32B"]
J = {
    "yok": {"tam": [45.1, 46.5, 59.1, 60.4, 64.2], "biz": [43.5, 46.2, 57.5, 62.5, 62.8]},
    "var": {"tam": [51.9, 54.3, 65.7, 69.4, 74.7], "biz": [50.4, 52.5, 66.1, 68.9, 71.5]},
}
fig, axs = plt.subplots(1, 2, figsize=(10, 4.0), dpi=240, sharey=True)
for ax, (k, bas) in zip(axs, [("yok", "Tarih çevirisi yok"), ("var", "Tarih çevirisi var")]):
    ax.plot(x, J[k]["tam"], ls="--", marker="s", ms=7, lw=2, color=TAM, label="tam bağlam")
    ax.plot(x, J[k]["biz"], ls="-", marker="o", ms=7, lw=2, color=BIZ, label="bizim sistem")
    ax.set_title(bas, loc="left", fontsize=11)
    ax.set_xticks(x, lab)
    ax.set_ylim(35, 80)
    ax.set_xlabel("Model boyutu (Qwen2.5, parametre)")
    ax.text(4.15, J[k]["tam"][-1] + 1.2, "tam bağlam", color="#333", fontsize=9, va="center")
    ax.text(4.15, J[k]["biz"][-1] - 1.4, "bizim sistem", color="#333", fontsize=9, va="center")
    ax.set_xlim(-0.3, 5.1)
axs[0].set_ylabel("Yargıç puanı J (%, büyük = iyi)")
axs[0].text(0, 37, "LoCoMo, model başına 400 soru · GLM-5.3 yargıcı", fontsize=8.5, color="#666")
fig.suptitle(
    "Bizim sistem her boyutta tam bağlamla aynı; tarih çevirisi ikisini birlikte yükseltiyor",
    x=0.06,
    ha="left",
    fontsize=12,
)
fig.tight_layout()
fig.savefig("sekil2_model_boyutu_J.png", facecolor="white")
plt.close()
P = [
    (
        "Qwen2.5-1.5B, dizüstü RTX 3050 (6 GB)",
        6,
        [20, 40],
        [4.00, 4.80],
        60,
        [20, 40, 60, 80, 100, 120, 140],
        [3.55, 3.66, 3.79, 4.00, 4.21, 4.43, 4.75],
        160,
    ),
    (
        "Qwen2.5-7B, kart 18 GB ile sınırlı",
        18,
        [20, 40],
        [15.98, 17.15],
        60,
        [20, 40, 60, 80, 100, 120, 140, 160],
        [15.08, 15.30, 15.55, 15.99, 16.29, 16.59, 16.95, 17.42],
        200,
    ),
    (
        "Qwen2.5-7B, kart 24 GB ile sınırlı",
        24,
        [20, 40, 60, 80, 100, 120],
        [15.98, 17.15, 18.78, 19.95, 21.12, 22.74],
        140,
        [20, 40, 60, 80, 100, 120, 140, 160, 200],
        [15.08, 15.30, 15.55, 15.99, 16.29, 16.59, 16.95, 17.42, 18.01],
        None,
    ),
    (
        "Qwen2.5-32B, bulut A100 (80 GB)",
        80,
        [20, 40],
        [67.78, 72.24],
        60,
        [20, 40, 60, 80, 100, 120, 140, 160, 200],
        [63.54, 64.54, 66.46, 67.72, 68.84, 69.95, 71.95, 73.23, 75.47],
        None,
    ),
]
fig, axs = plt.subplots(2, 2, figsize=(10, 7.2), dpi=240)
for ax, (bas, lim, tx, ty, tc, bx, by, bc) in zip(axs.flat, P):
    ax.plot(tx, ty, ls="--", marker="s", ms=6, lw=2, color=TAM, label="tam bağlam")
    ax.plot(bx, by, ls="-", marker="o", ms=6, lw=2, color=BIZ, label="bizim sistem")
    ax.axhline(lim, ls=":", color="#222", lw=1.2)
    ax.text(2, lim, f" VRAM sınırı {lim} GB", va="bottom", fontsize=8.5, color="#222")
    ax.plot([tc], [lim], marker="X", ms=10, color=TAM, ls="none")
    ax.annotate(
        f"tam bağlam\nçöktü: {tc} bin",
        (tc, lim),
        xytext=(6, -30),
        textcoords="offset points",
        fontsize=8.5,
        color="#333",
    )
    if bc:
        ax.plot([bc], [lim], marker="X", ms=10, color=BIZ, ls="none")
        ax.annotate(
            f"bizim sistem\nçöktü: {bc} bin",
            (bc, lim),
            xytext=(-45, -110),
            textcoords="offset points",
            fontsize=8.5,
            color="#333",
        )
    else:
        ax.annotate(
            "bizim sistem\n200 binde çökmedi",
            (bx[-1], by[-1]),
            xytext=(-95, 8),
            textcoords="offset points",
            fontsize=8.5,
            color="#333",
        )
    lo = min(min(ty), min(by))
    ax.set_ylim(lo - 0.15 * (lim - lo) - 0.5, lim + 0.12 * (lim - lo) + 0.5)
    ax.set_xlim(0, 215)
    ax.set_title(bas, loc="left", fontsize=10.5)
    ax.set_xlabel("Sohbet uzunluğu (bin token)")
    ax.set_ylabel("Tepe VRAM (GB)")
axs[1, 1].legend(loc="lower right", frameon=False, fontsize=9)
fig.suptitle(
    "Bellek duvarı: tam bağlam erken çöküyor, bizim sistem çok daha uzun gidiyor",
    x=0.06,
    ha="left",
    fontsize=12,
)
fig.tight_layout()
fig.savefig("sekil3_bellek_duvari.png", facecolor="white")
plt.close()
print("ok")
