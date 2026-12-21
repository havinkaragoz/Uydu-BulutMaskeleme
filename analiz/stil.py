import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
MAVI, TURUNCU, SU, GRI = "#257de0", "#f47230", "#00b894", "#9a9a9a"
plt.rcParams.update({"figure.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#cccccc", "axes.labelcolor": "#666666", "axes.titlesize": 11, "font.size": 10,
    "xtick.color": "#666666", "ytick.color": "#666666", "text.color": "#191919", "axes.grid": False,
    "grid.color": "#ebebeb", "axes.axisbelow": True, "legend.frameon": False})
FIG = "sonuclar/figurler"
def kaydet(ad): plt.savefig(f"{FIG}/{ad}", dpi=150, bbox_inches="tight"); plt.close("all")
