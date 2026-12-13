#!/usr/bin/env python3
"""
04_visualization.py
===================
Model sonuclarinin gorsellestirilmesi.

Uretilen paneller:
  1. panel_dogruluk.png   -> model kiyasi, karisiklik matrisi, sinif bazli metrikler,
                             ROC benzeri guven analizi
  2. panel_ozellikler.png -> ozellik onemi, ham vs FE kaynak payi, kategori dagilimi
  3. panel_fe_karsilastirma.png -> FEATURE ENGINEERING ONCESI / SONRASI
  4. panel_kar.png        -> %15 komisyonlu kar analizi

Girdi: 02_model_pipeline.py ciktilari
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

# Cikti dizini: SALES_OUTPUT_DIR ortam degiskeni ile degistirilebilir.
#   Linux/macOS : export SALES_OUTPUT_DIR="./cikti"
#   Windows     : set SALES_OUTPUT_DIR=.\cikti
OUTPUT_DIR = os.environ.get("SALES_OUTPUT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "output"))

# --- Gorsel kimlik ---
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "axes.edgecolor": "#B0B0B0",
    "axes.grid": True,
    "grid.color": "#E8E8E8",
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})

NAVY = "#1F3864"
TEAL = "#2E86AB"
ORANGE = "#E07A3F"
GREEN = "#4C956C"
RED = "#C0392B"
GREY = "#95A5A6"
PURPLE = "#7B4B94"

PRICE_LABELS = ["Cok Dusuk", "Dusuk", "Orta", "Yuksek", "Cok Yuksek"]


def load_all() -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Pipeline ciktilarini yukler; eksikse anlamli hata verir."""
    needed = {
        "report": "model_report.json",
        "comparison": "model_comparison.csv",
        "importance": "feature_importance_v2.csv",
        "predictions": "model_predictions.csv",
    }
    missing = [f for f in needed.values() if not os.path.exists(os.path.join(OUTPUT_DIR, f))]
    if missing:
        raise FileNotFoundError(
            f"Eksik dosya(lar): {missing}\nOnce '02_model_pipeline.py' calistirin."
        )

    with open(os.path.join(OUTPUT_DIR, needed["report"]), encoding="utf-8") as f:
        report = json.load(f)
    comp = pd.read_csv(os.path.join(OUTPUT_DIR, needed["comparison"]))
    imp = pd.read_csv(os.path.join(OUTPUT_DIR, needed["importance"]))
    pred = pd.read_csv(os.path.join(OUTPUT_DIR, needed["predictions"]))
    return report, comp, imp, pred


def annotate_bars(ax, bars, fmt="{:.1%}", fontsize=8, offset=0.008):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + offset, fmt.format(h),
                ha="center", va="bottom", fontsize=fontsize, fontweight="bold")


# ===========================================================================
# PANEL 1 - DOGRULUK
# ===========================================================================
def panel_accuracy(report: dict, comp: pd.DataFrame, pred: pd.DataFrame) -> str:
    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(3, 3, hspace=0.42, wspace=0.28,
                          height_ratios=[1.15, 1, 0.85])

    fig.suptitle(
        f"MODEL DOGRULUK ANALIZI  |  En iyi: {report['en_iyi_model']}  "
        f"({report['ozellik_seti']})",
        fontsize=15, fontweight="bold", color=NAVY, y=0.975,
    )

    chance = report["sans_seviyesi"]

    # --- 1.1 Tum modellerin test dogrulugu ---
    ax = fig.add_subplot(gs[0, :2])
    fe = comp[comp["Ozellik_Seti"] == "Engineered (FE)"].sort_values("Test_Dogruluk")
    colors = [PURPLE if m.startswith("Ordinal") else TEAL for m in fe["Model"]]
    bars = ax.barh(fe["Model"], fe["Test_Dogruluk"], color=colors,
                   edgecolor="white", height=0.68)
    best_i = fe["Test_Dogruluk"].idxmax()
    for b, (_, row) in zip(bars, fe.iterrows()):
        if row.name == best_i:
            b.set_color(GREEN)
            b.set_edgecolor(NAVY)
            b.set_linewidth(2)
    ax.axvline(chance, color=RED, ls="--", lw=1.8,
               label=f"Sans seviyesi ({chance:.0%})")
    for b, v in zip(bars, fe["Test_Dogruluk"]):
        ax.text(v + 0.012, b.get_y() + b.get_height() / 2, f"{v:.1%}",
                va="center", fontsize=9, fontweight="bold")
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Test dogrulugu")
    ax.set_title("Model Kiyasi (Feature Engineering uygulanmis veri)", loc="left")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.95)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax.grid(axis="y", visible=False)
    handles = [Patch(color=GREEN, label="En iyi model"),
               Patch(color=PURPLE, label="Ordinal (regresyon->kutulama)"),
               Patch(color=TEAL, label="Standart siniflandirici")]
    ax.legend(handles=handles + [plt.Line2D([], [], color=RED, ls="--",
              label=f"Sans ({chance:.0%})")], loc="lower right", fontsize=8)

    # --- 1.2 Ozet metrik karti ---
    ax = fig.add_subplot(gs[0, 2])
    ax.axis("off")
    metrics = [
        ("Test Dogrulugu", report["test_dogruluk"], GREEN),
        ("Dengeli Dogruluk", report["dengeli_dogruluk"], TEAL),
        ("Weighted F1", report["f1_skoru"], TEAL),
        ("Top-2 Dogruluk", report["top2_dogruluk"], NAVY),
        ("+-1 Aralik Tolerans", report["komsu_tolerans_dogruluk"], NAVY),
        ("CV Ortalamasi", report["cv_ortalama"], GREY),
    ]
    ax.text(0.5, 1.02, "PERFORMANS OZETI", ha="center", fontsize=11,
            fontweight="bold", color=NAVY, transform=ax.transAxes)
    y = 0.90
    for name, val, col in metrics:
        ax.text(0.03, y, name, fontsize=9.5, transform=ax.transAxes, va="center")
        ax.text(0.97, y, f"{val:.1%}", fontsize=11, fontweight="bold", color=col,
                ha="right", transform=ax.transAxes, va="center")
        ax.add_patch(plt.Rectangle((0.03, y - 0.045), 0.94 * val, 0.012,
                                   color=col, alpha=0.35,
                                   transform=ax.transAxes, clip_on=False))
        y -= 0.145
    ax.text(0.5, 0.03,
            f"Sans seviyesinin {report['test_dogruluk']/chance:.2f} kati",
            ha="center", fontsize=9.5, style="italic", color=RED,
            transform=ax.transAxes)

    # --- 1.3 Karisiklik matrisi ---
    ax = fig.add_subplot(gs[1, 0])
    cm = np.array(report["confusion_matrix"], dtype=float)
    cm_pct = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(5), PRICE_LABELS, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(5), PRICE_LABELS, fontsize=8)
    ax.set_xlabel("Tahmin edilen")
    ax.set_ylabel("Gercek")
    ax.set_title("Karisiklik Matrisi", loc="left")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=9,
                    color="white" if cm_pct[i, j] > 0.5 else "#333333",
                    fontweight="bold" if i == j else "normal")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                 format=lambda x, _: f"{x:.0%}")

    # --- 1.4 Sinif bazli dogruluk ---
    ax = fig.add_subplot(gs[1, 1])
    recall = np.diag(cm) / np.clip(cm.sum(axis=1), 1, None)
    precision = np.diag(cm) / np.clip(cm.sum(axis=0), 1, None)
    x = np.arange(5)
    w = 0.38
    b1 = ax.bar(x - w / 2, precision, w, label="Precision", color=TEAL, edgecolor="white")
    b2 = ax.bar(x + w / 2, recall, w, label="Recall", color=ORANGE, edgecolor="white")
    annotate_bars(ax, b1, fontsize=7)
    annotate_bars(ax, b2, fontsize=7)
    ax.set_xticks(x, PRICE_LABELS, rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0, 1.18)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_title("Sinif Bazinda Precision / Recall", loc="left")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="x", visible=False)

    # --- 1.5 Tahmin hatasi dagilimi (kac aralik sapma) ---
    ax = fig.add_subplot(gs[1, 2])
    idx = {l: i for i, l in enumerate(PRICE_LABELS)}
    err = pred["Tahmin_Aralik"].map(idx) - pred["Gercek_Aralik"].map(idx)
    counts = err.value_counts().sort_index()
    cols = [GREEN if k == 0 else (ORANGE if abs(k) == 1 else RED) for k in counts.index]
    bars = ax.bar(counts.index.astype(int), counts.values, color=cols,
                  edgecolor="white", width=0.65)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + max(counts.values) * 0.02,
                f"{v}\n({v/len(pred):.0%})", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("Aralik sapmasi (0 = tam dogru)")
    ax.set_ylabel("Gun sayisi")
    ax.set_ylim(0, max(counts.values) * 1.28)
    ax.set_title("Tahmin Sapmasinin Buyuklugu", loc="left")
    ax.set_xticks(sorted(counts.index.astype(int)))
    ax.grid(axis="x", visible=False)

    # --- 1.6 Zaman icinde dogruluk ---
    ax = fig.add_subplot(gs[2, :])
    d = pred.copy()
    d["Tarih"] = pd.to_datetime(d["Tarih"])
    d["dogru"] = (d["Gercek_Aralik"] == d["Tahmin_Aralik"]).astype(int)
    roll = d["dogru"].rolling(14, min_periods=3).mean()
    ax.plot(d["Tarih"], roll, color=NAVY, lw=2, label="14 gunluk hareketli dogruluk")
    ax.fill_between(d["Tarih"], chance, roll, where=(roll >= chance),
                    color=GREEN, alpha=0.18, interpolate=True)
    ax.scatter(d.loc[d["dogru"] == 0, "Tarih"],
               np.full((d["dogru"] == 0).sum(), 0.03),
               marker="x", color=RED, s=28, label="Hatali gun", zorder=5)
    ax.axhline(chance, color=RED, ls="--", lw=1.5, label=f"Sans ({chance:.0%})")
    ax.axhline(report["test_dogruluk"], color=GREEN, ls=":", lw=1.8,
               label=f"Genel ortalama ({report['test_dogruluk']:.1%})")
    ax.set_ylim(-0.02, 1.08)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_title("Test Doneminde Dogrulugun Zaman Icindeki Seyri "
                 "(dagilim kaymasi kontrolu)", loc="left")
    ax.legend(fontsize=8, ncol=4, loc="lower left")

    path = os.path.join(OUTPUT_DIR, "panel_dogruluk.png")
    fig.savefig(path)
    plt.close(fig)
    return path


# ===========================================================================
# PANEL 2 - OZELLIKLER
# ===========================================================================
def panel_features(report: dict, imp: pd.DataFrame) -> str:
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3,
                          width_ratios=[1.5, 1, 1])

    fig.suptitle("KULLANILAN OZELLIKLER VE ONEM ANALIZI",
                 fontsize=15, fontweight="bold", color=NAVY, y=0.97)

    # --- 2.1 En onemli 18 ozellik ---
    ax = fig.add_subplot(gs[:, 0])
    top = imp.head(18).iloc[::-1]
    cols = [ORANGE if k == "Ham Veri" else TEAL for k in top["Kaynak"]]
    bars = ax.barh(top["Ozellik"], top["Onem_Yuzde"], color=cols,
                   edgecolor="white", height=0.72)
    for b, v in zip(bars, top["Onem_Yuzde"]):
        ax.text(v + max(top["Onem_Yuzde"]) * 0.012,
                b.get_y() + b.get_height() / 2, f"{v:.2f}%",
                va="center", fontsize=8)
    ax.set_xlabel("Onem payi (%)")
    ax.set_title("En Onemli 18 Ozellik", loc="left")
    ax.set_xlim(0, max(top["Onem_Yuzde"]) * 1.18)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=TEAL, label="Feature Engineering ile uretildi"),
                       Patch(color=ORANGE, label="Ham veriden geldi")],
              fontsize=8, loc="lower right")

    # --- 2.2 Kaynak payi (donut) ---
    ax = fig.add_subplot(gs[0, 1])
    share = imp.groupby("Kaynak")["Onem_Yuzde"].sum()
    order = [k for k in ["Feature Engineering", "Ham Veri"] if k in share.index]
    vals = [share[k] for k in order]
    cmap = {"Feature Engineering": TEAL, "Ham Veri": ORANGE}
    wedges, _, autot = ax.pie(
        vals, labels=None, autopct=lambda p: f"{p:.1f}%",
        colors=[cmap[k] for k in order], startangle=90,
        wedgeprops=dict(width=0.42, edgecolor="white", linewidth=2),
        textprops=dict(fontsize=10, fontweight="bold", color="white"),
    )
    ax.text(0, 0, f"{len(imp)}\nozellik", ha="center", va="center",
            fontsize=12, fontweight="bold", color=NAVY)
    ax.set_title("Toplam Onemin Kaynagi", loc="left")
    ax.legend(wedges, order, fontsize=8, loc="lower center",
              bbox_to_anchor=(0.5, -0.16))

    # --- 2.3 Ozellik sayilari ---
    ax = fig.add_subplot(gs[0, 2])
    names = ["Ham veri\n(baseline)", "FE ile\nuretilen", "Toplam"]
    vals = [report["baseline_ozellik"], report["uretilen_ozellik"],
            report["toplam_ozellik"]]
    bars = ax.bar(names, vals, color=[ORANGE, TEAL, NAVY],
                  edgecolor="white", width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02, str(v),
                ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_ylabel("Ozellik sayisi")
    ax.set_ylim(0, max(vals) * 1.2)
    ax.set_title("Ozellik Sayisi", loc="left")
    ax.grid(axis="x", visible=False)

    # --- 2.4 Ozellik ailelerine gore onem ---
    ax = fig.add_subplot(gs[1, 1:])

    def family(name: str) -> str:
        if name.startswith("Net_x_") or name == "Net_Carpan":
            return "Carpimsal etkilesim"
        if name == "Kural_Fiyat_Tahmini":
            return "Domain bilgisi (kural fiyati)"
        if "Lag" in name:
            return "Gecikmeli (lag)"
        if "gecmis" in name or "MA" in name or "Momentum" in name:
            return "Hareketli ortalama / momentum"
        if any(k in name for k in ("Dongu", "sin", "cos", "Hafta", "Ayin",
                                   "Gun_Sayisi", "Maas", "Ceyrek")):
            return "Takvim / sezon"
        if any(k in name for k in ("Stok",)):
            return "Stok"
        if any(k in name for k in ("Maliyet", "Rakip")):
            return "Maliyet / rakip"
        return "Diger"

    imp2 = imp.copy()
    imp2["Aile"] = imp2["Ozellik"].map(family)
    fam = (imp2.groupby("Aile")
           .agg(Onem=("Onem_Yuzde", "sum"), Adet=("Ozellik", "count"))
           .sort_values("Onem", ascending=True))
    bars = ax.barh(fam.index, fam["Onem"], color=NAVY, alpha=0.85,
                   edgecolor="white", height=0.66)
    for b, (v, n) in zip(bars, zip(fam["Onem"], fam["Adet"])):
        ax.text(v + max(fam["Onem"]) * 0.012, b.get_y() + b.get_height() / 2,
                f"{v:.1f}%  ({n} ozellik)", va="center", fontsize=8.5)
    ax.set_xlabel("Toplam onem payi (%)")
    ax.set_xlim(0, max(fam["Onem"]) * 1.28)
    ax.set_title("Ozellik Ailelerine Gore Onem Dagilimi", loc="left")
    ax.grid(axis="y", visible=False)

    path = os.path.join(OUTPUT_DIR, "panel_ozellikler.png")
    fig.savefig(path)
    plt.close(fig)
    return path


# ===========================================================================
# PANEL 3 - FE ONCESI / SONRASI
# ===========================================================================
def panel_fe_comparison(report: dict, comp: pd.DataFrame) -> str:
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.28,
                          height_ratios=[1.1, 1])

    fig.suptitle("FEATURE ENGINEERING: ONCESI vs SONRASI",
                 fontsize=15, fontweight="bold", color=NAVY, y=0.97)

    base_lbl, fe_lbl = "Baseline (ham)", "Engineered (FE)"
    b = comp[comp["Ozellik_Seti"] == base_lbl].set_index("Model")
    f = comp[comp["Ozellik_Seti"] == fe_lbl].set_index("Model")
    models = [m for m in f.index if m in b.index]
    chance = report["sans_seviyesi"]

    # --- 3.1 Model model karsilastirma ---
    ax = fig.add_subplot(gs[0, :2])
    x = np.arange(len(models))
    w = 0.38
    bb = ax.bar(x - w / 2, b.loc[models, "Test_Dogruluk"], w,
                label="FE ONCESI (ham veri)", color=ORANGE, edgecolor="white")
    fb = ax.bar(x + w / 2, f.loc[models, "Test_Dogruluk"], w,
                label="FE SONRASI", color=TEAL, edgecolor="white")
    annotate_bars(ax, bb, fontsize=7.5)
    annotate_bars(ax, fb, fontsize=7.5)
    # Kazanc oklari
    for i, m in enumerate(models):
        y0, y1 = b.loc[m, "Test_Dogruluk"], f.loc[m, "Test_Dogruluk"]
        ax.annotate("", xy=(i + w / 2, y1), xytext=(i - w / 2, y0),
                    arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.4, alpha=0.75))
        ax.text(i, max(y0, y1) + 0.085, f"+{(y1-y0)*100:.0f}p",
                ha="center", fontsize=8.5, fontweight="bold", color=GREEN)
    ax.axhline(chance, color=RED, ls="--", lw=1.6, label=f"Sans ({chance:.0%})")
    ax.set_xticks(x, models, rotation=18, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1.22)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_ylabel("Test dogrulugu")
    ax.set_title("Her Model Icin FE Kazanci", loc="left")
    ax.legend(fontsize=8, ncol=3, loc="upper left")
    ax.grid(axis="x", visible=False)

    # --- 3.2 Genel kazanc ---
    ax = fig.add_subplot(gs[0, 2])
    ax.axis("off")
    b_acc = report["baseline_en_iyi_dogruluk"]
    f_acc = report["fe_en_iyi_dogruluk"]
    ax.text(0.5, 0.95, "EN IYI SONUC", ha="center", fontsize=11,
            fontweight="bold", color=NAVY, transform=ax.transAxes)
    ax.text(0.5, 0.78, f"{b_acc:.1%}", ha="center", fontsize=30,
            fontweight="bold", color=ORANGE, transform=ax.transAxes)
    ax.text(0.5, 0.70, "FE ONCESI", ha="center", fontsize=9,
            color=GREY, transform=ax.transAxes)
    ax.annotate("", xy=(0.5, 0.50), xytext=(0.5, 0.64),
                arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=3),
                xycoords="axes fraction")
    ax.text(0.5, 0.36, f"{f_acc:.1%}", ha="center", fontsize=30,
            fontweight="bold", color=TEAL, transform=ax.transAxes)
    ax.text(0.5, 0.28, "FE SONRASI", ha="center", fontsize=9,
            color=GREY, transform=ax.transAxes)
    ax.add_patch(plt.Rectangle((0.08, 0.08), 0.84, 0.14, color=GREEN, alpha=0.16,
                               transform=ax.transAxes, clip_on=False))
    ax.text(0.5, 0.15, f"+{report['fe_kazanci_puan']:.1f} PUAN",
            ha="center", fontsize=15, fontweight="bold", color=GREEN,
            transform=ax.transAxes)

    # --- 3.3 Metrik bazinda karsilastirma ---
    ax = fig.add_subplot(gs[1, 0])
    metrics = ["Test_Dogruluk", "F1_Skoru", "Top2_Dogruluk", "Komsu_Tolerans_Dogruluk"]
    labels = ["Dogruluk", "F1", "Top-2", "+-1 Tolerans"]
    bv = [b[m].max() for m in metrics]
    fv = [f[m].max() for m in metrics]
    x = np.arange(len(metrics))
    w = 0.38
    b1 = ax.bar(x - w / 2, bv, w, label="FE oncesi", color=ORANGE, edgecolor="white")
    b2 = ax.bar(x + w / 2, fv, w, label="FE sonrasi", color=TEAL, edgecolor="white")
    annotate_bars(ax, b1, fontsize=7)
    annotate_bars(ax, b2, fontsize=7)
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_ylim(0, 1.2)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_title("Metrik Bazinda Karsilastirma", loc="left")
    ax.legend(fontsize=8)
    ax.grid(axis="x", visible=False)

    # --- 3.4 CV kararliligi ---
    ax = fig.add_subplot(gs[1, 1])
    ax.errorbar(range(len(models)), b.loc[models, "CV_Ortalama"],
                yerr=b.loc[models, "CV_Std"], fmt="o-", color=ORANGE,
                capsize=4, lw=1.8, label="FE oncesi", markersize=6)
    ax.errorbar(range(len(models)), f.loc[models, "CV_Ortalama"],
                yerr=f.loc[models, "CV_Std"], fmt="s-", color=TEAL,
                capsize=4, lw=1.8, label="FE sonrasi", markersize=6)
    ax.axhline(chance, color=RED, ls="--", lw=1.4)
    ax.set_xticks(range(len(models)),
                  [m.replace(" ", "\n") for m in models], fontsize=7.5)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_ylabel("CV dogrulugu")
    ax.set_title("Capraz Dogrulama Kararliligi\n(hata cubugu = std)", loc="left")
    ax.legend(fontsize=8)

    # --- 3.5 Aciklama kutusu ---
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    txt = (
        "FE NEDEN BU KADAR FARK YARATTI?\n\n"
        f"Ham veri {report['baseline_ozellik']} sutundan olusuyor ve fiyati\n"
        "belirleyen yapiyi DOGRUDAN icermiyor.\n\n"
        "Eklenen ozellik aileleri:\n"
        "  - Takvim/sezon: aylik, ceyreklik ve yillik\n"
        "    donguler (sin/cos kodlamasi)\n"
        "  - Carpimsal etkilesim: fiyatlama\n"
        "    (taban) x (1 - indirim) yapisindadir;\n"
        "    toplamsal modeller bunu yakalayamaz\n"
        "  - Gecikmeli ve hareketli ortalamalar\n"
        "    (hepsi shift(1) ile - sizinti yok)\n"
        "  - Domain bilgisi: kural bazli fiyat\n"
        "    yaklasimi tek ozellik olarak\n\n"
        f"Sonuc: {report['fe_onem_payi_yuzde']:.1f}% onem FE ozelliklerinden."
    )
    ax.text(0.02, 0.98, txt, fontsize=9, va="top", ha="left",
            transform=ax.transAxes, linespacing=1.5,
            bbox=dict(boxstyle="round,pad=0.7", facecolor="#F4F7FB",
                      edgecolor=NAVY, linewidth=1.2))

    path = os.path.join(OUTPUT_DIR, "panel_fe_karsilastirma.png")
    fig.savefig(path)
    plt.close(fig)
    return path


# ===========================================================================
# PANEL 4 - KAR
# ===========================================================================
def panel_profit(report: dict, pred: pd.DataFrame) -> str:
    fig = plt.figure(figsize=(16, 9.5))
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.28)

    comm = report["komisyon_orani"]
    fig.suptitle(f"KAR ANALIZI  |  Komisyon orani: %{comm*100:.0f}",
                 fontsize=15, fontweight="bold", color=NAVY, y=0.97)

    d = pred.copy()
    d["Tarih"] = pd.to_datetime(d["Tarih"])

    # --- 4.1 Kumulatif kar ---
    ax = fig.add_subplot(gs[0, :2])
    ax.plot(d["Tarih"], d["Gercek_Net_Kar"].cumsum(), color=NAVY, lw=2.2,
            label="Gercek net kar")
    ax.plot(d["Tarih"], d["Tahmin_Net_Kar"].cumsum(), color=TEAL, lw=2.2,
            ls="--", label="Tahmin bazli net kar")
    ax.fill_between(d["Tarih"], d["Gercek_Net_Kar"].cumsum(),
                    d["Tahmin_Net_Kar"].cumsum(), color=ORANGE, alpha=0.22,
                    label="Sapma")
    ax.set_ylabel("Kumulatif net kar")
    ax.set_title("Kumulatif Net Kar: Gercek vs Tahmin", loc="left")
    ax.legend(fontsize=8.5)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")

    # --- 4.2 Kar kirilimi ---
    ax = fig.add_subplot(gs[0, 2])
    ciro = d["Gercek_Ciro"].sum()
    komisyon = d["Gercek_Komisyon"].sum()
    maliyet = d["Toplam_Maliyet"].sum()
    net = d["Gercek_Net_Kar"].sum()
    labels = ["Brut\nCiro", "Komisyon\n(-)", "Mal\nMaliyeti (-)", "NET\nKAR"]
    vals = [ciro, -komisyon, -maliyet, net]
    cols = [NAVY, RED, ORANGE, GREEN]
    bars = ax.bar(labels, [abs(v) for v in vals], color=cols, edgecolor="white",
                  width=0.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, abs(v) + ciro * 0.02,
                f"{abs(v):,.0f}", ha="center", va="bottom", fontsize=8.5,
                fontweight="bold")
    ax.set_ylim(0, ciro * 1.16)
    ax.set_title("Kar Kirilimi (test donemi)", loc="left")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.grid(axis="x", visible=False)
    ax.text(0.5, -0.22, f"Net kar marji: {net/ciro:.1%}", ha="center",
            fontsize=9.5, fontweight="bold", color=GREEN, transform=ax.transAxes)

    # --- 4.3 Aralik bazinda ortalama kar ---
    ax = fig.add_subplot(gs[1, 0])
    order = [l for l in PRICE_LABELS if l in set(d["Tahmin_Aralik"])]
    means = [d.loc[d["Tahmin_Aralik"] == l, "Tahmin_Net_Kar"].mean() for l in order]
    counts = [int((d["Tahmin_Aralik"] == l).sum()) for l in order]
    grad = plt.cm.YlGnBu(np.linspace(0.35, 0.9, len(order)))
    bars = ax.bar(range(len(order)), means, color=grad, edgecolor="white", width=0.65)
    for b, m, c in zip(bars, means, counts):
        ax.text(b.get_x() + b.get_width() / 2, m + max(means) * 0.03,
                f"{m:,.0f}\n({c} gun)", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(order)),
                  [l.replace(" ", "\n") for l in order], fontsize=8)
    ax.set_ylim(0, max(means) * 1.3)
    ax.set_ylabel("Ortalama gunluk net kar")
    ax.set_title("Fiyat Araligina Gore Ortalama Kar", loc="left")
    ax.grid(axis="x", visible=False)

    # --- 4.4 Kar sapmasi dagilimi ---
    ax = fig.add_subplot(gs[1, 1])
    sap = d["Kar_Sapmasi"]
    ax.hist(sap, bins=28, color=TEAL, edgecolor="white", alpha=0.88)
    ax.axvline(0, color=NAVY, ls="--", lw=1.8, label="Sifir sapma")
    ax.axvline(sap.mean(), color=RED, lw=1.8,
               label=f"Ortalama: {sap.mean():+,.1f}")
    ax.set_xlabel("Gunluk kar sapmasi (tahmin - gercek)")
    ax.set_ylabel("Gun sayisi")
    ax.set_title("Kar Tahmin Hatasinin Dagilimi", loc="left")
    ax.legend(fontsize=8)

    # --- 4.5 Ozet kart ---
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    g, t = report["gercek_net_kar"], report["tahmin_net_kar"]
    rows = [
        ("Gercek net kar", f"{g:,.0f}", NAVY),
        ("Tahmin net kar", f"{t:,.0f}", TEAL),
        ("Mutlak sapma", f"{t-g:+,.0f}", ORANGE),
        ("Yuzdesel sapma", f"{(t-g)/g*100:+.2f}%", GREEN if abs((t-g)/g) < 0.05 else RED),
        ("Gunluk MAPE", f"{report['kar_mape_yuzde']:.2f}%", GREY),
        ("Test gun sayisi", f"{report['test_gun']}", GREY),
    ]
    ax.text(0.5, 1.0, "KAR TAHMIN OZETI", ha="center", fontsize=11,
            fontweight="bold", color=NAVY, transform=ax.transAxes)
    y = 0.86
    for name, val, col in rows:
        ax.text(0.03, y, name, fontsize=9.5, transform=ax.transAxes, va="center")
        ax.text(0.97, y, val, fontsize=11.5, fontweight="bold", color=col,
                ha="right", transform=ax.transAxes, va="center")
        ax.plot([0.03, 0.97], [y - 0.055, y - 0.055], color="#E0E0E0",
                lw=0.8, transform=ax.transAxes, clip_on=False)
        y -= 0.145
    ax.text(0.5, 0.02,
            "Toplam kar tahmini gercege cok yakin;\n"
            "gunluk sapmalar birbirini dengeliyor.",
            ha="center", fontsize=8.5, style="italic", color=GREY,
            transform=ax.transAxes)

    path = os.path.join(OUTPUT_DIR, "panel_kar.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> list[str]:
    report, comp, imp, pred = load_all()
    paths = [
        panel_accuracy(report, comp, pred),
        panel_features(report, imp),
        panel_fe_comparison(report, comp),
        panel_profit(report, pred),
    ]
    print("=" * 70)
    print("GORSELLESTIRME TAMAMLANDI")
    print("=" * 70)
    for p in paths:
        print(f"  [OK] {os.path.basename(p)}")
    return paths


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"\nHATA: {exc}\n", file=sys.stderr)
        sys.exit(1)
