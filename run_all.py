#!/usr/bin/env python3
"""
run_all.py
==========
Tum boru hattini tek komutla calistirir.

Kullanim:
    python3 run_all.py                  # tam zincir
    python3 run_all.py --atla 01        # veri uretimini atla (kendi verinizi kullaniyorsaniz)
    python3 run_all.py --cikti ./sonuc  # cikti dizinini belirt

Adimlar sirayla calisir; biri basarisiz olursa zincir durur ve hangi adimda
kaldigini bildirir.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

STEPS = [
    ("01", "01_data_generator.py", "Sentetik veri uretimi (730 gun)"),
    ("02", "02_model_pipeline.py", "Model egitimi ve kar analizi"),
    ("03", "03_excel_template.py", "Excel veri giris sablonu"),
    ("04", "04_visualization.py", "Gorsellestirme panelleri"),
]

REQUIRED_PACKAGES = [
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("sklearn", "scikit-learn"),
    ("xgboost", "xgboost"),
    ("scipy", "scipy"),
    ("joblib", "joblib"),
    ("matplotlib", "matplotlib"),
    ("openpyxl", "openpyxl"),
]


def check_dependencies() -> None:
    """Eksik paketleri calistirmadan once bildirir."""
    import importlib.util

    eksik = [pip_ad for mod, pip_ad in REQUIRED_PACKAGES
             if importlib.util.find_spec(mod) is None]
    if eksik:
        print("HATA: Eksik paket(ler): " + ", ".join(eksik), file=sys.stderr)
        print("\nKurulum icin:\n    pip install -r requirements.txt\n", file=sys.stderr)
        sys.exit(1)

    if sys.version_info < (3, 10):
        print(f"HATA: Python 3.10+ gerekli (mevcut: {sys.version.split()[0]})",
              file=sys.stderr)
        sys.exit(1)


def run_step(kod: str, dosya: str, aciklama: str, env: dict) -> float:
    yol = os.path.join(HERE, dosya)
    if not os.path.exists(yol):
        raise FileNotFoundError(f"Script bulunamadi: {yol}")

    print(f"\n{'='*72}\n[{kod}] {aciklama}\n{'='*72}")
    t0 = time.time()
    sonuc = subprocess.run([sys.executable, yol], env=env)
    sure = time.time() - t0

    if sonuc.returncode != 0:
        print(f"\n{'='*72}", file=sys.stderr)
        print(f"ZINCIR DURDU -- adim [{kod}] {dosya} basarisiz "
              f"(cikis kodu {sonuc.returncode})", file=sys.stderr)
        print(f"{'='*72}\n", file=sys.stderr)
        sys.exit(sonuc.returncode)

    print(f"\n[{kod}] tamamlandi -- {sure:.1f} sn")
    return sure


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Fiyat tahmin boru hattini uctan uca calistirir",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--atla", nargs="*", default=[], metavar="KOD",
                    choices=[k for k, _, _ in STEPS],
                    help="Atlanacak adim kodlari (ornek: --atla 01 03)")
    ap.add_argument("--cikti", metavar="DIZIN",
                    help="Cikti dizini (SALES_OUTPUT_DIR ortam degiskenini ezer)")
    args = ap.parse_args()

    check_dependencies()

    env = os.environ.copy()
    if args.cikti:
        env["SALES_OUTPUT_DIR"] = os.path.abspath(args.cikti)
    cikti_dizin = env.get("SALES_OUTPUT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "output"))
    os.makedirs(cikti_dizin, exist_ok=True)

    print("=" * 72)
    print("FIYAT ARALIGI TAHMIN MODELI -- TAM BORU HATTI")
    print("=" * 72)
    print(f"Python       : {sys.version.split()[0]}")
    print(f"Cikti dizini : {cikti_dizin}")
    atlanan = set(args.atla)
    if atlanan:
        print(f"Atlanan adim : {', '.join(sorted(atlanan))}")

    toplam = 0.0
    calisan = 0
    for kod, dosya, aciklama in STEPS:
        if kod in atlanan:
            print(f"\n[{kod}] ATLANDI -- {aciklama}")
            continue
        toplam += run_step(kod, dosya, aciklama, env)
        calisan += 1

    print(f"\n{'='*72}")
    print(f"TAMAMLANDI -- {calisan} adim, toplam {toplam:.1f} sn")
    print(f"{'='*72}")
    print(f"\nCikti dizini: {cikti_dizin}\n")

    beklenen = [
        "sales_data_v2.csv", "model_artifacts.joblib", "model_report.json",
        "model_comparison.csv", "feature_importance_v2.csv", "model_predictions.csv",
        "satis_veri_sablonu.xlsx", "panel_dogruluk.png", "panel_ozellikler.png",
        "panel_fe_karsilastirma.png", "panel_kar.png",
    ]
    for ad in beklenen:
        yol = os.path.join(cikti_dizin, ad)
        if os.path.exists(yol):
            kb = os.path.getsize(yol) / 1024
            print(f"  [OK]    {ad:32s} {kb:8.1f} KB")
        else:
            print(f"  [YOK]   {ad}")

    print("\nSonraki adim -- tahmin yapmak icin:")
    print("    python3 05_predict.py --demo")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nHATA: {exc}\n", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nIptal edildi.", file=sys.stderr)
        sys.exit(130)
