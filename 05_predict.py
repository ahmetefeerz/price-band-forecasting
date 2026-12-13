#!/usr/bin/env python3
"""
05_predict.py
=============
Egitilmis modelle yeni gunler icin fiyat araligi tahmini ve kar hesabi.

Kullanim:
    # Tek gun (komut satirindan)
    python3 05_predict.py --maliyet 63.5 --rakip 98.0 --stok 620 \\
                          --kampanya 1 --indirim 0.12 --adet 30

    # Toplu (CSV'den)
    python3 05_predict.py --csv yeni_gunler.csv

CSV semasi, satis_veri_sablonu.xlsx ile ayni olmalidir. Gecikmeli (lag)
ozellikler icin gecmis veri de gereklidir; script bunu otomatik olarak
sales_data_v2.csv'den (veya --gecmis ile verilen dosyadan) alir.
"""

from __future__ import annotations

import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd

# Cikti dizini: SALES_OUTPUT_DIR ortam degiskeni ile degistirilebilir.
#   Linux/macOS : export SALES_OUTPUT_DIR="./cikti"
#   Windows     : set SALES_OUTPUT_DIR=.\cikti
OUTPUT_DIR = os.environ.get("SALES_OUTPUT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "output"))
ARTIFACT_PATH = os.path.join(OUTPUT_DIR, "model_artifacts.joblib")
DEFAULT_HISTORY = os.path.join(OUTPUT_DIR, "sales_data_v2.csv")


def _load_pipeline_module():
    """
    02_model_pipeline.py'yi modul olarak yukler.

    Dosya adi rakamla basladigi icin normal 'import' calismaz; importlib ile
    dosya yolundan yukluyoruz.
    """
    import importlib.util

    if "model_pipeline" in sys.modules:
        return sys.modules["model_pipeline"]

    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(
        "model_pipeline", os.path.join(here, "02_model_pipeline.py")
    )
    if spec is None or spec.loader is None:
        raise ImportError("02_model_pipeline.py yuklenemedi.")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["model_pipeline"] = mod
    spec.loader.exec_module(mod)
    return mod


def _register_custom_classes(mod) -> None:
    """
    Pickle uyumlulugu.

    Model, 02_model_pipeline.py '__main__' olarak calisirken kaydedildi. Bu
    yuzden pickle, OrdinalBinClassifier ve OrdinalLabelEncoder siniflarini
    '__main__' modulunde arar. Buradan calistirildiginda '__main__' bu script
    oldugu icin siniflari ona enjekte ediyoruz.
    """
    main_mod = sys.modules["__main__"]
    for cls_name in ("OrdinalBinClassifier", "OrdinalLabelEncoder"):
        if hasattr(mod, cls_name) and not hasattr(main_mod, cls_name):
            setattr(main_mod, cls_name, getattr(mod, cls_name))


USAGE_HELP = """
HATA: Tek gun tahmini icin su arguman(lar) eksik: {eksik}

En az uc bilgi gereklidir -- fiyat karari bu ucune bakarak verilir:

    --maliyet   Birim maliyet (alis + lojistik)
    --rakip     Rakibin ayni gunku fiyati
    --stok      GUN BASI stok (satis dusulmeden once)

ORNEK -- tek gun:

    python3 05_predict.py --maliyet 63.5 --rakip 98.0 --stok 620

ORNEK -- kampanya ve kar hesabiyla:

    python3 05_predict.py --maliyet 63.5 --rakip 98.0 --stok 620 \\
                          --kampanya 1 --indirim 0.12 --adet 30

ORNEK -- toplu tahmin (CSV'den):

    python3 05_predict.py --csv yeni_gunler.csv

ORNEK -- hazir demo (arguman gerektirmez):

    python3 05_predict.py --demo

Tum secenekler icin:  python3 05_predict.py --help
"""


def load_artifacts(path: str = ARTIFACT_PATH) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model bulunamadi: {path}\nOnce '02_model_pipeline.py' calistirin."
        )
    _register_custom_classes(_load_pipeline_module())
    art = joblib.load(path)
    required = {"model", "label_encoder", "feature_columns",
                "category_price_map", "commission_rate"}
    missing = required - set(art)
    if missing:
        raise ValueError(f"Model dosyasi bozuk, eksik anahtar(lar): {missing}")
    return art


# Karar aninda bilinmesi gereken sutunlar ve gecerli araliklari
INPUT_SPEC = {
    "Birim_Maliyet":       dict(zorunlu=True,  min=0.01, max=1e7,  varsayilan=None),
    "Rakip_Fiyat":         dict(zorunlu=True,  min=0.01, max=1e7,  varsayilan=None),
    "Stok_Baslangic":      dict(zorunlu=True,  min=0.0,  max=1e9,  varsayilan=None),
    "Kampanya":            dict(zorunlu=False, min=0.0,  max=1.0,  varsayilan=0),
    "Indirim_Orani":       dict(zorunlu=False, min=0.0,  max=0.9,  varsayilan=0.0),
    "Pazarlama_Harcamasi": dict(zorunlu=False, min=0.0,  max=1e9,  varsayilan=0.0),
    "Tatil":               dict(zorunlu=False, min=0.0,  max=1.0,  varsayilan=0),
}


def validate_input_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """
    Girdi satirlarini dogrular ve eksik opsiyonel sutunlari varsayilanla doldurur.

    Bu kontrol olmadan gecersiz degerler (negatif maliyet, %150 indirim) sessizce
    kabul edilir ve model anlamsiz ama guvenli gorunen bir tahmin uretir --
    sessiz hata, gurultulu hatadan cok daha tehlikelidir.
    """
    df = rows.copy()

    if "Tarih" not in df.columns:
        raise ValueError("'Tarih' sutunu zorunludur (format: YYYY-AA-GG).")

    df["Tarih"] = pd.to_datetime(df["Tarih"], errors="coerce")
    if df["Tarih"].isna().any():
        bad = rows.loc[df["Tarih"].isna(), "Tarih"].tolist()[:5]
        raise ValueError(f"Cozumlenemeyen tarih(ler): {bad}. Format YYYY-AA-GG olmali.")
    if df["Tarih"].duplicated().any():
        dup = df.loc[df["Tarih"].duplicated(), "Tarih"].dt.strftime("%Y-%m-%d").tolist()[:5]
        raise ValueError(f"Tekrarlanan tarih(ler): {dup}. Her gun tek satir olmali.")

    eksik_zorunlu = [c for c, sp in INPUT_SPEC.items()
                     if sp["zorunlu"] and c not in df.columns]
    if eksik_zorunlu:
        raise ValueError(
            "Zorunlu sutun(lar) eksik: " + ", ".join(eksik_zorunlu) + "\n"
            "Beklenen sema (satis_veri_sablonu.xlsx ile ayni):\n  "
            + ", ".join(["Tarih"] + list(INPUT_SPEC))
        )

    hatalar: list[str] = []
    for col, sp in INPUT_SPEC.items():
        if col not in df.columns:
            df[col] = sp["varsayilan"]
            continue

        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            if sp["zorunlu"]:
                satirlar = (df.index[df[col].isna()] + 1).tolist()[:5]
                hatalar.append(f"  - {col}: {satirlar}. satirlarda sayisal olmayan/bos deger")
                continue
            df[col] = df[col].fillna(sp["varsayilan"])

        disarida = df[(df[col] < sp["min"]) | (df[col] > sp["max"])]
        if not disarida.empty:
            ornek = disarida[col].tolist()[:3]
            hatalar.append(
                f"  - {col}: {sp['min']} ile {sp['max']} arasinda olmali, "
                f"gorulen: {ornek}"
            )

    if hatalar:
        raise ValueError("Girdi dogrulama basarisiz:\n" + "\n".join(hatalar))

    # Is mantigi uyarilari (engelleyici degil)
    zarar = df["Rakip_Fiyat"] < df["Birim_Maliyet"]
    if zarar.any():
        print(f"  [UYARI] {int(zarar.sum())} satirda rakip fiyati birim maliyetin altinda.")
    if (df["Indirim_Orani"] > 0).any() and (df["Kampanya"] == 0).all():
        print("  [UYARI] Indirim girilmis ama Kampanya=0. Kampanya=1 olmali mi?")

    return df


def build_features_for_new_rows(history: pd.DataFrame,
                                new_rows: pd.DataFrame) -> pd.DataFrame:
    """
    Yeni gunler icin ozellik uretir.

    Gecikmeli ve hareketli ozellikler gecmis veri gerektirdiginden, gecmis ve
    yeni satirlar birlestirilip ozellikler hesaplanir, sonra yalnizca yeni
    satirlar dondurulur. Bu, egitimdeki ile BIREBIR ayni ozellik uretim
    mantiginin kullanilmasini garanti eder.
    """
    mod = _load_pipeline_module()

    # Yeni satirlarda Fiyat bilinmiyor -> gecici olarak NaN,
    # ozellik uretiminde yalnizca GECMIS fiyatlar kullanildigi icin sorun olmaz.
    if "Fiyat" not in new_rows.columns:
        new_rows = new_rows.assign(Fiyat=np.nan)
    if "Adet" not in new_rows.columns:
        new_rows = new_rows.assign(Adet=np.nan)

    # Gecmis veri, yeni tarihleri kapsayacak kadar geriye gidiyor mu?
    gecmis_son = pd.to_datetime(history["Tarih"]).max()
    yeni_ilk = pd.to_datetime(new_rows["Tarih"]).min()
    fark = (yeni_ilk - gecmis_son).days
    if fark < 1:
        raise ValueError(
            f"Tahmin tarihi ({yeni_ilk:%Y-%m-%d}) gecmis verinin son gununden "
            f"({gecmis_son:%Y-%m-%d}) sonra olmalidir.\n"
            f"Gecmise donuk tahmin icin --gecmis ile daha eski bir dosya verin."
        )
    if fark > 30:
        print(f"  [UYARI] Tahmin tarihi, gecmis verinin {fark} gun sonrasi. "
              f"Gecikmeli ozellikler bayat olacagi icin dogruluk duser.")

    combined = pd.concat([history, new_rows], ignore_index=True)
    combined["Tarih"] = pd.to_datetime(combined["Tarih"])
    combined = combined.sort_values("Tarih").reset_index(drop=True)

    # Ozellik uretimi sirasinda NaN Fiyat satirlari dropna ile dusmesin diye
    # gecici doldurma yapip sonra yalnizca gecmise dayali sutunlari kullaniyoruz.
    tail_mask = combined["Fiyat"].isna()
    combined.loc[tail_mask, "Fiyat"] = combined["Fiyat"].ffill()
    combined.loc[combined["Adet"].isna(), "Adet"] = combined["Adet"].ffill()

    fe, _ = mod.add_engineered_features(combined)
    fe["Tarih"] = pd.to_datetime(fe["Tarih"])
    target_dates = pd.to_datetime(new_rows["Tarih"])
    result = fe[fe["Tarih"].isin(target_dates)].reset_index(drop=True)
    if result.empty:
        raise ValueError(
            "Yeni satirlar icin ozellik uretilemedi. Gecmis verinin, yeni "
            "tarihlerden en az 7 gun oncesini kapsadigindan emin olun."
        )
    return result


def predict(art: dict, feats: pd.DataFrame,
            adet: pd.Series | None = None) -> pd.DataFrame:
    model = art["model"]
    le = art["label_encoder"]
    cols = art["feature_columns"]
    price_map = art["category_price_map"]
    comm = art["commission_rate"]

    missing = [c for c in cols if c not in feats.columns]
    if missing:
        raise ValueError(f"Ozellik(ler) eksik: {missing}")

    X = feats[cols].to_numpy(dtype=float)
    codes = model.predict(X)
    labels = le.inverse_transform(codes)

    try:
        proba = model.predict_proba(X)
    except Exception:
        proba = None

    out = pd.DataFrame({
        "Tarih": feats["Tarih"].dt.strftime("%Y-%m-%d"),
        "Tahmin_Aralik": labels,
        "Tahmin_Fiyat": [round(price_map[l], 2) for l in labels],
    })

    if proba is not None:
        out["Guven"] = [f"{p.max():.1%}" for p in proba]
        for i, lab in enumerate(le.classes_):
            out[f"P({lab})"] = [f"{p[i]:.1%}" for p in proba]

    if adet is not None:
        a = pd.Series(adet).reset_index(drop=True)
        out["Adet"] = a
        out["Beklenen_Ciro"] = (out["Tahmin_Fiyat"] * a).round(2)
        out["Komisyon"] = (out["Beklenen_Ciro"] * comm).round(2)
        if "Birim_Maliyet" in feats.columns:
            out["Mal_Maliyeti"] = (feats["Birim_Maliyet"].values * a).round(2)
            out["Beklenen_Net_Kar"] = (
                out["Beklenen_Ciro"] - out["Komisyon"] - out["Mal_Maliyeti"]
            ).round(2)
        else:
            out["Beklenen_Kar"] = (out["Beklenen_Ciro"] - out["Komisyon"]).round(2)

    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Fiyat araligi tahmini ve kar hesabi",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--csv", help="Toplu tahmin icin girdi CSV yolu")
    ap.add_argument("--gecmis", default=DEFAULT_HISTORY,
                    help="Gecikmeli ozellikler icin gecmis veri CSV yolu")
    ap.add_argument("--tarih", help="Tek gun tahmini icin tarih (YYYY-AA-GG)")
    ap.add_argument("--maliyet", type=float, help="Birim maliyet")
    ap.add_argument("--rakip", type=float, help="Rakip fiyati")
    ap.add_argument("--stok", type=int, help="Gun basi stok")
    ap.add_argument("--kampanya", type=int, default=0, choices=[0, 1])
    ap.add_argument("--indirim", type=float, default=0.0, help="Planlanan indirim (0.15 = %%15)")
    ap.add_argument("--pazarlama", type=float, default=0.0)
    ap.add_argument("--tatil", type=int, default=0, choices=[0, 1])
    ap.add_argument("--adet", type=float, help="Beklenen satis adedi (kar hesabi icin)")
    ap.add_argument("--demo", action="store_true",
                    help="Ornek degerlerle 3 gunluk tahmin calistirir (arguman gerektirmez)")
    args = ap.parse_args()

    if args.demo:
        args.maliyet = args.maliyet if args.maliyet is not None else 63.5
        args.rakip = args.rakip if args.rakip is not None else 98.0
        args.stok = args.stok if args.stok is not None else 620
        args.kampanya = 1
        args.indirim = 0.12
        args.adet = args.adet or 30
        print("DEMO MODU -- ornek degerler kullaniliyor "
              "(maliyet=63.5, rakip=98.0, stok=620, kampanya=1, indirim=0.12, adet=30)\n")

    art = load_artifacts()
    print(f"Model: {art.get('model_name', '?')}  |  "
          f"Ozellik seti: {art.get('feature_set', '?')}  |  "
          f"Komisyon: %{art['commission_rate']*100:.0f}")

    if not os.path.exists(args.gecmis):
        raise FileNotFoundError(f"Gecmis veri bulunamadi: {args.gecmis}")
    history = pd.read_csv(args.gecmis)
    history["Tarih"] = pd.to_datetime(history["Tarih"])

    if args.csv:
        if not os.path.exists(args.csv):
            raise FileNotFoundError(f"Girdi CSV bulunamadi: {args.csv}")
        new_rows = pd.read_csv(args.csv)
        if new_rows.empty:
            raise ValueError(f"Girdi CSV bos: {args.csv}")
    else:
        needed = {"--maliyet": args.maliyet, "--rakip": args.rakip, "--stok": args.stok}
        eksik = [k for k, v in needed.items() if v is None]
        if eksik:
            print(USAGE_HELP.format(eksik=", ".join(eksik)), file=sys.stderr)
            sys.exit(2)
        tarih = (pd.to_datetime(args.tarih) if args.tarih
                 else history["Tarih"].max() + pd.Timedelta(days=1))
        new_rows = pd.DataFrame([{
            "Tarih": tarih,
            "Birim_Maliyet": args.maliyet,
            "Rakip_Fiyat": args.rakip,
            "Kampanya": args.kampanya,
            "Indirim_Orani": args.indirim,
            "Pazarlama_Harcamasi": args.pazarlama,
            "Stok_Baslangic": args.stok,
            "Tatil": args.tatil,
        }])

    new_rows = validate_input_rows(new_rows)
    feats = build_features_for_new_rows(history, new_rows)
    adet = new_rows["Adet"] if "Adet" in new_rows.columns else (
        pd.Series([args.adet] * len(new_rows)) if args.adet else None
    )
    result = predict(art, feats, adet)

    print("\n" + "=" * 70)
    print("TAHMIN SONUCU")
    print("=" * 70)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(result.to_string(index=False))

    out_path = os.path.join(OUTPUT_DIR, "yeni_tahminler.csv")
    result.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n[OK] Kaydedildi: {out_path}")


if __name__ == "__main__":
    # Beklenen hatalarda kullaniciya traceback yerine net mesaj goster.
    # Beklenmeyen hatalarda traceback korunur (hata ayiklama icin gerekli).
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nHATA: {exc}\n", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nIptal edildi.", file=sys.stderr)
        sys.exit(130)
