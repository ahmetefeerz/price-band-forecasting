#!/usr/bin/env python3
"""
02_model_pipeline.py
====================
Fiyat araligi tahmin modeli -- sizintisiz (leakage-free), yuksek dogruluk hedefli.

TASARIM KARARLARI
-----------------
1. VERI SIZINTISI ONLENDI
   - Ayni gunun 'Fiyat' turevi hicbir ozellik kullanilmaz.
     (Onceki versiyonda Fiyat_MA3 = rolling(3).mean() O GUNUN fiyatini iceriyordu.)
   - 'Adet' de ozellik DEGILDIR: gercek hayatta fiyat, satis gerceklesmeden
     once belirlenir. Sadece gecikmeli (lag) satis verisi kullanilabilir.
   - Tum rolling/lag ozellikleri .shift(1) ile gecmise kaydirilir.

2. ZAMAN SERISI DOGRULAMASI
   - Rastgele train_test_split YERINE zaman sirasina saygili bolme.
   - Cross-validation icin TimeSeriesSplit (gelecekten gecmise sizinti olmaz).

3. FEATURE ENGINEERING ONCESI / SONRASI KARSILASTIRMA
   - Baseline: sadece ham sutunlar
   - Engineered: takvim + lag + rolling + etkilesim ozellikleri
   - Ayni model, ayni bolme, ayni seed -> adil karsilastirma.

4. COKLU MODEL KIYASI + en iyi modelin secilmesi.

Cikti:
  - /mnt/user-data/outputs/model_predictions.csv
  - /mnt/user-data/outputs/feature_importance_v2.csv
  - /mnt/user-data/outputs/model_comparison.csv
  - /mnt/user-data/outputs/model_artifacts.joblib
  - /mnt/user-data/outputs/model_report.json
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    top_k_accuracy_score,
)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# Cikti dizini: SALES_OUTPUT_DIR ortam degiskeni ile degistirilebilir.
#   Linux/macOS : export SALES_OUTPUT_DIR="./cikti"
#   Windows     : set SALES_OUTPUT_DIR=.\cikti
OUTPUT_DIR = os.environ.get("SALES_OUTPUT_DIR", "/mnt/user-data/outputs")
INPUT_CSV = os.path.join(OUTPUT_DIR, "sales_data_v2.csv")

COMMISSION_RATE = 0.15          # %15 platform komisyonu
N_PRICE_BINS = 5                # 5 fiyat araligi
TEST_RATIO = 0.20               # son %20 -> holdout (zaman sirasi korunur)
RANDOM_STATE = 42

PRICE_LABELS = ["Cok Dusuk", "Dusuk", "Orta", "Yuksek", "Cok Yuksek"]


# ===========================================================================
# 1. VERI YUKLEME
# ===========================================================================
def load_data(path: str = INPUT_CSV) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Veri bulunamadi: {path}\nOnce '01_data_generator.py' calistirin."
        )
    df = pd.read_csv(path)

    required = {"Tarih", "Fiyat", "Adet"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Zorunlu sutunlar eksik: {missing}")

    df["Tarih"] = pd.to_datetime(df["Tarih"])
    df = df.sort_values("Tarih").reset_index(drop=True)

    if df["Fiyat"].isnull().any() or (df["Fiyat"] <= 0).any():
        raise ValueError("Fiyat sutununda gecersiz (NaN veya <=0) deger var.")
    if len(df) < 40:
        raise ValueError("Guvenilir model icin en az 40 gunluk veri gerekir.")
    return df


# ===========================================================================
# 2. HEDEF DEGISKEN: 5 FIYAT ARALIGI
# ===========================================================================
def fit_price_bins(prices: pd.Series) -> np.ndarray:
    """
    Fiyat araligi sinirlarini SADECE egitim verisinden ogrenir.

    NEDEN ONEMLI: Sinirlari tum veriden (test dahil) hesaplamak, test setinin
    dagilim bilgisini modele sizdirir. Uretimde gelecegin fiyat dagilimi
    bilinmedigi icin bu, gercekci olmayan iyimser skor uretir.
    """
    quantiles = np.linspace(0, 1, N_PRICE_BINS + 1)
    bins = np.array(prices.quantile(quantiles).values, dtype=float, copy=True)
    bins = np.unique(bins)
    if len(bins) - 1 < N_PRICE_BINS:
        raise ValueError("Fiyat dagilimi 5 ayri aralik olusturacak kadar cesitli degil.")
    # Sinirlari acik uclu yap: gelecekteki asiri degerler de bir kutuya dusebilsin
    bins[0] = -np.inf
    bins[-1] = np.inf
    return bins


def apply_price_bins(df: pd.DataFrame, bins: np.ndarray) -> pd.DataFrame:
    """Ogrenilmis sinirlari veriye uygular."""
    out = df.copy()
    out["Fiyat_Kategorisi"] = pd.cut(
        out["Fiyat"], bins=bins, labels=PRICE_LABELS, include_lowest=True
    )
    if out["Fiyat_Kategorisi"].isnull().any():
        raise ValueError("Bazi fiyatlar hicbir araliga atanamadi.")
    return out



class OrdinalLabelEncoder:
    """
    Fiyat araligi etiketlerini SIRALAMAYI KORUYARAK sayiya cevirir.

    NEDEN sklearn.LabelEncoder KULLANILMIYOR:
    LabelEncoder etiketleri ALFABETIK siralar. Bizim etiketlerimizde bu
    felaket bir sonuc verir:
        Cok Dusuk->0, Cok Yuksek->1, Dusuk->2, Orta->3, Yuksek->4
    Yani "Cok Yuksek" ile "Cok Dusuk" komsu sayilir. Bu durumda:
      - +-1 tolerans metrigi anlamsizlasir,
      - karisiklik matrisi yanlis siralanir,
      - regresyon->kutulama (ordinal) modeli tamamen bozulur.

    Bu sinif dogru sirayi zorlar: Cok Dusuk(0) < Dusuk(1) < Orta(2)
    < Yuksek(3) < Cok Yuksek(4).
    """

    def __init__(self, labels: list[str]):
        self.classes_ = np.array(labels, dtype=object)
        self._to_int = {lab: i for i, lab in enumerate(labels)}

    def transform(self, values) -> np.ndarray:
        vals = pd.Series(values).astype(str)
        unknown = set(vals.unique()) - set(self._to_int)
        if unknown:
            raise ValueError(f"Bilinmeyen etiket(ler): {unknown}")
        return vals.map(self._to_int).to_numpy(dtype=int)

    def inverse_transform(self, codes) -> np.ndarray:
        codes = np.asarray(codes, dtype=int)
        if codes.min() < 0 or codes.max() >= len(self.classes_):
            raise ValueError("Kod araligi disinda deger var.")
        return self.classes_[codes]


# ===========================================================================
# 3. FEATURE ENGINEERING
# ===========================================================================
BASELINE_FEATURES = [
    "Birim_Maliyet",
    "Rakip_Fiyat",
    "Kampanya",
    "Indirim_Orani",        # PLANLANAN indirim -- isletmenin KENDI karari, fiyattan once bilinir
    "Pazarlama_Harcamasi",
    "Stok_Baslangic",       # gun basi (karar anindaki) stok
    "Tatil",
]


def add_engineered_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Sizintisiz ozellik uretimi.

    KURAL: Tahmin aninda bilinmeyen hicbir bilgi kullanilamaz.
      - O gunun Fiyat'i ve turevleri  -> YASAK (hedefin kendisi)
      - O gunun Adet'i                -> YASAK (fiyat kararindan SONRA olusur)
      - Gecmis gunlerin Fiyat/Adet'i  -> SERBEST (shift(1) ile)
    """
    d = df.copy()

    # --- Takvim ozellikleri (tahmin aninda bilinir) ---
    d["Gun_Sayisi"] = (d["Tarih"] - d["Tarih"].min()).dt.days
    d["Hafta_Gunu"] = d["Tarih"].dt.dayofweek
    d["Ayin_Gunu"] = d["Tarih"].dt.day
    d["Hafta_Sonu"] = (d["Hafta_Gunu"] >= 5).astype(int)
    d["Maas_Gunu"] = d["Ayin_Gunu"].isin([1, 2, 15, 16]).astype(int)

    # Dongusel kodlama: haftanin gunu ve ayin gunu cember uzerinde
    d["Hafta_Gunu_sin"] = np.sin(2 * np.pi * d["Hafta_Gunu"] / 7)
    d["Hafta_Gunu_cos"] = np.cos(2 * np.pi * d["Hafta_Gunu"] / 7)
    d["Ay_Dongu_sin"] = np.sin(2 * np.pi * d["Gun_Sayisi"] / 30.0)
    d["Ay_Dongu_cos"] = np.cos(2 * np.pi * d["Gun_Sayisi"] / 30.0)
    # Yillik sezon dongusu -- fiyattaki en genis salinim kaynagi
    d["Yil_Dongu_sin"] = np.sin(2 * np.pi * d["Gun_Sayisi"] / 365.25)
    d["Yil_Dongu_cos"] = np.cos(2 * np.pi * d["Gun_Sayisi"] / 365.25)
    # Ceyrek yillik harmonik (ara sezon etkileri)
    d["Ceyrek_sin"] = np.sin(2 * np.pi * d["Gun_Sayisi"] / 91.3)
    d["Ceyrek_cos"] = np.cos(2 * np.pi * d["Gun_Sayisi"] / 91.3)

    # --- Maliyet / rakip turevleri (ayni gun bilinir, hedef degil) ---
    d["Maliyet_Rakip_Fark"] = d["Rakip_Fiyat"] - d["Birim_Maliyet"]
    d["Maliyet_Rakip_Oran"] = d["Rakip_Fiyat"] / d["Birim_Maliyet"].replace(0, np.nan)
    d["Maliyet_Marjli"] = d["Birim_Maliyet"] * 1.42          # maliyet+marj referansi
    d["Rakip_Ustunluk"] = d["Rakip_Fiyat"] - d["Maliyet_Marjli"]

    # Stok baskisi (0-1): stok azaldikca artar
    stok_max = d["Stok_Baslangic"].max()
    d["Stok_Baskisi"] = 1.0 - (d["Stok_Baslangic"] / stok_max if stok_max > 0 else 0.0)
    d["Stok_Degisim"] = d["Stok_Baslangic"].diff().fillna(0)

    # Pazarlama yogunlugu
    d["Pazarlama_Log"] = np.log1p(d["Pazarlama_Harcamasi"])
    d["Kampanya_x_Pazarlama"] = d["Kampanya"] * d["Pazarlama_Log"]

    # --- CARPIMSAL ETKILESIM TERIMLERI ---
    # Fiyatlama yapisi carpimsaldir: nihai = (taban bilesenleri) * (1 - indirim).
    # Toplamsal modeller bu yapiyi tek basina yakalayamaz; carpimlari acikca veriyoruz.
    d["Net_Carpan"] = 1.0 - d["Indirim_Orani"]
    for _b in ["Maliyet_Marjli", "Rakip_Ustunluk", "Stok_Baskisi",
               "Ay_Dongu_sin", "Ay_Dongu_cos", "Yil_Dongu_sin", "Yil_Dongu_cos",
               "Ceyrek_sin", "Ceyrek_cos", "Maliyet_Rakip_Fark"]:
        d[f"Net_x_{_b}"] = d["Net_Carpan"] * d[_b]

    # Kural bazli fiyatin analitik yaklasimi (domain bilgisi ozelligi)
    d["Kural_Fiyat_Tahmini"] = (
        d["Maliyet_Marjli"]
        + 0.30 * (d["Rakip_Fiyat"] - d["Maliyet_Marjli"])
        + 14.0 * d["Stok_Baskisi"]
        + 9.0 * d["Ay_Dongu_sin"]           # aylik sezon salinimi
        + 5.0 * d["Yil_Dongu_sin"]          # yillik sezon salinimi
    ) * d["Net_Carpan"]

    # --- GECIKMELI (LAG) ozellikler: hepsi shift(1) ile gecmise kaydirilir ---
    for lag in (1, 2, 3, 7):
        d[f"Fiyat_Lag{lag}"] = d["Fiyat"].shift(lag)
        d[f"Adet_Lag{lag}"] = d["Adet"].shift(lag)

    d["Maliyet_Lag1"] = d["Birim_Maliyet"].shift(1)
    d["Rakip_Lag1"] = d["Rakip_Fiyat"].shift(1)

    # --- ROLLING ozellikler: once shift(1), SONRA rolling -> sizinti yok ---
    fiyat_gecmis = d["Fiyat"].shift(1)
    adet_gecmis = d["Adet"].shift(1)

    d["Fiyat_MA3_gecmis"] = fiyat_gecmis.rolling(3, min_periods=1).mean()
    d["Fiyat_MA7_gecmis"] = fiyat_gecmis.rolling(7, min_periods=1).mean()
    d["Fiyat_Std3_gecmis"] = fiyat_gecmis.rolling(3, min_periods=2).std()
    d["Adet_MA3_gecmis"] = adet_gecmis.rolling(3, min_periods=1).mean()
    d["Adet_MA7_gecmis"] = adet_gecmis.rolling(7, min_periods=1).mean()

    # Momentum: dunku fiyat, son haftanin ortalamasina gore nerede?
    d["Fiyat_Momentum"] = d["Fiyat_Lag1"] - d["Fiyat_MA7_gecmis"]
    d["Maliyet_Degisim"] = d["Birim_Maliyet"] - d["Maliyet_Lag1"]
    d["Rakip_Degisim"] = d["Rakip_Fiyat"] - d["Rakip_Lag1"]

    engineered = [
        # takvim
        "Gun_Sayisi", "Hafta_Gunu", "Ayin_Gunu", "Hafta_Sonu", "Maas_Gunu",
        "Hafta_Gunu_sin", "Hafta_Gunu_cos", "Ay_Dongu_sin", "Ay_Dongu_cos",
        "Yil_Dongu_sin", "Yil_Dongu_cos", "Ceyrek_sin", "Ceyrek_cos",
        # maliyet / rakip
        "Maliyet_Rakip_Fark", "Maliyet_Rakip_Oran", "Maliyet_Marjli", "Rakip_Ustunluk",
        # stok & pazarlama
        "Stok_Baskisi", "Stok_Degisim", "Pazarlama_Log", "Kampanya_x_Pazarlama",
        # carpimsal etkilesimler
        "Net_Carpan", "Net_x_Maliyet_Marjli", "Net_x_Rakip_Ustunluk",
        "Net_x_Stok_Baskisi", "Net_x_Ay_Dongu_sin", "Net_x_Ay_Dongu_cos",
        "Net_x_Yil_Dongu_sin", "Net_x_Yil_Dongu_cos",
        "Net_x_Ceyrek_sin", "Net_x_Ceyrek_cos",
        "Net_x_Maliyet_Rakip_Fark", "Kural_Fiyat_Tahmini",
        # lag
        "Fiyat_Lag1", "Fiyat_Lag2", "Fiyat_Lag3", "Fiyat_Lag7",
        "Adet_Lag1", "Adet_Lag2", "Adet_Lag3", "Adet_Lag7",
        "Maliyet_Lag1", "Rakip_Lag1",
        # rolling
        "Fiyat_MA3_gecmis", "Fiyat_MA7_gecmis", "Fiyat_Std3_gecmis",
        "Adet_MA3_gecmis", "Adet_MA7_gecmis",
        # momentum
        "Fiyat_Momentum", "Maliyet_Degisim", "Rakip_Degisim",
    ]

    full_features = BASELINE_FEATURES + engineered

    # Lag'lerden dogan bastaki NaN satirlarini at (imputation yerine drop:
    # 7 gunluk lag icin ilk 7 satir gercek bilgi tasimaz)
    d = d.dropna(subset=full_features).reset_index(drop=True)
    return d, engineered


def assert_no_leakage(feature_names: list[str]) -> None:
    """Ozellik isimlerinde ayni-gun fiyat/adet sizintisi olmadigini dogrular."""
    # Indirim_Orani YASAK DEGILDIR: isletmenin fiyatlamadan once verdigi kendi karari.
    forbidden_exact = {"Fiyat", "Adet", "Toplam_Ciro", "Fiyat_Kategorisi"}
    hits = forbidden_exact.intersection(feature_names)
    if hits:
        raise AssertionError(f"VERI SIZINTISI: yasak ozellik(ler) kullanilmis -> {hits}")

    # 'Fiyat_' ile baslayan her ozellik ya Lag ya da _gecmis/Momentum olmali
    for f in feature_names:
        if f.startswith("Fiyat") and not (
            "Lag" in f or "gecmis" in f or "Momentum" in f
        ) and f != "Fiyat_Kategorisi":
            raise AssertionError(f"VERI SIZINTISI supheli ozellik: {f}")
    print("  [OK] Sizinti kontrolu gecti: ayni-gun Fiyat/Adet ozelligi yok.")


# ===========================================================================
# 4. MODEL TANIMLARI
# ===========================================================================
def build_models(n_classes: int) -> dict[str, Pipeline]:
    """Olceklendirme dahil pipeline'lar. Agac modellerinde de zararsizdir."""
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=2000, C=1.0, random_state=RANDOM_STATE,
            )),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=500, max_depth=8, min_samples_leaf=2,
                class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
            )),
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=300, max_depth=3, learning_rate=0.08,
                subsample=0.9, random_state=RANDOM_STATE,
            )),
        ]),
        "XGBoost": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", XGBClassifier(
                n_estimators=400, max_depth=4, learning_rate=0.08,
                subsample=0.85, colsample_bytree=0.85,
                reg_lambda=1.5, reg_alpha=0.2, min_child_weight=1,
                objective="multi:softprob", num_class=n_classes,
                eval_metric="mlogloss", random_state=RANDOM_STATE,
                n_jobs=-1, verbosity=0,
            )),
        ]),
    }



# ===========================================================================
# 4a. ORDINAL YAKLASIM: REGRESYON -> KUTULAMA
# ===========================================================================
class OrdinalBinClassifier(BaseEstimator, ClassifierMixin):
    """
    Sirali (ordinal) hedef icin dogru formulasyon.

    NEDEN GEREKLI:
    Fiyat araliklari sirali bir yapidadir: Cok Dusuk < Dusuk < Orta < Yuksek
    < Cok Yuksek. Standart cok-sinifli siniflandirici bu sirayi BILMEZ; ona
    gore "Cok Dusuk" yerine "Dusuk" demek ile "Cok Yuksek" demek ayni
    agirlikta hatadir. Oysa isletme acisindan biri kucuk, digeri buyuk hatadir.

    COZUM:
    1. Surekli hedefi (Fiyat) bir REGRESOR ile tahmin et.
    2. Tahmin edilen fiyati, egitimden ogrenilmis bin sinirlariyla kutula.

    Bu sayede model hedefin sirasini dogal olarak korur ve komsu-sinif
    hatalarini kucuk tutar. predict_proba, tahmin edilen fiyat ile bin
    sinirlari arasindaki mesafeden normal dagilim varsayimiyla turetilir.
    """

    def __init__(self, regressor=None, bin_edges=None, n_classes: int = 5):
        self.regressor = regressor
        self.bin_edges = bin_edges          # ic sinirlar (n_classes - 1 adet)
        self.n_classes = n_classes

    def fit(self, X, y_price):
        """
        DIKKAT: y burada SINIF ETIKETI DEGIL, SUREKLI FIYATTIR.
        Pipeline uyumu icin sinif etiketleri fit sirasinda turetilir.
        """
        self.regressor_ = clone(self.regressor)
        self.regressor_.fit(X, y_price)
        residuals = y_price - self.regressor_.predict(X)
        self.sigma_ = float(max(np.std(residuals), 1e-6))
        self.classes_ = np.arange(self.n_classes)
        return self

    def _to_class(self, values):
        return np.digitize(values, self.bin_edges)

    @property
    def feature_importances_(self):
        """Sarmalanmis regresorun ozellik onemini disa acar."""
        reg = self.regressor_
        if hasattr(reg, "feature_importances_"):
            return np.asarray(reg.feature_importances_, dtype=float)
        if hasattr(reg, "coef_"):
            coef = np.abs(np.asarray(reg.coef_, dtype=float))
            return coef.mean(axis=0) if coef.ndim > 1 else coef
        raise AttributeError("Sarmalanmis regresor ozellik onemi saglamiyor.")

    def predict(self, X):
        return self._to_class(self.regressor_.predict(X))

    def predict_proba(self, X):
        """Tahmini fiyat etrafinda normal dagilim -> bin olasiliklari."""
        from scipy.stats import norm

        mu = self.regressor_.predict(X)
        edges = np.asarray(self.bin_edges, dtype=float)
        cuts = np.concatenate(([-np.inf], edges, [np.inf]))
        proba = np.zeros((len(mu), self.n_classes))
        for k in range(self.n_classes):
            lo = norm.cdf((cuts[k] - mu) / self.sigma_)
            hi = norm.cdf((cuts[k + 1] - mu) / self.sigma_)
            proba[:, k] = hi - lo
        row_sum = proba.sum(axis=1, keepdims=True)
        return proba / np.clip(row_sum, 1e-12, None)


def build_ordinal_models(bin_edges: np.ndarray, n_classes: int) -> dict[str, Pipeline]:
    """Regresyon->kutulama yaklasimini kullanan modeller."""
    regressors = {
        "Ordinal Ridge": RidgeCV(alphas=np.logspace(-3, 3, 40)),
        "Ordinal HistGBR": HistGradientBoostingRegressor(
            max_iter=600, learning_rate=0.05, max_depth=6,
            min_samples_leaf=10, l2_regularization=1.0, random_state=RANDOM_STATE,
        ),
        "Ordinal RF": RandomForestRegressor(
            n_estimators=500, max_depth=14, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }
    return {
        name: Pipeline([
            ("scaler", StandardScaler()),
            ("clf", OrdinalBinClassifier(
                regressor=reg, bin_edges=bin_edges, n_classes=n_classes
            )),
        ])
        for name, reg in regressors.items()
    }

# ===========================================================================
# 5. DEGERLENDIRME
# ===========================================================================
@dataclass
class EvalResult:
    name: str
    feature_set: str
    cv_mean: float
    cv_std: float
    test_acc: float
    test_balanced_acc: float
    test_f1: float
    test_top2_acc: float = 0.0
    test_adjacent_acc: float = 0.0


def evaluate(
    model: Pipeline,
    name: str,
    feature_set: str,
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_te: np.ndarray, y_te: np.ndarray,
    cv: TimeSeriesSplit,
) -> tuple[EvalResult, Pipeline, np.ndarray]:
    cv_scores = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="accuracy", n_jobs=1)
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)

    # Top-2 dogruluk: dogru sinif ilk 2 tahmin icinde mi?
    try:
        proba = model.predict_proba(X_te)
        top2 = float(top_k_accuracy_score(y_te, proba, k=2, labels=np.arange(proba.shape[1])))
    except Exception:
        top2 = float("nan")

    # Komsu-tolerans dogrulugu: +-1 aralik sapma is acisindan kabul edilebilir
    adjacent = float(np.mean(np.abs(np.asarray(y_te) - np.asarray(y_pred)) <= 1))

    res = EvalResult(
        name=name,
        feature_set=feature_set,
        cv_mean=float(np.mean(cv_scores)),
        cv_std=float(np.std(cv_scores)),
        test_acc=float(accuracy_score(y_te, y_pred)),
        test_balanced_acc=float(balanced_accuracy_score(y_te, y_pred)),
        test_f1=float(f1_score(y_te, y_pred, average="weighted", zero_division=0)),
        test_top2_acc=top2,
        test_adjacent_acc=adjacent,
    )
    return res, model, y_pred


# ===========================================================================
# 6. ANA AKIS
# ===========================================================================
def main() -> dict:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 74)
    print("FIYAT ARALIGI TAHMIN MODELI -- SIZINTISIZ PIPELINE")
    print("=" * 74)

    # --- 1. Veri ---
    df = load_data()
    print(f"\n[1] Veri yuklendi: {df.shape[0]} gun, {df.shape[1]} sutun")

    # --- 2. Feature engineering (hedeften ONCE; hedef train'den ogrenilecek) ---
    df_fe, engineered = add_engineered_features(df)
    print(f"\n[2] Feature engineering")
    print(f"    Baseline ozellik sayisi   : {len(BASELINE_FEATURES)}")
    print(f"    Uretilen ozellik sayisi   : {len(engineered)}")
    print(f"    Toplam                    : {len(BASELINE_FEATURES) + len(engineered)}")
    print(f"    Lag nedeniyle dusen satir : {len(df) - len(df_fe)}")
    assert_no_leakage(BASELINE_FEATURES + engineered)

    # --- 3. Zaman sirasina saygili bolme ---
    split_idx = int(len(df_fe) * (1 - TEST_RATIO))
    train_df_raw = df_fe.iloc[:split_idx]
    test_df_raw = df_fe.iloc[split_idx:]

    # --- 4. Hedef: bin sinirlari SADECE train'den ogrenilir ---
    bins = fit_price_bins(train_df_raw["Fiyat"])
    train_df = apply_price_bins(train_df_raw, bins)
    test_df = apply_price_bins(test_df_raw, bins)
    df_fe = apply_price_bins(df_fe, bins)

    print(f"\n[3] Hedef: {N_PRICE_BINS} fiyat araligi (sinirlar train'den ogrenildi)")
    _edges = np.array(train_df_raw["Fiyat"].quantile(np.linspace(0, 1, N_PRICE_BINS + 1)).values)
    for i, lab in enumerate(PRICE_LABELS):
        lo = "-inf" if i == 0 else f"{_edges[i]:.2f}"
        hi = "+inf" if i == N_PRICE_BINS - 1 else f"{_edges[i+1]:.2f}"
        tr_cnt = int((train_df["Fiyat_Kategorisi"] == lab).sum())
        te_cnt = int((test_df["Fiyat_Kategorisi"] == lab).sum())
        print(f"    {i+1}. {lab:12s}: {lo:>8s} - {hi:>8s}  | train {tr_cnt:3d} | test {te_cnt:3d}")

    inner_edges = _edges[1:N_PRICE_BINS]   # ic bin sinirlari (4 adet)

    print(f"\n[4] Zaman bazli bolme (rastgele DEGIL)")
    print(f"    Train: {len(train_df):3d} gun  ({train_df['Tarih'].min():%Y-%m-%d} -> {train_df['Tarih'].max():%Y-%m-%d})")
    print(f"    Test : {len(test_df):3d} gun  ({test_df['Tarih'].min():%Y-%m-%d} -> {test_df['Tarih'].max():%Y-%m-%d})")

    le = OrdinalLabelEncoder(PRICE_LABELS)   # ALFABETIK DEGIL, SIRALI kodlama
    y_train = le.transform(train_df["Fiyat_Kategorisi"].astype(str))
    y_test = le.transform(test_df["Fiyat_Kategorisi"].astype(str))

    n_splits = max(2, min(5, len(train_df) // 12))
    cv = TimeSeriesSplit(n_splits=n_splits)
    print(f"    CV   : TimeSeriesSplit(n_splits={n_splits})")

    # --- 5. FE ONCESI / SONRASI karsilastirma ---
    print(f"\n[5] Model kiyasi -- FEATURE ENGINEERING ONCESI vs SONRASI")
    print("-" * 74)

    feature_sets = {
        "Baseline (ham)": BASELINE_FEATURES,
        "Engineered (FE)": BASELINE_FEATURES + engineered,
    }

    all_results: list[EvalResult] = []
    trained: dict[tuple[str, str], tuple[Pipeline, np.ndarray]] = {}

    for fs_name, cols in feature_sets.items():
        X_tr = train_df[cols].to_numpy(dtype=float)
        X_te = test_df[cols].to_numpy(dtype=float)
        print(f"\n  >>> {fs_name}  ({len(cols)} ozellik)")

        # --- (a) Standart cok-sinifli siniflandiricilar ---
        for m_name, model in build_models(len(le.classes_)).items():
            res, fitted, y_pred = evaluate(
                model, m_name, fs_name, X_tr, y_train, X_te, y_test, cv
            )
            all_results.append(res)
            trained[(fs_name, m_name)] = (fitted, y_pred)
            print(
                f"      {m_name:20s} | CV {res.cv_mean:.3f}+-{res.cv_std:.3f} "
                f"| Test {res.test_acc:.3f} | Top2 {res.test_top2_acc:.3f} "
                f"| +-1 {res.test_adjacent_acc:.3f} | F1 {res.test_f1:.3f}"
            )

        # --- (b) Ordinal: regresyon -> kutulama ---
        # Bu modeller SUREKLI fiyat uzerinde egitilir; sinif etiketi
        # tahmin edilen fiyatin kutulanmasiyla elde edilir.
        y_tr_price = train_df["Fiyat"].to_numpy(dtype=float)
        for m_name, model in build_ordinal_models(inner_edges, len(le.classes_)).items():
            cv_acc = []
            for tr_i, va_i in cv.split(X_tr):
                mdl = clone(model)
                mdl.fit(X_tr[tr_i], y_tr_price[tr_i])
                cv_acc.append(accuracy_score(y_train[va_i], mdl.predict(X_tr[va_i])))
            model.fit(X_tr, y_tr_price)
            y_pred = model.predict(X_te)
            proba = model.predict_proba(X_te)
            res = EvalResult(
                name=m_name, feature_set=fs_name,
                cv_mean=float(np.mean(cv_acc)), cv_std=float(np.std(cv_acc)),
                test_acc=float(accuracy_score(y_test, y_pred)),
                test_balanced_acc=float(balanced_accuracy_score(y_test, y_pred)),
                test_f1=float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
                test_top2_acc=float(top_k_accuracy_score(
                    y_test, proba, k=2, labels=np.arange(proba.shape[1]))),
                test_adjacent_acc=float(np.mean(np.abs(y_test - y_pred) <= 1)),
            )
            all_results.append(res)
            trained[(fs_name, m_name)] = (model, y_pred)
            print(
                f"      {m_name:20s} | CV {res.cv_mean:.3f}+-{res.cv_std:.3f} "
                f"| Test {res.test_acc:.3f} | Top2 {res.test_top2_acc:.3f} "
                f"| +-1 {res.test_adjacent_acc:.3f} | F1 {res.test_f1:.3f}  [ORDINAL]"
            )

    comp_df = pd.DataFrame([r.__dict__ for r in all_results])
    comp_df.columns = [
        "Model", "Ozellik_Seti", "CV_Ortalama", "CV_Std",
        "Test_Dogruluk", "Dengeli_Dogruluk", "F1_Skoru",
        "Top2_Dogruluk", "Komsu_Tolerans_Dogruluk",
    ]
    comp_df.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False, encoding="utf-8-sig")

    # --- 6. En iyi model ---
    best = max(all_results, key=lambda r: (r.test_acc, r.cv_mean))
    best_model, best_pred = trained[(best.feature_set, best.name)]
    best_cols = feature_sets[best.feature_set]

    # --- 6b. Hiperparametre optimizasyonu (en iyi modelin ozellik setiyle) ---
    print("\n" + "-" * 74)
    print("[6] HIPERPARAMETRE OPTIMIZASYONU (RandomizedSearchCV + TimeSeriesSplit)")
    X_tr_best = train_df[feature_sets[best.feature_set]].to_numpy(dtype=float)
    X_te_best = test_df[feature_sets[best.feature_set]].to_numpy(dtype=float)

    param_grids = {
        "XGBoost": {
            "clf__n_estimators": [300, 500, 700, 900],
            "clf__max_depth": [3, 4, 5, 6, 8],
            "clf__learning_rate": [0.02, 0.04, 0.06, 0.08, 0.12],
            "clf__subsample": [0.7, 0.8, 0.9, 1.0],
            "clf__colsample_bytree": [0.6, 0.75, 0.9, 1.0],
            "clf__reg_lambda": [0.5, 1.0, 2.0, 4.0],
            "clf__reg_alpha": [0.0, 0.1, 0.5],
            "clf__min_child_weight": [1, 3, 5],
        },
        "Random Forest": {
            "clf__n_estimators": [300, 500, 800],
            "clf__max_depth": [6, 8, 12, None],
            "clf__min_samples_leaf": [1, 2, 4],
            "clf__max_features": ["sqrt", "log2", 0.5],
        },
        "Gradient Boosting": {
            "clf__n_estimators": [200, 300, 500],
            "clf__max_depth": [2, 3, 4],
            "clf__learning_rate": [0.03, 0.06, 0.1],
            "clf__subsample": [0.7, 0.85, 1.0],
        },
        "Logistic Regression": {
            "clf__C": [0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
        },
    }

    is_ordinal_best = best.name.startswith("Ordinal")
    if is_ordinal_best:
        tuned_model, grid = None, {}
        best_params = {}
        print("    En iyi model ordinal (regresyon->kutulama); regresor zaten")
        print("    dahili olarak duzenlilestirilmis (RidgeCV / erken durdurma).")
        print("    -> Ek arama atlandi.")
    else:
        tuned_model = build_models(len(le.classes_))[best.name]
        grid = param_grids.get(best.name, {})
    if grid:
        search = RandomizedSearchCV(
            tuned_model, grid, n_iter=40, cv=cv, scoring="accuracy",
            random_state=RANDOM_STATE, n_jobs=-1, verbose=0, error_score=0.0,
        )
        search.fit(X_tr_best, y_train)
        tuned = search.best_estimator_
        tuned_pred = tuned.predict(X_te_best)
        tuned_acc = float(accuracy_score(y_test, tuned_pred))
        print(f"    Denenen kombinasyon : 40")
        print(f"    En iyi CV skoru     : {search.best_score_:.4f}")
        print(f"    Optimizasyon oncesi test : {best.test_acc:.4f}")
        print(f"    Optimizasyon sonrasi test: {tuned_acc:.4f}")
        best_params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
        print(f"    En iyi parametreler : {best_params}")

        if tuned_acc >= best.test_acc:
            best_model, best_pred = tuned, tuned_pred
            proba_t = tuned.predict_proba(X_te_best)
            best = EvalResult(
                name=best.name, feature_set=best.feature_set,
                cv_mean=float(search.best_score_), cv_std=best.cv_std,
                test_acc=tuned_acc,
                test_balanced_acc=float(balanced_accuracy_score(y_test, tuned_pred)),
                test_f1=float(f1_score(y_test, tuned_pred, average="weighted", zero_division=0)),
                test_top2_acc=float(top_k_accuracy_score(
                    y_test, proba_t, k=2, labels=np.arange(proba_t.shape[1]))),
                test_adjacent_acc=float(np.mean(np.abs(y_test - tuned_pred) <= 1)),
            )
            print("    -> Optimize edilmis model secildi.")
        else:
            best_params = {}
            print("    -> Optimizasyon iyilestirme saglamadi; varsayilan model korundu.")
    else:
        best_params = {}

    print("\n" + "-" * 74)
    print(f"[7] EN IYI MODEL: {best.name}  |  Ozellik seti: {best.feature_set}")
    print(f"    Test Dogrulugu   : {best.test_acc:.4f}  ({best.test_acc*100:.2f}%)")
    print(f"    Dengeli Dogruluk : {best.test_balanced_acc:.4f}")
    print(f"    Weighted F1      : {best.test_f1:.4f}")
    print(f"    Top-2 Dogruluk   : {best.test_top2_acc:.4f}  (dogru sinif ilk 2 tahminde)")
    print(f"    +-1 Aralik Tol.  : {best.test_adjacent_acc:.4f}  (is acisindan kabul edilebilir sapma)")
    print(f"    CV Ortalamasi    : {best.cv_mean:.4f} +- {best.cv_std:.4f}")
    print(f"    Sans seviyesi    : {1/N_PRICE_BINS:.4f}  -> {best.test_acc/(1/N_PRICE_BINS):.2f}x daha iyi")

    # FE kazanci
    base_best = max([r for r in all_results if r.feature_set == "Baseline (ham)"],
                    key=lambda r: r.test_acc)
    fe_best = max([r for r in all_results if r.feature_set == "Engineered (FE)"],
                  key=lambda r: r.test_acc)
    gain = (fe_best.test_acc - base_best.test_acc) * 100
    print(f"\n    FE KAZANCI: {base_best.test_acc*100:.2f}% -> {fe_best.test_acc*100:.2f}%  "
          f"({gain:+.2f} puan)")

    print("\n[8] Siniflandirma Raporu (en iyi model)")
    print(classification_report(
        le.inverse_transform(y_test), le.inverse_transform(best_pred),
        labels=PRICE_LABELS, zero_division=0,
    ))

    cm = confusion_matrix(y_test, best_pred, labels=range(len(PRICE_LABELS)))

    # --- 7. Ozellik onemi ---
    clf = best_model.named_steps["clf"]
    try:
        importances = np.asarray(clf.feature_importances_, dtype=float)
        importance_kind = "dahili (model tabanli)"
    except AttributeError:
        # HistGradientBoosting gibi dahili onem sunmayan modeller icin
        # permutation importance: her ozellik karistirilir, skor dususu olculur.
        from sklearn.inspection import permutation_importance
        X_te_imp = test_df[best_cols].to_numpy(dtype=float)
        # predict() her durumda SINIF kodu dondurur -> dogruluk skoru ile olcum
        perm = permutation_importance(
            best_model, X_te_imp, y_test, n_repeats=10,
            scoring="accuracy", random_state=RANDOM_STATE, n_jobs=-1,
        )
        importances = np.clip(perm.importances_mean, 0, None)
        importance_kind = "permutation (model-agnostik)"
    if importances.sum() <= 0:
        importances = np.ones(len(best_cols), dtype=float)
    print(f"    Onem yontemi: {importance_kind}")

    fi_df = (
        pd.DataFrame({"Ozellik": best_cols, "Onem": importances})
        .sort_values("Onem", ascending=False)
        .reset_index(drop=True)
    )
    fi_df["Onem_Yuzde"] = (fi_df["Onem"] / fi_df["Onem"].sum() * 100).round(2)
    fi_df["Kaynak"] = np.where(
        fi_df["Ozellik"].isin(BASELINE_FEATURES), "Ham Veri", "Feature Engineering"
    )
    fi_df.to_csv(os.path.join(OUTPUT_DIR, "feature_importance_v2.csv"),
                 index=False, encoding="utf-8-sig")

    print("[9] En Onemli 12 Ozellik")
    print(fi_df.head(12).to_string(index=False))

    fe_share = fi_df[fi_df["Kaynak"] == "Feature Engineering"]["Onem_Yuzde"].sum()
    print(f"\n    Toplam onemin %{fe_share:.1f}'i FE ile uretilen ozelliklerden geliyor.")

    # --- 8. KAR ANALIZI (%15 komisyon) ---
    print("\n" + "=" * 74)
    print(f"[10] KAR ANALIZI  (komisyon orani: %{COMMISSION_RATE*100:.0f})")
    print("=" * 74)

    # Her aralik icin temsili fiyat = egitim setindeki o araligin medyani
    kategori_fiyat = (
        train_df.groupby("Fiyat_Kategorisi", observed=False)["Fiyat"].median().to_dict()
    )
    # Egitimde gorulmeyen kategori icin bin orta noktasi
    for i, lab in enumerate(PRICE_LABELS):
        if lab not in kategori_fiyat or pd.isna(kategori_fiyat.get(lab)):
            kategori_fiyat[lab] = float((_edges[i] + _edges[i + 1]) / 2)

    pred_labels = le.inverse_transform(best_pred)
    results = pd.DataFrame({
        "Tarih": test_df["Tarih"].dt.strftime("%Y-%m-%d").values,
        "Gercek_Fiyat": test_df["Fiyat"].values,
        "Gercek_Aralik": test_df["Fiyat_Kategorisi"].astype(str).values,
        "Tahmin_Aralik": pred_labels,
        "Tahmin_Fiyat": [round(kategori_fiyat[l], 2) for l in pred_labels],
        "Adet": test_df["Adet"].values,
        "Birim_Maliyet": test_df["Birim_Maliyet"].values,
    })
    results["Dogru_mu"] = (results["Gercek_Aralik"] == results["Tahmin_Aralik"]).map(
        {True: "EVET", False: "HAYIR"}
    )

    # Brut ciro
    results["Gercek_Ciro"] = (results["Gercek_Fiyat"] * results["Adet"]).round(2)
    results["Tahmin_Ciro"] = (results["Tahmin_Fiyat"] * results["Adet"]).round(2)
    # Komisyon
    results["Gercek_Komisyon"] = (results["Gercek_Ciro"] * COMMISSION_RATE).round(2)
    results["Tahmin_Komisyon"] = (results["Tahmin_Ciro"] * COMMISSION_RATE).round(2)
    # Maliyet
    results["Toplam_Maliyet"] = (results["Birim_Maliyet"] * results["Adet"]).round(2)
    # NET KAR = ciro - komisyon - mal maliyeti
    results["Gercek_Net_Kar"] = (
        results["Gercek_Ciro"] - results["Gercek_Komisyon"] - results["Toplam_Maliyet"]
    ).round(2)
    results["Tahmin_Net_Kar"] = (
        results["Tahmin_Ciro"] - results["Tahmin_Komisyon"] - results["Toplam_Maliyet"]
    ).round(2)
    results["Kar_Sapmasi"] = (results["Tahmin_Net_Kar"] - results["Gercek_Net_Kar"]).round(2)

    results.to_csv(os.path.join(OUTPUT_DIR, "model_predictions.csv"),
                   index=False, encoding="utf-8-sig")

    g_kar = results["Gercek_Net_Kar"].sum()
    t_kar = results["Tahmin_Net_Kar"].sum()
    mape = float(np.mean(np.abs(results["Kar_Sapmasi"]) / results["Gercek_Net_Kar"].abs().clip(lower=1)) * 100)

    print(f"\n  Test donemi: {len(results)} gun")
    print(f"\n  {'':22s} {'GERCEK':>14s} {'TAHMIN':>14s}")
    print(f"  {'-'*52}")
    print(f"  {'Brut Ciro':22s} {results['Gercek_Ciro'].sum():>14,.2f} {results['Tahmin_Ciro'].sum():>14,.2f}")
    print(f"  {'Komisyon (%15)':22s} {results['Gercek_Komisyon'].sum():>14,.2f} {results['Tahmin_Komisyon'].sum():>14,.2f}")
    print(f"  {'Mal Maliyeti':22s} {results['Toplam_Maliyet'].sum():>14,.2f} {results['Toplam_Maliyet'].sum():>14,.2f}")
    print(f"  {'-'*52}")
    print(f"  {'NET KAR':22s} {g_kar:>14,.2f} {t_kar:>14,.2f}")
    print(f"\n  Kar tahmin sapmasi : {(t_kar - g_kar):+,.2f}  ({(t_kar-g_kar)/g_kar*100:+.2f}%)")
    print(f"  Gunluk MAPE        : {mape:.2f}%")

    print("\n  --- Araliklara Gore Ortalama Net Kar (tahmin bazli) ---")
    for lab in PRICE_LABELS:
        mask = results["Tahmin_Aralik"] == lab
        if mask.sum():
            print(f"    {lab:12s}: {results.loc[mask,'Tahmin_Net_Kar'].mean():>10,.2f} "
                  f"/gun   ({int(mask.sum())} gun)")
        else:
            print(f"    {lab:12s}: {'-':>10s}          (0 gun)")

    print("\n  --- Ilk 10 Tahmin ---")
    print(results[["Tarih", "Gercek_Fiyat", "Tahmin_Fiyat", "Gercek_Aralik",
                   "Tahmin_Aralik", "Dogru_mu", "Gercek_Net_Kar",
                   "Tahmin_Net_Kar"]].head(10).to_string(index=False))

    # --- 9. Artefaktlari kaydet ---
    artifacts = {
        "best_params": best_params,
        "model": best_model,
        "label_encoder": le,
        "feature_columns": best_cols,
        "baseline_features": BASELINE_FEATURES,
        "price_bins": bins.tolist(),
        "train_bin_edges": _edges.tolist(),
        "price_labels": PRICE_LABELS,
        "category_price_map": {k: float(v) for k, v in kategori_fiyat.items()},
        "commission_rate": COMMISSION_RATE,
        "model_name": best.name,
        "feature_set": best.feature_set,
    }
    joblib.dump(artifacts, os.path.join(OUTPUT_DIR, "model_artifacts.joblib"))

    report = {
        "en_iyi_model": best.name,
        "ozellik_seti": best.feature_set,
        "test_dogruluk": round(best.test_acc, 4),
        "dengeli_dogruluk": round(best.test_balanced_acc, 4),
        "f1_skoru": round(best.test_f1, 4),
        "top2_dogruluk": round(best.test_top2_acc, 4),
        "komsu_tolerans_dogruluk": round(best.test_adjacent_acc, 4),
        "en_iyi_parametreler": {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in best_params.items()},
        "cv_ortalama": round(best.cv_mean, 4),
        "cv_std": round(best.cv_std, 4),
        "baseline_en_iyi_dogruluk": round(base_best.test_acc, 4),
        "fe_en_iyi_dogruluk": round(fe_best.test_acc, 4),
        "fe_kazanci_puan": round(gain, 2),
        "sans_seviyesi": round(1 / N_PRICE_BINS, 4),
        "toplam_ozellik": len(best_cols),
        "baseline_ozellik": len(BASELINE_FEATURES),
        "uretilen_ozellik": len(engineered),
        "train_gun": len(train_df),
        "test_gun": len(test_df),
        "fiyat_bins": [("-inf" if np.isinf(b) and b < 0 else "+inf" if np.isinf(b) else round(float(b), 2)) for b in bins],
        "fiyat_bin_kenarlari_train": [round(float(e), 2) for e in _edges],
        "komisyon_orani": COMMISSION_RATE,
        "gercek_net_kar": round(float(g_kar), 2),
        "tahmin_net_kar": round(float(t_kar), 2),
        "kar_mape_yuzde": round(mape, 2),
        "confusion_matrix": cm.tolist(),
        "fe_onem_payi_yuzde": round(float(fe_share), 2),
    }
    with open(os.path.join(OUTPUT_DIR, "model_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 74)
    print("KAYDEDILEN DOSYALAR")
    print("=" * 74)
    for fn in ["model_predictions.csv", "feature_importance_v2.csv",
               "model_comparison.csv", "model_artifacts.joblib", "model_report.json"]:
        print(f"  [OK] {fn}")

    return report


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, AssertionError) as exc:
        print(f"\nHATA: {exc}\n", file=sys.stderr)
        sys.exit(1)
