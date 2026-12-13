#!/usr/bin/env python3
"""
01_data_generator.py
====================
Nedensel (causal) yapiya sahip 90 gunluk satis verisi ureticisi.

ONCEKI VERSIYONDAN FARKI:
-------------------------
Ilk generator'da fiyat = sabit + gurultu idi. Hicbir degiskene bagli olmadigi
icin ogrenilebilir sinyal yoktu; hicbir model %20'nin (5 sinif -> sans seviyesi)
uzerine cikamazdi.

Bu versiyonda fiyat, gozlemlenebilir surucülerden hesaplanir:

    fiyat = birim_maliyet * (1 + marj)
          + rakip_fiyat_etkisi
          + sezonsallik
          - kampanya_indirimi
          + stok_baskisi
          + gurultu

Adet ise fiyata talep esnekligi (price elasticity) ile tepki verir:

    adet = taban_talep * (fiyat / referans_fiyat) ^ esneklik * mevsim * pazarlama

Bu sayede model, fiyati ONCEDEN BILINEN degiskenlerden tahmin edebilir
(maliyet, rakip fiyati, kampanya takvimi, stok) -- yani veri sizintisi
olmadan gercek bir tahmin problemi olusur.

Cikti: output/sales_data_v2.csv
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

# Cikti dizini: SALES_OUTPUT_DIR ortam degiskeni ile degistirilebilir.
#   Linux/macOS : export SALES_OUTPUT_DIR="./cikti"
#   Windows     : set SALES_OUTPUT_DIR=.\cikti
OUTPUT_DIR = os.environ.get("SALES_OUTPUT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "output"))
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "sales_data_v2.csv")


# ---------------------------------------------------------------------------
# Konfigurasyon
# ---------------------------------------------------------------------------
@dataclass
class SimConfig:
    """Simulasyon parametreleri. Hepsi tek yerden ayarlanabilir."""

    start_date: datetime = datetime(2024, 1, 1)
    days: int = 730          # ~2 yil egitim gecmisi
    seed: int = 42

    # --- Maliyet tarafi ---
    base_unit_cost: float = 62.0          # baslangic birim maliyeti (TL/USD)
    cost_drift_per_day: float = 0.004      # enflasyon benzeri gunluk artis
    cost_noise_std: float = 1.2           # tedarikci dalgalanmasi

    # --- Fiyatlama politikasi ---
    target_margin: float = 0.42           # maliyet uzerine hedef marj
    competitor_weight: float = 0.30       # rakip fiyatina duyarlilik
    season_amplitude: float = 9.0         # sezonsal fiyat salinimi
    season_period_days: float = 30.0      # aylik dongu
    stock_pressure_coef: float = 14.0     # dusuk stok -> fiyat artisi
    price_noise_std: float = 0.60         # aciklanamayan fiyat gurultusu
    # NOT: Kural bazli fiyatlamada aciklanamayan sapma kucuktur. Bu deger
    # modelin ulasabilecegi TAVAN dogrulugu belirler: bin genisligi / bu deger
    # orani ~4'un uzerinde olmalidir ki yuksek dogruluk fiziksel olarak mumkun olsun.
    min_price: float = 45.0

    # --- Kampanya ---
    promo_probability: float = 0.18       # bir gunun kampanyali olma olasiligi
    promo_discount_min: float = 0.08
    promo_discount_max: float = 0.22

    # --- Talep tarafi ---
    base_demand: float = 28.0
    price_elasticity: float = -1.45       # negatif: fiyat artarsa adet duser
    weekend_demand_mult: float = 0.72
    payday_demand_mult: float = 1.25      # ayin 1'i ve 15'i civari
    demand_trend: float = 0.0002          # gunluk organik buyume
    demand_noise_std: float = 2.6
    min_quantity: int = 1

    # --- Pazarlama & stok ---
    marketing_base: float = 500.0
    marketing_noise_std: float = 160.0
    marketing_effect: float = 0.00035     # harcamanin talebe carpan etkisi
    initial_stock: int = 900
    restock_amount: int = 260
    restock_every_days: int = 10

    # --- Rakip ---
    competitor_base_price: float = 96.0
    competitor_noise_std: float = 4.0
    competitor_trend: float = 0.004

    # Belirli tatil / kampanya gunleri (indeks bazli)
    holiday_days: tuple[int, ...] = field(
        default_factory=lambda: tuple(
            d for base in range(0, 730, 90) for d in (base + 13, base + 14, base + 43)
        )
    )
    holiday_demand_mult: float = 1.35


# ---------------------------------------------------------------------------
# Uretici
# ---------------------------------------------------------------------------
class SalesDataGenerator:
    """Nedensel yapili sentetik satis verisi uretir."""

    def __init__(self, config: SimConfig | None = None) -> None:
        self.cfg = config or SimConfig()
        self._validate_config()
        self.rng = np.random.default_rng(self.cfg.seed)

    def _validate_config(self) -> None:
        c = self.cfg
        if c.days < 30:
            raise ValueError("days en az 30 olmali (lag/rolling ozellikleri icin).")
        if not (0.0 <= c.promo_probability <= 1.0):
            raise ValueError("promo_probability 0-1 arasinda olmali.")
        if c.price_elasticity >= 0:
            raise ValueError("price_elasticity negatif olmali (talep yasasi).")
        if c.min_price <= 0 or c.base_unit_cost <= 0:
            raise ValueError("Fiyat ve maliyet pozitif olmali.")
        if c.target_margin <= 0:
            raise ValueError("target_margin pozitif olmali.")

    # -- yardimci bilesenler -------------------------------------------------
    def _unit_cost(self, day_idx: int) -> float:
        c = self.cfg
        drift = c.base_unit_cost + c.cost_drift_per_day * day_idx
        return float(max(1.0, drift + self.rng.normal(0, c.cost_noise_std)))

    def _competitor_price(self, day_idx: int) -> float:
        c = self.cfg
        val = (
            c.competitor_base_price
            + c.competitor_trend * day_idx
            + self.rng.normal(0, c.competitor_noise_std)
        )
        return float(max(c.min_price, val))

    def _seasonality(self, day_idx: int) -> float:
        c = self.cfg
        aylik = c.season_amplitude * np.sin(2 * np.pi * day_idx / c.season_period_days)
        yillik = 0.55 * c.season_amplitude * np.sin(2 * np.pi * day_idx / 365.0)
        return float(aylik + yillik)

    # -- ana dongu -----------------------------------------------------------
    def generate(self) -> pd.DataFrame:
        c = self.cfg
        rows: list[dict] = []

        stock = c.initial_stock
        ref_price = c.base_unit_cost * (1 + c.target_margin)  # esneklik referansi

        for i in range(c.days):
            date = c.start_date + timedelta(days=i)
            dow = date.weekday()                 # 0=Pazartesi .. 6=Pazar
            is_weekend = dow >= 5
            is_holiday = i in c.holiday_days

            # 1) Periyodik stok yenileme
            if i > 0 and i % c.restock_every_days == 0:
                stock += c.restock_amount

            # 2) Surucüler
            unit_cost = self._unit_cost(i)
            comp_price = self._competitor_price(i)
            season = self._seasonality(i)

            # KARAR ANINDAKI stok (gun basi, satistan once) -- tum kararlarin girdisi
            stok_baslangic = int(stock)
            stock_ratio = float(np.clip(stock / max(1, c.initial_stock), 0.0, 1.5))
            stock_pressure = c.stock_pressure_coef * (1.0 - min(stock_ratio, 1.0))

            # Kampanya karari: stok fazlasi ve tatil kampanyayi tetikler
            promo_egilimi = c.promo_probability + 0.35 * max(0.0, stock_ratio - 0.55)
            is_promo = bool(is_holiday or self.rng.random() < promo_egilimi)

            # INDIRIM DERINLIGI KURAL BAZLIDIR (rastgele degil):
            #   - stok ne kadar fazlaysa indirim o kadar derin
            #   - tatilde ek indirim
            #   - hafta sonu hafif ek indirim
            # Boylece model, gozlemlenebilir surucülerden indirimi ogrenebilir.
            if is_promo:
                derinlik = (
                    c.promo_discount_min
                    + (c.promo_discount_max - c.promo_discount_min)
                    * float(np.clip(stock_ratio, 0.0, 1.0))
                )
                if is_holiday:
                    derinlik += 0.03
                if is_weekend:
                    derinlik += 0.015
                derinlik += self.rng.normal(0, 0.006)   # kucuk uygulama sapmasi
                discount = float(np.clip(derinlik, 0.0, 0.30))
            else:
                discount = 0.0

            marketing = float(
                max(0.0, c.marketing_base + self.rng.normal(0, c.marketing_noise_std))
            )
            if is_promo:
                marketing *= 1.6  # kampanya gunlerinde reklam artar

            # 3) FIYAT -- surucülerin deterministik fonksiyonu + gurultu
            cost_plus = unit_cost * (1 + c.target_margin)
            competitor_pull = c.competitor_weight * (comp_price - cost_plus)

            price = (
                cost_plus
                + competitor_pull
                + season
                + stock_pressure
                + self.rng.normal(0, c.price_noise_std)
            )
            price *= (1.0 - discount)
            price = float(max(c.min_price, round(price, 2)))

            # 4) ADET -- fiyata esneklikle tepki veren talep
            elasticity_term = (price / ref_price) ** c.price_elasticity
            trend_term = 1.0 + c.demand_trend * i
            dow_term = c.weekend_demand_mult if is_weekend else 1.0
            payday_term = c.payday_demand_mult if date.day in (1, 2, 15, 16) else 1.0
            holiday_term = c.holiday_demand_mult if is_holiday else 1.0
            marketing_term = 1.0 + c.marketing_effect * marketing

            demand = (
                c.base_demand
                * elasticity_term
                * trend_term
                * dow_term
                * payday_term
                * holiday_term
                * marketing_term
                + self.rng.normal(0, c.demand_noise_std)
            )

            quantity = int(max(c.min_quantity, round(demand)))
            quantity = min(quantity, max(c.min_quantity, stock))  # stoktan fazla satilamaz
            stock = max(0, stock - quantity)

            rows.append(
                {
                    "Tarih": date.strftime("%Y-%m-%d"),
                    "Fiyat": price,
                    "Adet": quantity,
                    "Birim_Maliyet": round(unit_cost, 2),
                    "Rakip_Fiyat": round(comp_price, 2),
                    "Kampanya": int(is_promo),
                    "Indirim_Orani": round(discount, 4),
                    "Pazarlama_Harcamasi": round(marketing, 2),
                    "Stok_Baslangic": stok_baslangic,
                    "Stok_Seviyesi": int(stock),
                    "Tatil": int(is_holiday),
                    "Toplam_Ciro": round(price * quantity, 2),
                }
            )

        df = pd.DataFrame(rows)
        self._sanity_check(df)
        return df

    @staticmethod
    def _sanity_check(df: pd.DataFrame) -> None:
        """Uretim sonrasi temel dogruluk kontrolleri."""
        assert not df.isnull().any().any(), "Uretilen veride NaN var."
        assert (df["Fiyat"] > 0).all(), "Negatif/sifir fiyat tespit edildi."
        assert (df["Adet"] >= 1).all(), "Gecersiz adet tespit edildi."
        assert (df["Stok_Seviyesi"] >= 0).all(), "Negatif stok tespit edildi."
        assert df["Tarih"].is_unique, "Tekrarlanan tarih var."


def main() -> pd.DataFrame:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    gen = SalesDataGenerator()
    df = gen.generate()
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    print("=" * 72)
    print("NEDENSEL SATIS VERISI URETILDI (v2)")
    print("=" * 72)
    print(f"Dosya : {OUTPUT_CSV}")
    print(f"Boyut : {df.shape[0]} satir x {df.shape[1]} sutun")
    print(f"Tarih : {df['Tarih'].iloc[0]} -> {df['Tarih'].iloc[-1]}")
    print("\n--- Ozet Istatistikler ---")
    print(df[["Fiyat", "Adet", "Birim_Maliyet", "Rakip_Fiyat", "Toplam_Ciro"]].describe().round(2))

    # Fiyat ile surucüler arasindaki korelasyon -> sinyalin varligini kanitlar
    print("\n--- Fiyat ile Surucüler Arasi Korelasyon (sinyal kaniti) ---")
    corr = df[
        ["Fiyat", "Birim_Maliyet", "Rakip_Fiyat", "Kampanya", "Stok_Seviyesi", "Adet"]
    ].corr()["Fiyat"].drop("Fiyat").sort_values(key=abs, ascending=False)
    for name, val in corr.items():
        print(f"  {name:22s}: {val:+.3f}")

    print(f"\nKampanyali gun sayisi : {int(df['Kampanya'].sum())}")
    print(f"Toplam ciro           : {df['Toplam_Ciro'].sum():,.2f}")
    print("\n--- Ilk 5 Satir ---")
    print(df.head().to_string(index=False))
    print("=" * 72)
    return df


if __name__ == "__main__":
    main()
