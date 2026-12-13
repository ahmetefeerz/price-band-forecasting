#!/usr/bin/env python3
"""
03_excel_template.py
====================
Kullanicinin KENDI satis verisini girecegi Excel sablonu uretir.

Sablon, 02_model_pipeline.py'nin bekledigi sema ile birebir uyumludur:
sablonu doldurup CSV'ye aktardiginizda model dogrudan calisir.

Sayfalar:
  1. Veri Girisi   -> doldurulacak ana tablo (sari hucreler)
  2. Aciklamalar   -> her sutunun ne oldugu, zorunlulugu, birimi
  3. Ayarlar       -> komisyon orani, marj, hedef aralik sayisi
  4. Ozet          -> girilen veriden otomatik hesaplanan kontrol paneli

Cikti: output/satis_veri_sablonu.xlsx
"""

from __future__ import annotations

import os
from datetime import date, timedelta

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

# Cikti dizini: SALES_OUTPUT_DIR ortam degiskeni ile degistirilebilir.
#   Linux/macOS : export SALES_OUTPUT_DIR="./cikti"
#   Windows     : set SALES_OUTPUT_DIR=.\cikti
OUTPUT_DIR = os.environ.get("SALES_OUTPUT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "output"))
OUTPUT_XLSX = os.path.join(OUTPUT_DIR, "satis_veri_sablonu.xlsx")

N_ROWS = 400          # doldurulabilir satir sayisi
FONT = "Arial"

# --- Renk paleti (finansal model konvansiyonu) ---
C_HEADER = "1F3864"       # koyu lacivert
C_INPUT = "FFF2CC"        # sari - KULLANICI DOLDURACAK
C_CALC = "E2EFDA"         # yesil - otomatik hesaplanir
C_OPTIONAL = "FCE4D6"     # turuncu - istege bagli
C_BORDER = "BFBFBF"

thin = Side(style="thin", color=C_BORDER)
BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)

# ---------------------------------------------------------------------------
# Sutun semasi: (baslik, genislik, zorunlu?, tip, aciklama, ornek)
# ---------------------------------------------------------------------------
COLUMNS = [
    ("Tarih", 13, True, "date",
     "Satis gunu. Her satir bir gun olmali, bosluk birakilmamali.", "2024-01-01"),
    ("Fiyat", 12, True, "decimal",
     "O gun uygulanan NIHAI satis fiyati (indirim uygulanmis hali). Modelin hedef degiskeni.", 89.90),
    ("Adet", 10, True, "whole",
     "O gun satilan birim sayisi. Ozellik OLARAK KULLANILMAZ (fiyat karari satistan once verilir), "
     "sadece kar hesabi ve gecikmeli ozellikler icin gerekir.", 42),
    ("Birim_Maliyet", 14, True, "decimal",
     "Urunun size birim maliyeti (alis + lojistik). Fiyatin en temel surucüsu.", 62.40),
    ("Rakip_Fiyat", 13, True, "decimal",
     "Ayni gun ana rakibin fiyati. Bilinmiyorsa pazar ortalamasi girin.", 95.00),
    ("Kampanya", 11, True, "list",
     "O gun kampanya var mi? 1 = evet, 0 = hayir.", 1),
    ("Indirim_Orani", 14, True, "decimal",
     "PLANLANAN indirim orani (0.15 = %15). Kampanya yoksa 0. "
     "DIKKAT: Bu, fiyati belirlemeden ONCE bildiginiz kendi kararinizdir. "
     "Eger sizde bu bilgi ancak satis sonrasi olusuyorsa bu sutunu bos birakin ve "
     "modelden cikarin.", 0.12),
    ("Pazarlama_Harcamasi", 20, False, "decimal",
     "O gune ait reklam/pazarlama harcamasi. Bilinmiyorsa 0 girin.", 750.00),
    ("Stok_Baslangic", 15, True, "whole",
     "GUN BASINDAKI stok (satis dusulmeden once). Fiyat karari bu stoga bakarak verilir. "
     "Gun sonu stogu DEGIL.", 640),
    ("Tatil", 9, False, "list",
     "Ozel gun / resmi tatil mi? 1 = evet, 0 = hayir.", 0),
]

REQUIRED_IDX = [i for i, c in enumerate(COLUMNS) if c[2]]


def style_header(ws, row: int, n_cols: int) -> None:
    for c in range(1, n_cols + 1):
        cell = ws.cell(row=row, column=c)
        cell.font = Font(name=FONT, bold=True, color="FFFFFF", size=10)
        cell.fill = PatternFill("solid", fgColor=C_HEADER)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER
    ws.row_dimensions[row].height = 30


def build_data_sheet(wb: Workbook) -> None:
    ws = wb.create_sheet("Veri Girisi", 0)
    ws.sheet_properties.tabColor = "1F3864"

    # --- Baslik blogu ---
    ws["A1"] = "SATIS VERISI GIRIS SABLONU"
    ws["A1"].font = Font(name=FONT, bold=True, size=15, color=C_HEADER)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(COLUMNS))

    ws["A2"] = ("SARI hucreleri doldurun. 5. satir ORNEKTIR - kendi verinizi girmeden once silin. "
                "Veriler 6. satirdan itibaren, tarih sirasina gore ve GUNLUK BOSLUKSUZ olmalidir.")
    ws["A2"].font = Font(name=FONT, size=9, italic=True, color="833C00")
    ws["A2"].alignment = Alignment(wrap_text=True, vertical="top")
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=len(COLUMNS))
    ws.row_dimensions[2].height = 28

    ws["A3"] = ("Model icin ONERILEN minimum: 365 gun (5 fiyat araligi x yeterli ornek). "
                "MUTLAK minimum: 120 gun. Daha azinda sonuclar guvenilir olmaz.")
    ws["A3"].font = Font(name=FONT, size=9, italic=True, color="C00000")
    ws.merge_cells(start_row=3, start_column=1, end_row=3, end_column=len(COLUMNS))

    # --- Sutun basliklari (satir 4) ---
    hdr = 4
    for j, (name, width, req, _t, desc, _ex) in enumerate(COLUMNS, start=1):
        cell = ws.cell(row=hdr, column=j, value=name + ("" if req else "  (ops.)"))
        cell.comment = Comment(desc, "Sablon")
        ws.column_dimensions[get_column_letter(j)].width = width
    style_header(ws, hdr, len(COLUMNS))

    # --- Ornek satir (satir 5) ---
    ex_row = 5
    for j, (_n, _w, _r, _t, _d, example) in enumerate(COLUMNS, start=1):
        cell = ws.cell(row=ex_row, column=j, value=example)
        cell.font = Font(name=FONT, size=10, italic=True, color="808080")
        cell.fill = PatternFill("solid", fgColor="F2F2F2")
        cell.border = BORDER
    ws.cell(row=ex_row, column=1).number_format = "yyyy-mm-dd"
    ws.cell(row=ex_row, column=2).number_format = "#,##0.00"
    ws.cell(row=ex_row, column=7).number_format = "0.0%"

    # --- Bos giris satirlari ---
    first, last = ex_row + 1, ex_row + N_ROWS
    for r in range(first, last + 1):
        for j, (_n, _w, req, _t, _d, _e) in enumerate(COLUMNS, start=1):
            cell = ws.cell(row=r, column=j)
            cell.fill = PatternFill("solid", fgColor=C_INPUT if req else C_OPTIONAL)
            cell.border = BORDER
            cell.font = Font(name=FONT, size=10)
        ws.cell(row=r, column=1).number_format = "yyyy-mm-dd"
        for col in (2, 4, 5, 8):
            ws.cell(row=r, column=col).number_format = "#,##0.00"
        ws.cell(row=r, column=7).number_format = "0.0%"
        for col in (3, 9):
            ws.cell(row=r, column=col).number_format = "#,##0"

    # --- Veri dogrulama kurallari ---
    def add_dv(dv: DataValidation, col_idx: int) -> None:
        letter = get_column_letter(col_idx)
        ws.add_data_validation(dv)
        dv.add(f"{letter}{first}:{letter}{last}")

    dv_pos = DataValidation(
        type="decimal", operator="greaterThan", formula1="0", allow_blank=True,
        error="Deger 0'dan buyuk olmali.", errorTitle="Gecersiz deger",
    )
    add_dv(dv_pos, 2)   # Fiyat

    dv_cost = DataValidation(
        type="decimal", operator="greaterThan", formula1="0", allow_blank=True,
        error="Birim maliyet 0'dan buyuk olmali.", errorTitle="Gecersiz maliyet",
    )
    add_dv(dv_cost, 4)

    dv_comp = DataValidation(
        type="decimal", operator="greaterThan", formula1="0", allow_blank=True,
        error="Rakip fiyati 0'dan buyuk olmali.", errorTitle="Gecersiz fiyat",
    )
    add_dv(dv_comp, 5)

    dv_qty = DataValidation(
        type="whole", operator="greaterThanOrEqual", formula1="0", allow_blank=True,
        error="Adet negatif olamaz.", errorTitle="Gecersiz adet",
    )
    add_dv(dv_qty, 3)

    dv_stock = DataValidation(
        type="whole", operator="greaterThanOrEqual", formula1="0", allow_blank=True,
        error="Stok negatif olamaz.", errorTitle="Gecersiz stok",
    )
    add_dv(dv_stock, 9)

    dv_disc = DataValidation(
        type="decimal", operator="between", formula1="0", formula2="0.9", allow_blank=True,
        error="Indirim orani 0 ile 0.9 arasinda olmali (0.15 = %15).",
        errorTitle="Gecersiz indirim",
    )
    add_dv(dv_disc, 7)

    dv_mkt = DataValidation(
        type="decimal", operator="greaterThanOrEqual", formula1="0", allow_blank=True,
        error="Harcama negatif olamaz.", errorTitle="Gecersiz harcama",
    )
    add_dv(dv_mkt, 8)

    for idx in (6, 10):   # Kampanya, Tatil
        dv_bin = DataValidation(
            type="list", formula1='"0,1"', allow_blank=True,
            error="Sadece 0 veya 1 girilebilir.", errorTitle="Gecersiz secim",
        )
        add_dv(dv_bin, idx)

    # --- Kosullu bicimlendirme: fiyat maliyetin altindaysa kirmizi uyari ---
    ws.conditional_formatting.add(
        f"B{first}:B{last}",
        CellIsRule(
            operator="lessThan", formula=[f"$D{first}"],
            fill=PatternFill("solid", bgColor="FFC7CE"),
            font=Font(color="9C0006", bold=True),
        ),
    )
    # Indirim %50 uzerindeyse dikkat
    ws.conditional_formatting.add(
        f"G{first}:G{last}",
        CellIsRule(
            operator="greaterThan", formula=["0.5"],
            fill=PatternFill("solid", bgColor="FFEB9C"),
            font=Font(color="9C6500"),
        ),
    )

    ws.freeze_panes = f"A{first}"


def build_notes_sheet(wb: Workbook) -> None:
    ws = wb.create_sheet("Aciklamalar")
    ws.sheet_properties.tabColor = "548235"

    ws["A1"] = "SUTUN ACIKLAMALARI VE DOLDURMA REHBERI"
    ws["A1"].font = Font(name=FONT, bold=True, size=14, color=C_HEADER)
    ws.merge_cells("A1:E1")

    headers = ["Sutun", "Zorunlu", "Tip", "Birim / Format", "Aciklama"]
    for j, h in enumerate(headers, start=1):
        ws.cell(row=3, column=j, value=h)
    style_header(ws, 3, len(headers))

    tip_map = {
        "date": "Tarih", "decimal": "Ondalikli sayi",
        "whole": "Tam sayi", "list": "0 veya 1",
    }
    fmt_map = {
        "Tarih": "YYYY-AA-GG", "Fiyat": "Para birimi", "Adet": "Adet",
        "Birim_Maliyet": "Para birimi", "Rakip_Fiyat": "Para birimi",
        "Kampanya": "0 / 1", "Indirim_Orani": "Oran (0.15 = %15)",
        "Pazarlama_Harcamasi": "Para birimi", "Stok_Baslangic": "Adet", "Tatil": "0 / 1",
    }

    for i, (name, _w, req, typ, desc, _ex) in enumerate(COLUMNS):
        r = 4 + i
        vals = [name, "EVET" if req else "Hayir", tip_map[typ], fmt_map[name], desc]
        for j, v in enumerate(vals, start=1):
            cell = ws.cell(row=r, column=j, value=v)
            cell.font = Font(name=FONT, size=10, bold=(j == 1))
            cell.border = BORDER
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if j == 2:
                cell.font = Font(name=FONT, size=10, bold=True,
                                 color="C00000" if req else "808080")
                cell.alignment = Alignment(horizontal="center")
        ws.row_dimensions[r].height = 42

    for col, w in zip("ABCDE", [22, 10, 16, 20, 95]):
        ws.column_dimensions[col].width = w

    # --- Onemli notlar ---
    start = 4 + len(COLUMNS) + 2
    ws.cell(row=start, column=1, value="ONEMLI NOTLAR").font = Font(
        name=FONT, bold=True, size=12, color="C00000")

    notes = [
        ("1. Veri sizintisi", 
         "Model, fiyati TAHMIN ETMEYE calisir. Bu yuzden ayni gunun fiyatindan turetilen hicbir "
         "bilgi girdi olamaz. Adet sutunu da ozellik degildir: fiyat karari satis gerceklesmeden "
         "once verilir. Adet yalnizca kar hesabinda ve GECMIS gunlerin ozelliklerinde kullanilir."),
        ("2. Stok_Baslangic",
         "Gun BASINDAKI stok girilmelidir (o gunun satisi dusulmeden once). Cogu ERP raporu gun "
         "SONU stogu verir; oyleyse: Gun Basi = Gun Sonu + O Gunun Satisi."),
        ("3. Indirim_Orani",
         "Yalnizca fiyati belirlemeden once biliyorsaniz doldurun. Kampanyayi onceden planliyorsaniz "
         "(ornegin 'hafta sonu %15') bu mesrudur. Eger indirim gecmise donuk hesaplanan bir sayiysa "
         "sutunu bos birakin - aksi halde model yaniltici derecede iyi gorunur."),
        ("4. Bosluksuz gunluk seri",
         "Gecikmeli (lag) ve hareketli ortalama ozellikleri gunlerin ardisik olmasini gerektirir. "
         "Satis olmayan gunler icin Adet=0 girin, satiri atlamayin."),
        ("5. Minimum veri miktari",
         "5 fiyat araligi icin sinif basina en az ~40 ornek gerekir. Bu da yaklasik 200 gun demektir. "
         "Daha az veriyle calisacaksaniz aralik sayisini 3'e dusurun (model dosyasindaki "
         "N_PRICE_BINS ayari)."),
        ("6. Kendi verinize gecis",
         "Bu sablonu CSV olarak kaydedin (UTF-8), sonra 02_model_pipeline.py icindeki INPUT_CSV "
         "degiskenini o dosyaya yonlendirin. Sema birebir uyumludur."),
        ("7. Beklenen dogruluk",
         "Gercek is verisi, sentetik veriden daha gurultuludur. Kural bazli fiyatlama yapiyorsaniz "
         "%80+ beklenebilir; fiyatlar pazarlik veya sezgiyle belirleniyorsa %40-60 daha gercekcidir. "
         "Modelin sans seviyesi %20'dir - kiyaslamayi ona gore yapin."),
    ]
    r = start + 1
    for title, body in notes:
        ws.cell(row=r, column=1, value=title).font = Font(name=FONT, bold=True, size=10)
        c = ws.cell(row=r, column=2, value=body)
        c.font = Font(name=FONT, size=10)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=5)
        ws.row_dimensions[r].height = 46
        r += 1


def build_settings_sheet(wb: Workbook) -> None:
    ws = wb.create_sheet("Ayarlar")
    ws.sheet_properties.tabColor = "BF8F00"

    ws["A1"] = "MODEL VE IS AYARLARI"
    ws["A1"].font = Font(name=FONT, bold=True, size=14, color=C_HEADER)
    ws.merge_cells("A1:C1")

    for j, h in enumerate(["Ayar", "Deger", "Aciklama"], start=1):
        ws.cell(row=3, column=j, value=h)
    style_header(ws, 3, 3)

    settings = [
        ("Komisyon Orani", 0.15, "0.0%",
         "Platform/aracinin satis fiyati uzerinden aldigi komisyon. Net kar hesabinda kullanilir."),
        ("Fiyat Araligi Sayisi", 5, "0",
         "Kac fiyat kategorisi olusturulacak. Veriniz 200 gunden azsa 3 yapin."),
        ("Test Orani", 0.20, "0.0%",
         "Son yuzde kaci test icin ayrilacak. Zaman sirasi korunur, rastgele bolme yapilmaz."),
        ("Hedef Marj", 0.42, "0.0%",
         "Maliyet uzerine hedeflenen marj. Kural bazli fiyat ozelliginde referans olarak kullanilir."),
        ("Rakip Duyarliligi", 0.30, "0.00",
         "Fiyatinizi rakibe ne kadar yaklastirdiginiz (0 = hic, 1 = tamamen)."),
    ]
    for i, (name, val, fmt, desc) in enumerate(settings):
        r = 4 + i
        ws.cell(row=r, column=1, value=name).font = Font(name=FONT, bold=True, size=10)
        v = ws.cell(row=r, column=2, value=val)
        v.font = Font(name=FONT, size=10, color="0000FF", bold=True)   # mavi = girdi
        v.fill = PatternFill("solid", fgColor=C_INPUT)
        v.number_format = fmt
        v.alignment = Alignment(horizontal="center")
        d = ws.cell(row=r, column=3, value=desc)
        d.font = Font(name=FONT, size=10)
        d.alignment = Alignment(wrap_text=True, vertical="top")
        for j in range(1, 4):
            ws.cell(row=r, column=j).border = BORDER
        ws.row_dimensions[r].height = 32

    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 14
    ws.column_dimensions["C"].width = 88

    ws["A11"] = "Mavi ve sari hucreler girdidir - degistirebilirsiniz."
    ws["A11"].font = Font(name=FONT, size=9, italic=True, color="0000FF")
    ws.merge_cells("A11:C11")


def build_summary_sheet(wb: Workbook) -> None:
    ws = wb.create_sheet("Ozet")
    ws.sheet_properties.tabColor = "C00000"

    ws["A1"] = "VERI KONTROL PANELI (otomatik hesaplanir)"
    ws["A1"].font = Font(name=FONT, bold=True, size=14, color=C_HEADER)
    ws.merge_cells("A1:C1")

    ws["A2"] = "Asagidaki degerler 'Veri Girisi' sayfasindan otomatik hesaplanir. Elle degistirmeyin."
    ws["A2"].font = Font(name=FONT, size=9, italic=True, color="808080")
    ws.merge_cells("A2:C2")

    for j, h in enumerate(["Kontrol", "Deger", "Beklenen / Uyari"], start=1):
        ws.cell(row=4, column=j, value=h)
    style_header(ws, 4, 3)

    first, last = 6, 5 + N_ROWS
    D = "'Veri Girisi'!"

    rows = [
        ("Girilen gun sayisi", f"=COUNT({D}$B${first}:$B${last})", "#,##0",
         "En az 120, tercihen 365+"),
        ("Ilk tarih", f"=IFERROR(MIN({D}$A${first}:$A${last}),\"\")", "yyyy-mm-dd", ""),
        ("Son tarih", f"=IFERROR(MAX({D}$A${first}:$A${last}),\"\")", "yyyy-mm-dd", ""),
        ("Takvim gun farki",
         f"=IFERROR(MAX({D}$A${first}:$A${last})-MIN({D}$A${first}:$A${last})+1,0)", "#,##0",
         "Girilen gun sayisina esit olmali (bosluk yoksa)"),
        ("Ortalama fiyat", f"=IFERROR(AVERAGE({D}$B${first}:$B${last}),0)", "#,##0.00", ""),
        ("En dusuk fiyat", f"=IFERROR(MIN({D}$B${first}:$B${last}),0)", "#,##0.00", ""),
        ("En yuksek fiyat", f"=IFERROR(MAX({D}$B${first}:$B${last}),0)", "#,##0.00", ""),
        ("Fiyat std. sapmasi", f"=IFERROR(STDEV({D}$B${first}:$B${last}),0)", "#,##0.00",
         "Cok dusukse (fiyat sabitse) model ogrenecek bir sey bulamaz"),
        ("Ortalama birim maliyet", f"=IFERROR(AVERAGE({D}$D${first}:$D${last}),0)", "#,##0.00", ""),
        ("Toplam satis adedi", f"=IFERROR(SUM({D}$C${first}:$C${last}),0)", "#,##0", ""),
        ("Brut ciro", f"=IFERROR(SUMPRODUCT({D}$B${first}:$B${last},{D}$C${first}:$C${last}),0)",
         "#,##0.00", ""),
        ("Komisyon tutari", "=B15*Ayarlar!$B$4", "#,##0.00", "Ciro x komisyon orani"),
        ("Mal maliyeti", f"=IFERROR(SUMPRODUCT({D}$D${first}:$D${last},{D}$C${first}:$C${last}),0)",
         "#,##0.00", ""),
        ("NET KAR", "=B15-B16-B17", "#,##0.00", "Ciro - komisyon - mal maliyeti"),
        ("Kampanyali gun sayisi", f"=IFERROR(SUM({D}$F${first}:$F${last}),0)", "#,##0", ""),
        ("Zararina satis gunu",
         f"=IFERROR(SUMPRODUCT(({D}$B${first}:$B${last}>0)*"
         f"({D}$B${first}:$B${last}<{D}$D${first}:$D${last})),0)", "#,##0",
         "0 olmali - fiyat maliyetin altindaysa incelenmeli"),
        ("Eksik fiyat hucresi",
         f"=COUNTBLANK({D}$B${first}:$B${last})-({N_ROWS}-COUNT({D}$A${first}:$A${last}))",
         "#,##0", "0 olmali"),
        ("Tahmini sinif basina ornek", "=IFERROR(B5/Ayarlar!$B$5,0)", "#,##0",
         "40'in altindaysa aralik sayisini azaltin"),
    ]

    for i, (label, formula, fmt, note) in enumerate(rows):
        r = 5 + i
        a = ws.cell(row=r, column=1, value=label)
        a.font = Font(name=FONT, bold=(label == "NET KAR"), size=10)
        b = ws.cell(row=r, column=2, value=formula)
        b.number_format = fmt
        b.font = Font(name=FONT, size=10, bold=(label == "NET KAR"))
        b.fill = PatternFill("solid", fgColor=C_CALC)
        b.alignment = Alignment(horizontal="right")
        c = ws.cell(row=r, column=3, value=note)
        c.font = Font(name=FONT, size=9, italic=True, color="808080")
        c.alignment = Alignment(wrap_text=True, vertical="top")
        for j in range(1, 4):
            ws.cell(row=r, column=j).border = BORDER

    ws.column_dimensions["A"].width = 28
    ws.column_dimensions["B"].width = 18
    ws.column_dimensions["C"].width = 60

    # Zararina satis > 0 ise kirmizi
    ws.conditional_formatting.add(
        "B20",
        CellIsRule(operator="greaterThan", formula=["0"],
                   fill=PatternFill("solid", bgColor="FFC7CE"),
                   font=Font(color="9C0006", bold=True)),
    )

    ws["A25"] = "LEJANT"
    ws["A25"].font = Font(name=FONT, bold=True, size=11, color=C_HEADER)
    legend = [
        (C_INPUT, "Sari  - SIZ DOLDURACAKSINIZ (zorunlu)"),
        (C_OPTIONAL, "Turuncu - istege bagli, bos birakilabilir"),
        (C_CALC, "Yesil - otomatik hesaplanir, elle degistirmeyin"),
        ("FFC7CE", "Kirmizi - hata veya dikkat gerektiren deger"),
    ]
    for i, (color, text) in enumerate(legend):
        r = 26 + i
        sw = ws.cell(row=r, column=1)
        sw.fill = PatternFill("solid", fgColor=color)
        sw.border = BORDER
        t = ws.cell(row=r, column=2, value=text)
        t.font = Font(name=FONT, size=10)
        ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=3)


def main() -> str:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    wb = Workbook()
    wb.remove(wb.active)          # varsayilan bos sayfayi kaldir

    build_data_sheet(wb)
    build_notes_sheet(wb)
    build_settings_sheet(wb)
    build_summary_sheet(wb)

    wb.active = 0
    wb.save(OUTPUT_XLSX)
    print(f"[OK] Excel sablonu olusturuldu: {OUTPUT_XLSX}")
    print(f"     Sayfalar : Veri Girisi / Aciklamalar / Ayarlar / Ozet")
    print(f"     Girilebilir satir: {N_ROWS}")
    return OUTPUT_XLSX


if __name__ == "__main__":
    main()
