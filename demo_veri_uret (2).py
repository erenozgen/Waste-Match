"""
WasteMatch - Temsili (demo) veri üretimi
=======================================

Girdi : F4_2_WasteTransfers_Facilities.csv  (EEA E-PRTR v16, gerçek açık veri)
        F4_2_Turkiye_sentetik.csv           (isteğe bağlı, --ek_girdi; tamamen sentetik Türkiye verisi)
        malzeme_sozlugu.json                (ekibin hazırladığı temsili sözlük)
Çıktı : veri/atik_kayitlari.csv             (gerçek atık kayıtları + temsili alanlar)
        veri/aday_ihtiyac_profilleri.csv    (gerçek tesis konum/sektörü + temsili talep)

Ne yapar?
- E-PRTR'de BULUNAN alanlar (miktar, yıl, konum, sektör, HW/NONHW, Recovery/Disposal)
  olduğu gibi kullanılır.
- E-PRTR'de BULUNMAYAN alanlar (malzeme türü, alt tür, kalite, fiziksel form,
  şirket hammadde ihtiyacı, talep miktarı, kalite koşulu, kabul edilen türler)
  malzeme_sozlugu.json'daki sektör ağırlıklarına göre TEMSİLİ olarak üretilir.
- Her satırda 'kaynak_turu', 'temsili_veri' ve 'temsili_alanlar' sütunları,
  hangi bilginin gerçek, hangisinin demo olduğunu gösterir.
- Aday profiller gerçek tesislerin yalnızca yaklaşık konumunu (2 ondalık ≈ 1 km)
  ve sektörünü kullanır; tesis adı ve kimliği yazılmaz. Böylece temsili talepler
  gerçek bir şirketle ilişkilendirilmez.

Kullanım (terminal veya Jupyter):
    python demo_veri_uret.py --girdi F4_2_WasteTransfers_Facilities.csv
    python demo_veri_uret.py --girdi F4_2_...csv --ek_girdi F4_2_Turkiye_sentetik.csv \
        --odak_ulke Türkiye --odak_atik 400 --odak_aday 200      (Türkiye ağırlıklı)
    python demo_veri_uret.py --girdi F4_2_...csv --ulkeler Germany France   (tek/birkaç ülke)
Jupyter içinde:
    %run demo_veri_uret.py --girdi F4_2_WasteTransfers_Facilities.csv

Not: wasteTransfers biriminin ton/yıl olduğu metadata PDF'inden doğrulanmalıdır.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KALITE_SINIFLARI = ["A", "B", "C", "bilinmiyor"]
KALITE_OLASILIK = [0.25, 0.30, 0.15, 0.30]          # atık tarafı
MIN_KALITE_SECENEK = ["A", "B", "C", "fark etmez"]
MIN_KALITE_OLASILIK = [0.20, 0.40, 0.25, 0.15]      # aday tarafı
TEHLIKELI_LISANSLI_SEKTORLER = {"4", "5"}            # tehlikeli atık kabul edebilecek sektörler


def arguman_al():
    p = argparse.ArgumentParser(description="WasteMatch demo veri üretimi")
    p.add_argument("--girdi", required=True, help="F4_2_WasteTransfers_Facilities.csv yolu")
    p.add_argument("--sozluk", default="malzeme_sozlugu.json")
    p.add_argument("--cikti", default="veri")
    p.add_argument("--yil", type=int, default=None, help="Varsayılan: verideki en son yıl")
    p.add_argument("--ulkeler", nargs="*", default=None, help="Örn: Germany France (boş = tümü)")
    p.add_argument("--islem", default="Recovery", help="Recovery / Disposal / tumu")
    p.add_argument("--atik_sayisi", type=int, default=2000, help="En fazla atık kaydı")
    p.add_argument("--aday_sayisi", type=int, default=1000, help="En fazla aday profil")
    p.add_argument("--ulke_taban", type=int, default=10, help="Her ülkeden en az kaç atık kaydı")
    p.add_argument("--tohum", type=int, default=42, help="Tekrarlanabilirlik için rastgelelik tohumu")
    p.add_argument("--ek_girdi", nargs="*", default=None,
                   help="F4_2 ile aynı sütunlara sahip ek dosyalar (ör. sentetik Türkiye verisi)")
    p.add_argument("--odak_ulke", default=None, help="Ayrı kota verilecek ülke (ör. Türkiye)")
    p.add_argument("--odak_atik", type=int, default=0, help="Odak ülkeden alınacak atık kaydı sayısı")
    p.add_argument("--odak_aday", type=int, default=0, help="Odak ülkeden alınacak aday sayısı")
    return p.parse_args()


def sozluk_yukle(yol):
    with open(yol, encoding="utf-8") as f:
        s = json.load(f)
    return s["malzemeler"]


def sektor_kodu(x):
    """Sektör kodunu '1'..'9' biçiminde metne çevirir."""
    try:
        return str(int(float(x)))
    except (TypeError, ValueError):
        return "9"


def malzeme_sec(rng, malzemeler, sektor, tehlikeli):
    """Sektöre ve HW/NONHW bilgisine uygun bir malzeme anahtarı seçer."""
    adaylar, agirliklar = [], []
    for anahtar, m in malzemeler.items():
        if m["tehlikeli"] != tehlikeli:
            continue
        w = m["uretici_sektorler"].get(sektor, 0)
        if w > 0:
            adaylar.append(anahtar)
            agirliklar.append(w)
    if not adaylar:  # sektörde tanımlı malzeme yoksa aynı tehlike sınıfından eşit olasılıkla seç
        adaylar = [k for k, m in malzemeler.items() if m["tehlikeli"] == tehlikeli]
        agirliklar = [1] * len(adaylar)
    p = np.array(agirliklar, dtype=float)
    return rng.choice(adaylar, p=p / p.sum())


SENTETIK_ULKE = "Türkiye"   # EEA verisinde Türkiye yok; bu ülkenin tüm satırları sentetiktir
SENTETIK_ONEK = "TR.WM/"     # turkiye_sentetik_uret.py'nin ürettiği tesis kimliklerinin öneki


def sentetik_mi(r):
    return r["countryName"] == SENTETIK_ULKE or str(r["FacilityInspireId"]).startswith(SENTETIK_ONEK)


def odak_ayir(tablo, args, kota):
    """Odak ülke için ayrı kota ayırır; (odak_secimi, diger_satirlar) döndürür."""
    if not args.odak_ulke or kota <= 0:
        return tablo.iloc[0:0], tablo
    odak = tablo[tablo["countryName"] == args.odak_ulke]
    if len(odak) > kota:
        odak = odak.sample(n=kota, random_state=args.tohum)
    return odak, tablo[tablo["countryName"] != args.odak_ulke]


def veri_oku_ve_temizle(yol, ek_yollar=None):
    df = pd.read_csv(yol, low_memory=False)
    gercek_satir = len(df)
    if ek_yollar:
        ekler = [pd.read_csv(y, low_memory=False) for y in ek_yollar]
        for y, e in zip(ek_yollar, ekler):
            if list(e.columns) != list(df.columns):
                raise ValueError(f"{y} sütunları F4_2 ile aynı değil.")
        df = pd.concat([df, *ekler], ignore_index=True)
    gerekli = ["reportingYear", "EPRTR_SectorCode", "EPRTR_SectorName", "FacilityInspireId",
               "countryName", "city", "Longitude", "Latitude",
               "wasteTreatment", "wasteClassification", "wasteTransfers"]
    eksik = [c for c in gerekli if c not in df.columns]
    if eksik:
        raise ValueError(f"Girdi dosyasında beklenen sütunlar yok: {eksik}")

    n0 = len(df)
    rapor = {"ham_satir": n0, "gercek_ham_satir": gercek_satir, "sentetik_ham_satir": n0 - gercek_satir}
    df["wasteTransfers"] = pd.to_numeric(df["wasteTransfers"], errors="coerce")
    df["Latitude"] = pd.to_numeric(df["Latitude"], errors="coerce")
    df["Longitude"] = pd.to_numeric(df["Longitude"], errors="coerce")

    rapor["eksik_miktar"] = int(df["wasteTransfers"].isna().sum())
    rapor["sifir_veya_negatif_miktar"] = int((df["wasteTransfers"] <= 0).sum())
    rapor["eksik_konum"] = int(df[["Latitude", "Longitude"]].isna().any(axis=1).sum())
    gecersiz_konum = ~df["Latitude"].between(-90, 90) | ~df["Longitude"].between(-180, 180)
    rapor["gecersiz_konum"] = int((gecersiz_konum & df["Latitude"].notna()).sum())
    rapor["mukerrer"] = int(df.duplicated().sum())
    gizli = (df["wasteClassification"] == "CONFIDENTIAL") | (df["wasteTreatment"] == "CONFIDENTIAL")
    rapor["gizli_kayit"] = int(gizli.sum())
    rapor["uc_deger_1milyon_ton_ustu"] = int((df["wasteTransfers"] > 1_000_000).sum())

    df = df[~gizli]
    df = df.drop_duplicates()
    df["city"] = df["city"].fillna("bilinmiyor")
    df = df[df["wasteTransfers"] > 0]
    df = df.dropna(subset=["Latitude", "Longitude"])
    df = df[df["Latitude"].between(-90, 90) & df["Longitude"].between(-180, 180)]
    df["sektor"] = df["EPRTR_SectorCode"].map(sektor_kodu)
    rapor["temiz_satir"] = len(df)
    return df, rapor


def atik_kayitlari_uret(df, malzemeler, args, rng):
    yil = args.yil or int(df["reportingYear"].max())
    secim = df[df["reportingYear"] == yil]
    if args.islem.lower() != "tumu":
        secim = secim[secim["wasteTreatment"] == args.islem]
    if args.ulkeler:
        secim = secim[secim["countryName"].isin(args.ulkeler)]
    if len(secim) == 0:
        raise ValueError("Filtre sonrası kayıt kalmadı; yıl/ülke/işlem filtresini değiştirin.")
    odak, secim = odak_ayir(secim, args, args.odak_atik)
    kota = args.atik_sayisi - len(odak)
    if len(secim) > kota:
        # Her ülkeden en az 'ulke_taban' kayıt al (küçük ülkeler kaybolmasın),
        # kalan kotayı ülke büyüklüğüyle orantılı rastgele doldur.
        taban = pd.concat([g.sample(n=min(len(g), args.ulke_taban), random_state=args.tohum)
                           for _, g in secim.groupby("countryName")])
        kalan = secim.drop(taban.index)
        eksik = max(kota - len(taban), 0)
        secim = pd.concat([taban, kalan.sample(n=min(eksik, len(kalan)), random_state=args.tohum)])
    secim = pd.concat([odak, secim])
    secim = secim.sort_values(["countryName", "FacilityInspireId"]).reset_index(drop=True)

    satirlar = []
    for i, r in secim.iterrows():
        tehlikeli = str(r["wasteClassification"]).upper() == "HW"
        anahtar = malzeme_sec(rng, malzemeler, r["sektor"], tehlikeli)
        m = malzemeler[anahtar]
        kalite = rng.choice(KALITE_SINIFLARI, p=KALITE_OLASILIK)
        sentetik = sentetik_mi(r)
        satirlar.append({
            "kayit_id": f"ATIK-{i + 1:05d}",
            # --- EEA E-PRTR v16 alanları (Türkiye satırlarında sentetik) ---
            "kaynak_tesis_id": r["FacilityInspireId"],
            "ulke": r["countryName"],
            "sehir": r["city"],
            "enlem": round(float(r["Latitude"]), 5),
            "boylam": round(float(r["Longitude"]), 5),
            "sektor_kodu": r["sektor"],
            "sektor_adi": r["EPRTR_SectorName"],
            "donem_yil": int(r["reportingYear"]),
            "atik_sinifi": "tehlikeli" if tehlikeli else "tehlikesiz",
            "atik_islemi": r["wasteTreatment"],
            "miktar_ton_yil": float(r["wasteTransfers"]),
            "miktar_ton_ay": round(float(r["wasteTransfers"]) / 12, 3),
            "miktar_birimi": "ton",
            # --- Temsili (demo) alanlar ---
            "malzeme_turu": anahtar,
            "malzeme_adi": m["ad"],
            "alt_tur": rng.choice(m["alt_turler"]),
            "fiziksel_form": rng.choice(m["fiziksel_formlar"]),
            "kalite_sinifi": kalite,
            # --- Kaynak işaretleri ---
            "kaynak_turu": ("Sentetik Türkiye verisi" if sentetik
                            else "EEA E-PRTR v16 + temsili zenginleştirme"),
            "temsili_veri": "tam" if sentetik else "kismi",
            "temsili_alanlar": ("tumu" if sentetik
                                else "malzeme_turu;malzeme_adi;alt_tur;fiziksel_form;kalite_sinifi"),
        })
    return pd.DataFrame(satirlar), yil


def dengeli_sec(tesisler, n, args):
    """Aday tesisleri ülke ve sektörlere dengeli dağıtarak n tanesini seçer."""
    if len(tesisler) <= n:
        return tesisler
    # 1) Her ülke-sektör ikilisinden en az 1 tesis: her ülkede farklı alıcı sektörleri olsun.
    taban = pd.concat([g.sample(n=1, random_state=args.tohum)
                       for _, g in tesisler.groupby(["countryName", "sektor"])])
    if len(taban) > n:
        return taban.sample(n=n, random_state=args.tohum)
    # 2) Kalan kotayı sektöre göre dengeli doldur: atık yönetimi sektörü çok kalabalık
    #    olduğundan rastgele seçimde çimento/mineral gibi alıcı sektörler kaybolmasın.
    kalan = tesisler.drop(taban.index)
    eksik = n - len(taban)
    kota = eksik // max(kalan["sektor"].nunique(), 1)
    dengeli = pd.concat([g.sample(n=min(len(g), kota), random_state=args.tohum)
                         for _, g in kalan.groupby("sektor")])
    kalan = kalan.drop(dengeli.index)
    eksik = n - len(taban) - len(dengeli)
    parcalar = [taban, dengeli]
    if eksik > 0:
        parcalar.append(kalan.sample(n=min(eksik, len(kalan)), random_state=args.tohum))
    return pd.concat(parcalar)


def aday_profilleri_uret(df, atiklar, malzemeler, args, rng, yil):
    # Aday havuzu: aynı yıl ve (varsa) aynı ülkelerdeki, malzeme kabul edebilecek sektörlerdeki tesisler
    alici_sektorler = {s for m in malzemeler.values() for s in m["alici_sektorler"]}
    havuz = df[(df["reportingYear"] == yil) & (df["sektor"].isin(alici_sektorler))]
    if args.ulkeler:
        havuz = havuz[havuz["countryName"].isin(args.ulkeler)]
    tesisler = (havuz.drop_duplicates(subset="FacilityInspireId")
                     [["FacilityInspireId", "countryName", "city", "Latitude", "Longitude",
                       "sektor", "EPRTR_SectorName"]])
    # Atık kaynağı olarak kullanılan tesisleri aday yapma (aynı tesis kendi atığına aday olmasın)
    tesisler = tesisler[~tesisler["FacilityInspireId"].isin(atiklar["kaynak_tesis_id"])]
    if args.odak_ulke and args.odak_aday > 0:
        odak, diger = odak_ayir(tesisler, args, len(tesisler))   # odak ülkenin tüm tesisleri
        odak = dengeli_sec(odak, min(args.odak_aday, len(odak)), args)
    else:
        odak, diger = tesisler.iloc[0:0], tesisler
    tesisler = dengeli_sec(diger, args.aday_sayisi - len(odak), args)
    tesisler = pd.concat([odak, tesisler])
    tesisler = tesisler.sort_values(["countryName", "sektor"]).reset_index(drop=True)

    # Talep miktarlarını, ilgili malzemenin atık miktar dağılımına göre ölçekle (eşleşme olasılığı için)
    medyan_ay = atiklar.groupby("malzeme_turu")["miktar_ton_ay"].median().to_dict()
    genel_medyan = float(atiklar["miktar_ton_ay"].median())

    satirlar = []
    for i, r in tesisler.iterrows():
        sektor = r["sektor"]
        lisansli = sektor in TEHLIKELI_LISANSLI_SEKTORLER and rng.random() < 0.6
        uygun = [k for k, m in malzemeler.items()
                 if sektor in m["alici_sektorler"] and (lisansli or not m["tehlikeli"])]
        if not uygun:
            continue
        n = int(rng.integers(1, min(4, len(uygun)) + 1))
        kabul = list(rng.choice(uygun, size=n, replace=False))
        ana = kabul[0]
        talep = medyan_ay.get(ana, genel_medyan) * float(rng.lognormal(mean=0.0, sigma=0.8))
        sentetik = sentetik_mi(r)
        satirlar.append({
            "aday_id": f"ADAY-{i + 1:04d}",
            # --- Gerçek açık veri (yaklaşık konum ve sektör) ---
            "ulke": r["countryName"],
            "sehir": r["city"],
            "enlem": round(float(r["Latitude"]), 2),
            "boylam": round(float(r["Longitude"]), 2),
            "sektor_kodu": sektor,
            "sektor_adi": r["EPRTR_SectorName"],
            # --- Temsili (demo) alanlar ---
            "kabul_edilen_malzemeler": ";".join(kabul),
            "ana_hammadde_ihtiyaci": malzemeler[ana]["ad"],
            "talep_ton_ay": round(max(talep, 0.5), 2),
            "talep_donemi": rng.choice(["aylık", "çeyreklik", "yıllık"], p=[0.6, 0.25, 0.15]),
            "min_kalite": rng.choice(MIN_KALITE_SECENEK, p=MIN_KALITE_OLASILIK),
            "tehlikeli_atik_kabul": bool(lisansli),
            # --- Kaynak işaretleri ---
            "kaynak_turu": ("Sentetik Türkiye verisi" if sentetik
                            else "EEA tesis konumu/sektörü + temsili talep"),
            "temsili_veri": "tam" if sentetik else "kismi",
            "temsili_alanlar": ("tumu" if sentetik else
                                "kabul_edilen_malzemeler;ana_hammadde_ihtiyaci;talep_ton_ay;"
                                "talep_donemi;min_kalite;tehlikeli_atik_kabul"),
        })
    return pd.DataFrame(satirlar)


def main():
    args = arguman_al()
    rng = np.random.default_rng(args.tohum)
    malzemeler = sozluk_yukle(args.sozluk)

    df, rapor = veri_oku_ve_temizle(args.girdi, args.ek_girdi)
    atiklar, yil = atik_kayitlari_uret(df, malzemeler, args, rng)
    adaylar = aday_profilleri_uret(df, atiklar, malzemeler, args, rng, yil)

    cikti = Path(args.cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    atiklar.to_csv(cikti / "atik_kayitlari.csv", index=False, encoding="utf-8-sig")
    adaylar.to_csv(cikti / "aday_ihtiyac_profilleri.csv", index=False, encoding="utf-8-sig")
    with open(cikti / "temizleme_raporu.json", "w", encoding="utf-8") as f:
        json.dump({**rapor, "secilen_yil": yil, "ulkeler": args.ulkeler or "tümü",
                   "islem": args.islem, "odak_ulke": args.odak_ulke,
                   "ek_girdi": args.ek_girdi, "atik_kaydi": len(atiklar), "aday_profil": len(adaylar),
                   "tohum": args.tohum}, f, ensure_ascii=False, indent=2)

    print("Temizleme raporu:", json.dumps(rapor, ensure_ascii=False))
    print(f"Seçilen yıl: {yil} | Atık kaydı: {len(atiklar)} | Aday profil: {len(adaylar)}")
    print("Ülke dağılımı (ilk 8, atık):", atiklar["ulke"].value_counts().head(8).to_dict())
    print("\nMalzeme dağılımı (atık):\n", atiklar["malzeme_adi"].value_counts().to_string())
    print(f"\nÇıktılar '{cikti}/' klasörüne yazıldı.")


if __name__ == "__main__":
    main()
