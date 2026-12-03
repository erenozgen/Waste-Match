"""
WasteMatch - Flask AI servisi
=============================

Web (HTML + PHP) ve mobil (Kivy) uygulamalarının kullandığı yapay zekâ servisi.
Model dosyalarını (model/*.joblib) ve ortak modülleri (kod/*.py) kullanır; verileri MySQL
veritabanında (XAMPP) tutar. Böylece:

  * Yeni gelen her atık veritabanına kaydedilir, AI ile sınıflandırılır ve eşleştirilir;
    öneriler de veritabanına yazılır.
  * Yeni eklenen aday alıcılar aday havuzuna anında dahil edilir (yeniden eğitim gerekmez).
  * Kullanıcı geri bildirimleri ve doğrulanan malzeme türleri, dönemsel yeniden eğitim için birikir.

Çalıştırma (Anaconda Prompt, proje klasöründen):
    pip install pymysql          (yalnızca ilk sefer)
    python servis/app.py

API uçları (hepsi JSON döndürür)
    GET  /api/saglik                 servis durumu, model sürümü, aday sayısı
    GET  /api/malzemeler             malzeme listesi (form seçenekleri için)
    POST /api/siniflandir            {"metin": "..."} -> malzeme türü tahmini
    POST /api/eslestir               yeni atığı kaydeder, eşleştirir, önerileri döndürür
    GET  /api/atik/<id>              kaydedilmiş bir atık ve önerileri
    POST /api/geri-bildirim          {"oneri_id": .., "uygun": true/false}
    POST /api/aday-ekle              yeni aday alıcı ekler, aday havuzunu yeniler
    POST /api/havuzu-yenile          aday havuzunu veritabanından yeniden yükler
    GET  /api/istatistik             kayıt sayıları
    GET  /api/secenekler             ülke, malzeme ve kalite seçenekleri (mobil uygulama için)
    GET  /api/sehirler?ulke=..       şehir listesi ve merkez koordinatları (mobil uygulama için)
    GET  /api/kayitlar?kaynak=mobil  son girilen atık kayıtları (mobil uygulama için)
    GET  /api/aday/<kod>             alıcı aday firmanın bilgileri (adres, iletişim, kullanım alanı, miktarlar)
    GET  /api/firma?anahtar=..       kullanıcının firma profili (şifresiz; anahtar cihazda saklanır)
    POST /api/firma                  firma profilini oluşturur / günceller
    GET  /api/iletisim               proje ekibinin iletişim bilgileri
    GET  /api/ulke-ozet              ülkelere göre atık ve hammadde ihtiyacı özeti
"""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
import uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

PROJE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJE / "kod"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ayarlar  # noqa: E402
import wm_eslestirme  # noqa: E402,F401  (joblib dosyalarının yüklenebilmesi için gerekli)
import wm_firma  # noqa: E402
import wm_ortak as wm  # noqa: E402
from wm_veritabani import Veritabani  # noqa: E402

AB_ULKELERI = {"Austria", "Belgium", "Bulgaria", "Croatia", "Cyprus", "Czechia", "Denmark", "Estonia", "Finland",
               "France", "Germany", "Greece", "Hungary", "Iceland", "Ireland", "Italy", "Latvia", "Lithuania",
               "Luxembourg", "Malta", "Netherlands", "Norway", "Poland", "Portugal", "Romania", "Serbia",
               "Slovakia", "Slovenia", "Spain", "Sweden", "Switzerland", "United Kingdom"}
ULKE_TR = {
    "Türkiye": "Türkiye", "Germany": "Almanya", "Italy": "İtalya", "France": "Fransa", "Spain": "İspanya",
    "Poland": "Polonya", "Belgium": "Belçika", "Netherlands": "Hollanda", "Portugal": "Portekiz", "Romania": "Romanya",
    "Ireland": "İrlanda", "Finland": "Finlandiya", "Sweden": "İsveç", "Austria": "Avusturya", "Hungary": "Macaristan",
    "Greece": "Yunanistan", "Serbia": "Sırbistan", "Croatia": "Hırvatistan", "Denmark": "Danimarka",
    "Slovenia": "Slovenya", "Estonia": "Estonya", "Bulgaria": "Bulgaristan", "Luxembourg": "Lüksemburg",
    "Latvia": "Letonya", "Lithuania": "Litvanya", "Czechia": "Çekya", "Slovakia": "Slovakya", "Norway": "Norveç",
    "Switzerland": "İsviçre", "United Kingdom": "Birleşik Krallık", "Iceland": "İzlanda", "Malta": "Malta"}
_TR_ALFABE = "abcçdefgğhıijklmnoöpqrsştuüvwxyz"


def tr_sira(metin: str) -> str:
    """Türkçe alfabetik sıralama anahtarı."""
    kucuk = str(metin).replace("I", "ı").replace("İ", "i").lower()
    return "".join(chr(65 + _TR_ALFABE.index(h)) if h in _TR_ALFABE else ("~" + h if h != " " else " ") for h in kucuk)


SKOR_NOTU = ("Uygunluk yüzdesi: bu eşleşme, kurallara uygun tüm atık-firma eşleşmelerinin yüzde kaçından daha iyi "
             "(malzeme, mesafe, miktar ve kalite uyumuna göre). Satış ya da anlaşma olasılığı değildir.")


def uygulama_olustur(veritabani_ayari: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.json.ensure_ascii = False
    app.json.sort_keys = False

    vt = Veritabani(veritabani_ayari or ayarlar.VERITABANI)
    malzemeler = wm.sozluk_yukle(PROJE / "veri" / "sozluk" / "malzeme_sozlugu.json")
    with open(PROJE / "veri" / "sozluk" / "malzeme_sozlugu.json", encoding="utf-8") as f:
        kalite_siniflari = json.load(f).get("kalite_siniflari", {})
    model = joblib.load(PROJE / "model" / "eslestirici.joblib")
    siniflandirici = joblib.load(PROJE / "model" / "metin_siniflandirici.joblib")
    kilit = threading.Lock()
    durum = {"model_surumu": "v1", "aday_sayisi": 0}

    # ------------------------------------------------------------------ yardımcılar
    def hata(mesaj, kod=400, **ek):
        return jsonify({"basarili": False, "hata": mesaj, **ek}), kod

    def sayi(veri, alan, zorunlu=True, alt=None, ust=None):
        deger = veri.get(alan)
        if deger in (None, ""):
            if zorunlu:
                raise ValueError(f"'{alan}' alanı zorunludur.")
            return None
        try:
            deger = float(deger)
        except (TypeError, ValueError):
            raise ValueError(f"'{alan}' sayı olmalıdır.")
        if (alt is not None and deger < alt) or (ust is not None and deger > ust):
            raise ValueError(f"'{alan}' {alt} ile {ust} arasında olmalıdır.")
        return deger

    def bolge_bul(ulke):
        return "TR" if ulke == "Türkiye" else ("AB" if ulke in AB_ULKELERI else "DIGER")

    def havuzu_yukle():
        """Aday havuzunu veritabanından (aday_gorunum) okuyup eşleştiriciyi yeniden kurar."""
        adaylar = vt.tablo("SELECT * FROM aday_gorunum ORDER BY id")
        adaylar = adaylar.rename(columns={"aday_kodu": "aday_id", "id": "db_id"})
        adaylar["tehlikeli_atik_kabul"] = adaylar["tehlikeli_atik_kabul"].astype(int).astype(bool)
        for c in ["enlem", "boylam", "talep_ton_ay"]:
            adaylar[c] = adaylar[c].astype(float)
        surum = vt.sorgu("SELECT surum FROM model_surumleri WHERE aktif = 1 ORDER BY id DESC LIMIT 1")
        with kilit:
            model.fit(adaylar)
            durum["aday_sayisi"] = len(adaylar)
            durum["model_surumu"] = surum[0]["surum"] if surum else "v1"
            durum["kod_to_id"] = dict(zip(adaylar["aday_id"], adaylar["db_id"]))
            durum["konum"] = adaylar.set_index("aday_id")[["enlem", "boylam"]].to_dict("index")
            durum["kabul"] = {k: str(v).split(";") for k, v in zip(adaylar["aday_id"], adaylar["kabul_edilen_malzemeler"])}
            durum["ozel_kullanim"] = {r["aday_kodu"]: r["kullanim_alani"] for r in vt.sorgu(
                "SELECT aday_kodu, kullanim_alani FROM adaylar WHERE kullanim_alani IS NOT NULL AND kullanim_alani <> ''")}

    def kullanim_alani(aday_kodu, malzeme=None):
        """Firmanın (eşleşen) malzemeyi nerede kullandığı: firmanın kendi açıklaması varsa o, yoksa sözlükten."""
        ozel = durum.get("ozel_kullanim", {}).get(aday_kodu)
        if ozel:
            return ozel
        liste = [malzeme] if malzeme else durum.get("kabul", {}).get(aday_kodu, [])
        return wm_firma.kullanim_alani_metni(liste, malzemeler)

    def metin(veri, alan, uzunluk):
        deger = str(veri.get(alan) or "").strip()
        return deger[:uzunluk] or None

    def malzeme_listesi_al(veri, alan):
        liste = veri.get(alan) or []
        if isinstance(liste, str):
            liste = [m.strip() for m in liste.split(";") if m.strip()]
        liste = list(dict.fromkeys(liste))
        if any(m not in malzemeler for m in liste):
            raise ValueError(f"'{alan}' geçerli malzeme anahtarlarından oluşmalıdır.")
        return liste

    def siniflandir(metin):
        tur, guven = siniflandirici.tahmin_et(metin)
        return {"malzeme_turu": tur, "malzeme_adi": malzemeler[tur]["ad"] if tur else None,
                "guven": round(guven, 3), "belirsiz": tur is None}

    @app.after_request
    def cors(yanit):
        # Web sayfasındaki JavaScript'in (farklı porttan) servise erişebilmesi için
        yanit.headers["Access-Control-Allow-Origin"] = "*"
        yanit.headers["Access-Control-Allow-Headers"] = "Content-Type"
        yanit.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        return yanit

    @app.errorhandler(ValueError)
    def deger_hatasi(e):
        return hata(str(e), 422)

    # ------------------------------------------------------------------ uçlar
    @app.get("/api/saglik")
    def saglik():
        return jsonify({"basarili": True, "servis": "WasteMatch AI", "model_surumu": durum["model_surumu"],
                        "aday_sayisi": durum["aday_sayisi"], "veritabani": "sqlite" if vt.sqlite else "mysql"})

    @app.get("/api/malzemeler")
    def malzeme_listesi():
        liste = [{"anahtar": k, "ad": m["ad"], "tehlikeli": m["tehlikeli"], "alt_turler": m["alt_turler"],
                  "fiziksel_formlar": m["fiziksel_formlar"]} for k, m in malzemeler.items()]
        return jsonify({"basarili": True, "malzemeler": sorted(liste, key=lambda x: x["ad"])})

    @app.post("/api/siniflandir")
    def siniflandir_ucu():
        veri = request.get_json(silent=True) or {}
        metin = str(veri.get("metin", "")).strip()
        if not metin:
            return hata("'metin' alanı zorunludur.", 422)
        sonuc = siniflandir(metin)
        if sonuc["belirsiz"]:
            sonuc["mesaj"] = "Malzeme türü belirlenemedi; lütfen listeden seçin."
        return jsonify({"basarili": True, **sonuc})

    @app.post("/api/eslestir")
    def eslestir():
        veri = request.get_json(silent=True) or {}
        miktar = sayi(veri, "miktar_ton_ay", alt=0.001, ust=1e7)
        enlem = sayi(veri, "enlem", alt=-90, ust=90)
        boylam = sayi(veri, "boylam", alt=-180, ust=180)
        maks_km = sayi(veri, "maks_km", zorunlu=False, alt=1, ust=20000)
        k = int(min(max(sayi(veri, "k", zorunlu=False, alt=1, ust=ayarlar.EN_FAZLA_ONERI_SAYISI)
                        or ayarlar.VARSAYILAN_ONERI_SAYISI, 1), ayarlar.EN_FAZLA_ONERI_SAYISI))
        kalite = veri.get("kalite_sinifi") or "bilinmiyor"
        if kalite not in ("A", "B", "C", "bilinmiyor"):
            return hata("'kalite_sinifi' A, B, C veya bilinmiyor olmalıdır.", 422)
        kaynak = veri.get("kaynak") if veri.get("kaynak") in ("web", "mobil") else "web"
        aciklama = str(veri.get("aciklama") or "").strip() or None
        malzeme = veri.get("malzeme_turu") or None
        ulke = str(veri.get("ulke") or "Belirtilmedi").strip()
        sehir = str(veri.get("sehir") or "Belirtilmedi").strip()
        kaydet = bool(veri.get("kaydet", True))
        firma_id, kendi_aday = None, None
        if veri.get("firma_anahtar"):
            f = vt.sorgu("SELECT f.id, a.aday_kodu FROM firmalar f LEFT JOIN adaylar a ON a.id = f.aday_id "
                         "WHERE f.anahtar = %s", (str(veri["firma_anahtar"]),))
            if f:
                firma_id, kendi_aday = f[0]["id"], f[0]["aday_kodu"]

        # 1) Malzeme türü: listeden seçildiyse onu kullan, yoksa açıklamayı AI ile sınıflandır
        siniflandirma = siniflandir(aciklama) if aciklama else None
        if malzeme is None:
            if siniflandirma is None:
                return hata("'malzeme_turu' veya 'aciklama' alanlarından biri gereklidir.", 422)
            if siniflandirma["belirsiz"]:
                if kaydet:
                    with vt.islem() as c:
                        c.calistir("INSERT INTO metin_kayitlari (metin, tahmin, guven) VALUES (%s, %s, %s)",
                                   (aciklama[:255], None, siniflandirma["guven"]))
                return hata("Malzeme türü açıklamadan belirlenemedi; lütfen listeden seçin.", 422,
                            siniflandirma=siniflandirma)
            malzeme = siniflandirma["malzeme_turu"]
        if malzeme not in malzemeler:
            return hata(f"Bilinmeyen malzeme türü: {malzeme}", 422)
        atik_sinifi = "tehlikeli" if malzemeler[malzeme]["tehlikeli"] else "tehlikesiz"

        # 2) Eşleştirme
        atik_profili = {"malzeme_turu": malzeme, "atik_sinifi": atik_sinifi, "kalite_sinifi": kalite,
                        "enlem": enlem, "boylam": boylam, "miktar_ton_ay": miktar}
        with kilit:
            oneriler = model.oner(atik_profili, k=k + (1 if kendi_aday else 0), maks_km=maks_km)
            kod_to_id, konum = durum["kod_to_id"], durum["konum"]
        if kendi_aday:   # kullanıcının kendi firması kendisine önerilmesin
            oneriler = oneriler[oneriler["aday_id"] != kendi_aday].head(k)

        # 3) Kayıt: atık + öneriler + (varsa) metin, tek işlemde
        atik_id, kayit_kodu, oneri_listesi = None, None, []
        with vt.islem() as c:
            if kaydet:
                atik_id = c.calistir(
                    "INSERT INTO atiklar (kayit_kodu, ulke, sehir, enlem, boylam, atik_sinifi, miktar_ton_ay, "
                    "malzeme_turu, alt_tur, fiziksel_form, kalite_sinifi, aciklama, bolge, kaynak_turu, temsili_veri, "
                    "kaynak, firma_id) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    ("GECICI-" + uuid.uuid4().hex[:12], ulke, sehir, enlem, boylam, atik_sinifi, miktar, malzeme,
                     veri.get("alt_tur"), veri.get("fiziksel_form"), kalite, aciklama, bolge_bul(ulke),
                     "Kullanıcı girişi", "yok", kaynak, firma_id))
                kayit_kodu = f"YENI-{atik_id:06d}"
                c.calistir("UPDATE atiklar SET kayit_kodu = %s WHERE id = %s", (kayit_kodu, atik_id))
                if aciklama:
                    dogrulanan = malzeme if veri.get("malzeme_turu") else None
                    c.calistir("INSERT INTO metin_kayitlari (metin, tahmin, guven, dogrulanan_malzeme, atik_id) "
                               "VALUES (%s, %s, %s, %s, %s)",
                               (aciklama[:255], siniflandirma["malzeme_turu"], siniflandirma["guven"], dogrulanan,
                                atik_id))
            for sira, r in enumerate(oneriler.to_dict("records"), start=1):
                kod = r["aday_id"]
                oneri = {
                    "oneri_id": None, "sira": sira, "aday_kodu": kod, "ulke": r["ulke"], "sehir": r["sehir"],
                    # Sektörü boş bırakılmış yeni firmalarda değer NaN gelir; JSON'da null olmalı
                    "sektor": r["sektor"] if isinstance(r["sektor"], str) else None, "enlem": konum[kod]["enlem"], "boylam": konum[kod]["boylam"],
                    "skor": float(r["skor"]), "mesafe_km": float(r["mesafe_km"]),
                    "talep_ton_ay": float(r["talep_ton_ay"]), "talep_karsilama_yuzde": float(r["talep_karsilama_%"]),
                    "atik_yerlesimi_yuzde": float(r["atik_yerlesimi_%"]),
                    "kalite_onayi_gerekli": bool(r["kalite_onayi_gerekli"]), "gerekce": r["gerekce"],
                    "veri_kaynagi": r["kaynak"],
                    # Anlaşılır özet: firmanın bu atıktan ayda alabileceği miktar
                    "kabul_edebilecegi_ton_ay": round(min(miktar, float(r["talep_ton_ay"])), 2),
                    "kullanim_alani": kullanim_alani(kod, malzeme)}
                if kaydet:
                    oneri["oneri_id"] = c.calistir(
                        "INSERT INTO oneriler (atik_id, aday_id, sira, skor, mesafe_km, talep_karsilama, "
                        "atik_yerlesimi, kalite_onayi_gerekli, gerekce, model_surumu) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                        (atik_id, int(kod_to_id[kod]), sira, oneri["skor"], oneri["mesafe_km"],
                         oneri["talep_karsilama_yuzde"], oneri["atik_yerlesimi_yuzde"],
                         oneri["kalite_onayi_gerekli"], oneri["gerekce"][:255], durum["model_surumu"]))
                oneri_listesi.append(oneri)

        return jsonify({
            "basarili": True, "atik_id": atik_id, "kayit_kodu": kayit_kodu,
            "malzeme_turu": malzeme, "malzeme_adi": malzemeler[malzeme]["ad"], "atik_sinifi": atik_sinifi,
            "siniflandirma": siniflandirma, "model_surumu": durum["model_surumu"],
            "oneriler": oneri_listesi,
            "mesaj": None if oneri_listesi else "Kurallara uygun aday bulunamadı (mesafe sınırını kaldırmayı deneyin).",
            "not": SKOR_NOTU})

    @app.get("/api/atik/<int:atik_id>")
    def atik_getir(atik_id):
        atik = vt.sorgu("SELECT * FROM atiklar WHERE id = %s", (atik_id,))
        if not atik:
            return hata("Atık bulunamadı.", 404)
        oneriler = vt.sorgu(
            "SELECT o.id AS oneri_id, o.sira, o.skor, o.mesafe_km, o.talep_karsilama, o.atik_yerlesimi, "
            "o.kalite_onayi_gerekli, o.gerekce, o.model_surumu, a.aday_kodu, a.ulke, a.sehir, a.enlem, a.boylam, "
            "a.sektor_adi, a.talep_ton_ay, (SELECT g.uygun FROM geri_bildirim g WHERE g.oneri_id = o.id ORDER BY g.id DESC "
            "LIMIT 1) AS son_geri_bildirim "
            "FROM oneriler o JOIN adaylar a ON a.id = o.aday_id WHERE o.atik_id = %s ORDER BY o.sira",
            (atik_id,))
        atik = temiz(atik[0])
        liste = []
        for o in oneriler:
            o = temiz(o)
            o["kabul_edebilecegi_ton_ay"] = round(min(float(atik["miktar_ton_ay"]), float(o["talep_ton_ay"])), 2)
            o["kullanim_alani"] = kullanim_alani(o["aday_kodu"], atik["malzeme_turu"])
            liste.append(o)
        return jsonify({"basarili": True, "atik": atik, "oneriler": liste, "not": SKOR_NOTU})

    @app.post("/api/geri-bildirim")
    def geri_bildirim():
        veri = request.get_json(silent=True) or {}
        oneri_id = veri.get("oneri_id")
        if oneri_id is None or "uygun" not in veri:
            return hata("'oneri_id' ve 'uygun' alanları zorunludur.", 422)
        if not vt.sorgu("SELECT id FROM oneriler WHERE id = %s", (int(oneri_id),)):
            return hata("Öneri bulunamadı.", 404)
        kaynak = veri.get("kaynak") if veri.get("kaynak") in ("web", "mobil") else "web"
        with vt.islem() as c:
            gb_id = c.calistir("INSERT INTO geri_bildirim (oneri_id, uygun, aciklama, kaynak) VALUES (%s, %s, %s, %s)",
                               (int(oneri_id), bool(veri["uygun"]), (veri.get("aciklama") or None), kaynak))
        return jsonify({"basarili": True, "geri_bildirim_id": gb_id, "mesaj": "Geri bildiriminiz kaydedildi."})

    @app.post("/api/aday-ekle")
    def aday_ekle():
        veri = request.get_json(silent=True) or {}
        enlem = sayi(veri, "enlem", alt=-90, ust=90)
        boylam = sayi(veri, "boylam", alt=-180, ust=180)
        talep = sayi(veri, "talep_ton_ay", alt=0.001, ust=1e7)
        kabul = veri.get("kabul_edilen_malzemeler") or []
        if isinstance(kabul, str):
            kabul = [m.strip() for m in kabul.split(";") if m.strip()]
        kabul = list(dict.fromkeys(kabul))
        if not kabul or any(m not in malzemeler for m in kabul):
            return hata("'kabul_edilen_malzemeler' geçerli malzeme anahtarlarından oluşan bir liste olmalıdır "
                        "(ilk eleman ana ihtiyaçtır).", 422)
        lisans = bool(veri.get("tehlikeli_atik_kabul", False))
        if any(malzemeler[m]["tehlikeli"] for m in kabul) and not lisans:
            return hata("Tehlikeli atık kabul eden adayın 'tehlikeli_atik_kabul' lisansı olmalıdır.", 422)
        min_kalite = veri.get("min_kalite") or "fark etmez"
        if min_kalite not in ("A", "B", "C", "fark etmez"):
            return hata("'min_kalite' A, B, C veya fark etmez olmalıdır.", 422)
        ulke = str(veri.get("ulke") or "Belirtilmedi").strip()
        kaynak = veri.get("kaynak") if veri.get("kaynak") in ("web", "mobil") else "web"
        with vt.islem() as c:
            aday_id = c.calistir(
                "INSERT INTO adaylar (aday_kodu, ulke, sehir, enlem, boylam, sektor_adi, ana_hammadde, talep_ton_ay, "
                "talep_donemi, min_kalite, tehlikeli_atik_kabul, bolge, kaynak_turu, temsili_veri, aktif, kaynak, "
                "adres, telefon, eposta, kullanim_alani, iletisim_temsili) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                ("GECICI-" + uuid.uuid4().hex[:12], ulke, str(veri.get("sehir") or "Belirtilmedi"), enlem, boylam,
                 veri.get("sektor_adi"), kabul[0], talep, veri.get("talep_donemi") or "aylık", min_kalite, lisans,
                 bolge_bul(ulke), "Kullanıcı girişi", "yok", True, kaynak, metin(veri, "adres", 255),
                 metin(veri, "telefon", 40), metin(veri, "eposta", 120), metin(veri, "kullanim_alani", 255), 0))
            aday_kodu = f"YENI-{aday_id:06d}"
            c.calistir("UPDATE adaylar SET aday_kodu = %s WHERE id = %s", (aday_kodu, aday_id))
            c.coklu("INSERT INTO aday_malzeme (aday_id, malzeme_turu, sira) VALUES (%s, %s, %s)",
                    [(aday_id, m, i + 1) for i, m in enumerate(kabul)])
        havuzu_yukle()
        return jsonify({"basarili": True, "aday_id": aday_id, "aday_kodu": aday_kodu,
                        "aday_sayisi": durum["aday_sayisi"], "mesaj": "Aday eklendi ve aday havuzu güncellendi."})

    @app.post("/api/havuzu-yenile")
    def havuzu_yenile():
        havuzu_yukle()
        return jsonify({"basarili": True, "aday_sayisi": durum["aday_sayisi"], "model_surumu": durum["model_surumu"]})

    @app.get("/api/istatistik")
    def istatistik():
        say = lambda sql: int(list(vt.sorgu(sql)[0].values())[0])
        return jsonify({"basarili": True,
                        "atik_toplam": say("SELECT COUNT(*) FROM atiklar"),
                        "atik_yeni": say("SELECT COUNT(*) FROM atiklar WHERE kaynak <> 'baslangic'"),
                        "aday_toplam": say("SELECT COUNT(*) FROM adaylar WHERE aktif = 1"),
                        "aday_yeni": say("SELECT COUNT(*) FROM adaylar WHERE kaynak <> 'baslangic'"),
                        "oneri": say("SELECT COUNT(*) FROM oneriler"),
                        "geri_bildirim": say("SELECT COUNT(*) FROM geri_bildirim"),
                        "dogrulanmis_metin": say("SELECT COUNT(*) FROM metin_kayitlari WHERE dogrulanan_malzeme IS NOT NULL"),
                        "model_surumu": durum["model_surumu"]})

    # ------------------------------------------------------------------ mobil uygulama için liste uçları
    @app.get("/api/secenekler")
    def secenekler():
        ulkeler = {}
        for tablo in ("atiklar", "adaylar"):
            kosul = "aktif = 1 AND " if tablo == "adaylar" else ""
            for s in vt.sorgu(f"SELECT ulke, COUNT(*) AS n, MIN(enlem) AS e1, MAX(enlem) AS e2, MIN(boylam) AS b1, "
                              f"MAX(boylam) AS b2 FROM {tablo} WHERE {kosul}ulke <> 'Belirtilmedi' GROUP BY ulke"):
                u = ulkeler.setdefault(s["ulke"], {"ad": s["ulke"], "tr": ULKE_TR.get(s["ulke"], s["ulke"]),
                                                   "atik_sayisi": 0, "aday_sayisi": 0, "sinir": [90, 180, -90, -180]})
                u["atik_sayisi" if tablo == "atiklar" else "aday_sayisi"] = int(s["n"])
                u["sinir"] = [min(u["sinir"][0], float(s["e1"])), min(u["sinir"][1], float(s["b1"])),
                              max(u["sinir"][2], float(s["e2"])), max(u["sinir"][3], float(s["b2"]))]
        ulke_listesi = sorted(ulkeler.values(), key=lambda u: (u["ad"] != "Türkiye", tr_sira(u["tr"])))
        malzeme_listesi = sorted(({"anahtar": k, "ad": m["ad"], "tehlikeli": m["tehlikeli"], "alt_turler": m["alt_turler"],
                                   "fiziksel_formlar": m["fiziksel_formlar"]} for k, m in malzemeler.items()),
                                 key=lambda m: tr_sira(m["ad"]))
        kalite = [{"anahtar": k, "aciklama": v} for k, v in kalite_siniflari.items()]
        sektorler = sorted(({"ad": r["sektor_adi"], "tr": wm_firma.SEKTOR_TR.get(r["sektor_adi"], r["sektor_adi"])}
                            for r in vt.sorgu("SELECT DISTINCT sektor_adi FROM adaylar WHERE sektor_adi IS NOT NULL")),
                           key=lambda x: tr_sira(x["tr"]))
        return jsonify({"basarili": True, "ulkeler": ulke_listesi, "malzemeler": malzeme_listesi, "kalite": kalite,
                        "sektorler": sektorler})

    @app.get("/api/sehirler")
    def sehirler():
        ulke = request.args.get("ulke", "").strip()
        kosul = "AND ulke = %s" if ulke else ""
        p = (ulke, ulke) if ulke else ()
        satirlar = vt.sorgu(
            "SELECT ulke, sehir, AVG(enlem) AS enlem, AVG(boylam) AS boylam, SUM(atik) AS atik_sayisi, "
            "SUM(aday) AS aday_sayisi FROM ("
            f"SELECT ulke, sehir, enlem, boylam, 1 AS atik, 0 AS aday FROM atiklar WHERE sehir <> 'Belirtilmedi' {kosul} "
            "UNION ALL "
            f"SELECT ulke, sehir, enlem, boylam, 0, 1 FROM adaylar WHERE aktif = 1 AND sehir <> 'Belirtilmedi' {kosul}"
            ") t GROUP BY ulke, sehir", p)
        liste = sorted(({"ulke": s["ulke"], "sehir": s["sehir"], "enlem": round(float(s["enlem"]), 4),
                         "boylam": round(float(s["boylam"]), 4), "atik_sayisi": int(s["atik_sayisi"]),
                         "aday_sayisi": int(s["aday_sayisi"])} for s in satirlar), key=lambda x: tr_sira(x["sehir"]))
        return jsonify({"basarili": True, "sehirler": liste})

    @app.get("/api/noktalar")
    def noktalar():
        """Mobil veri haritası için tüm atık ve aday noktaları (kısa dizi biçimi)."""
        atiklar = [[round(float(r["enlem"]), 4), round(float(r["boylam"]), 4), r["malzeme_turu"], r["ulke"], r["kaynak"],
                    r["kayit_kodu"], r["sehir"], round(float(r["miktar_ton_ay"]), 2)]
                   for r in vt.sorgu("SELECT enlem, boylam, malzeme_turu, ulke, kaynak, kayit_kodu, sehir, miktar_ton_ay "
                                     "FROM atiklar ORDER BY id")]
        with kilit:
            kabul = dict(durum.get("kabul", {}))
        adaylar = [[round(float(r["enlem"]), 4), round(float(r["boylam"]), 4), kabul.get(r["aday_kodu"], []), r["ulke"],
                    r["kaynak"], r["aday_kodu"], r["sehir"], round(float(r["talep_ton_ay"]), 2)]
                   for r in vt.sorgu("SELECT enlem, boylam, ulke, kaynak, aday_kodu, sehir, talep_ton_ay FROM adaylar "
                                     "WHERE aktif = 1 ORDER BY id")]
        return jsonify({"basarili": True, "alanlar": ["enlem", "boylam", "malzeme", "ulke", "kaynak", "kod", "sehir",
                                                     "miktar"], "atiklar": atiklar, "adaylar": adaylar})

    @app.get("/api/ulke-ozet")
    def ulke_ozet():
        """Ülkelere göre atık ve hammadde ihtiyacı özeti (web ana sayfasındaki tabloyla aynı yapı)."""
        ulkeler = {}

        def yeni(u):
            return {"ulke": u, "ulke_tr": ULKE_TR.get(u, u), "atik_kaydi": 0, "atik_ton_yil": 0.0, "tehlikeli_pay": 0.0,
                    "aday": 0, "aday_talep_ton_yil": 0.0, "malzeme_atik": {}, "malzeme_talep": {}}
        for r in vt.sorgu("SELECT ulke, malzeme_turu, atik_sinifi, COUNT(*) AS n, SUM(miktar_ton_ay) AS s FROM atiklar "
                          "WHERE ulke <> 'Belirtilmedi' GROUP BY ulke, malzeme_turu, atik_sinifi"):
            u = ulkeler.setdefault(r["ulke"], yeni(r["ulke"]))
            yil = float(r["s"]) * 12
            u["atik_kaydi"] += int(r["n"])
            u["atik_ton_yil"] += yil
            if r["atik_sinifi"] == "tehlikeli":
                u["tehlikeli_pay"] += yil
            u["malzeme_atik"][r["malzeme_turu"]] = round(u["malzeme_atik"].get(r["malzeme_turu"], 0) + yil, 1)
        for r in vt.sorgu("SELECT ulke, ana_hammadde, COUNT(*) AS n, SUM(talep_ton_ay) AS s FROM adaylar "
                          "WHERE aktif = 1 AND ulke <> 'Belirtilmedi' GROUP BY ulke, ana_hammadde"):
            u = ulkeler.setdefault(r["ulke"], yeni(r["ulke"]))
            yil = float(r["s"]) * 12
            u["aday"] += int(r["n"])
            u["aday_talep_ton_yil"] += yil
            u["malzeme_talep"][r["ana_hammadde"]] = round(u["malzeme_talep"].get(r["ana_hammadde"], 0) + yil, 1)
        for u in ulkeler.values():
            u["tehlikeli_pay"] = round(100 * u["tehlikeli_pay"] / u["atik_ton_yil"], 1) if u["atik_ton_yil"] else 0
            u["atik_ton_yil"] = round(u["atik_ton_yil"], 1)
            u["aday_talep_ton_yil"] = round(u["aday_talep_ton_yil"], 1)
        liste = sorted(ulkeler.values(), key=lambda u: -u["atik_ton_yil"])
        return jsonify({"basarili": True, "ulkeler": liste, "malzemeler": {k: m["ad"] for k, m in malzemeler.items()},
                        "toplam_atik_ton_yil": round(sum(u["atik_ton_yil"] for u in liste), 1),
                        "toplam_talep_ton_yil": round(sum(u["aday_talep_ton_yil"] for u in liste), 1),
                        "ulke_sayisi": len(liste)})

    @app.get("/api/kayitlar")
    def kayitlar():
        kaynak = request.args.get("kaynak", "mobil")
        limit = int(min(max(sayi(request.args, "limit", zorunlu=False, alt=1, ust=200) or 50, 1), 200))
        if kaynak in ("web", "mobil", "baslangic"):
            kosul, p = "WHERE a.kaynak = %s", (kaynak,)
        else:
            kosul, p = "WHERE a.kaynak <> 'baslangic'", ()
        satirlar = vt.sorgu(
            "SELECT a.id, a.kayit_kodu, a.olusturma, a.ulke, a.sehir, a.malzeme_turu, a.miktar_ton_ay, a.atik_sinifi, "
            "a.kaynak, (SELECT COUNT(*) FROM oneriler o WHERE o.atik_id = a.id) AS oneri_sayisi, "
            "(SELECT COUNT(*) FROM geri_bildirim g JOIN oneriler o ON o.id = g.oneri_id WHERE o.atik_id = a.id "
            "AND g.uygun = 1) AS olumlu, "
            "(SELECT COUNT(*) FROM geri_bildirim g JOIN oneriler o ON o.id = g.oneri_id WHERE o.atik_id = a.id "
            f"AND g.uygun = 0) AS olumsuz FROM atiklar a {kosul} ORDER BY a.id DESC LIMIT {limit}", p)
        liste = []
        for s in satirlar:
            s = temiz(s)
            s["malzeme_adi"] = malzemeler.get(s["malzeme_turu"], {}).get("ad", s["malzeme_turu"])
            s["ulke_tr"] = ULKE_TR.get(s["ulke"], s["ulke"])
            for k in ("oneri_sayisi", "olumlu", "olumsuz"):
                s[k] = int(s[k])
            liste.append(s)
        return jsonify({"basarili": True, "kayitlar": liste})

    # ------------------------------------------------------------------ aday firma ayrıntısı
    @app.get("/api/aday/<kod>")
    def aday_getir(kod):
        a = vt.sorgu("SELECT * FROM adaylar WHERE aday_kodu = %s", (kod,))
        if not a:
            return hata("Aday bulunamadı.", 404)
        a = temiz(a[0])
        kabul = [r["malzeme_turu"] for r in vt.sorgu(
            "SELECT malzeme_turu FROM aday_malzeme WHERE aday_id = %s ORDER BY sira", (a["id"],))]
        talep = float(a["talep_ton_ay"])
        return jsonify({"basarili": True, "aday": {
            "aday_kodu": a["aday_kodu"], "ulke": a["ulke"], "ulke_tr": ULKE_TR.get(a["ulke"], a["ulke"]),
            "sehir": a["sehir"], "enlem": float(a["enlem"]), "boylam": float(a["boylam"]),
            "adres": a.get("adres"), "telefon": a.get("telefon"), "eposta": a.get("eposta"),
            "iletisim_temsili": bool(a.get("iletisim_temsili")),
            "sektor_adi": a.get("sektor_adi"),
            "kabul_edilen_malzemeler": [{"anahtar": m, "ad": malzemeler[m]["ad"], "ana": i == 0,
                                         "tehlikeli": malzemeler[m]["tehlikeli"],
                                         "kullanim": wm_firma.KULLANIM_ALANLARI.get(m)} for i, m in enumerate(kabul)],
            "kullanim_alani": a.get("kullanim_alani") or wm_firma.kullanim_alani_metni(kabul, malzemeler),
            "talep_ton_ay": round(talep, 2), "talep_ton_yil": round(talep * 12, 1),
            "talep_donemi": a.get("talep_donemi"), "min_kalite": a.get("min_kalite"),
            "tehlikeli_atik_kabul": bool(a.get("tehlikeli_atik_kabul")), "aktif": bool(a.get("aktif")),
            "veri_kaynagi": a.get("kaynak_turu")}})

    # ------------------------------------------------------------------ proje ekibi iletişim
    @app.get("/api/iletisim")
    def iletisim():
        return jsonify({"basarili": True, "ekip": getattr(ayarlar, "EKIP", []),
                        "danisman": getattr(ayarlar, "DANISMAN", None), "proje": getattr(ayarlar, "PROJE", None)})

    # ------------------------------------------------------------------ firma profili (şifresiz)
    def firma_json(f):
        f = temiz(f)
        bol = lambda v: [m for m in str(v or "").split(";") if m]  # noqa: E731
        aday_kodu = None
        if f.get("aday_id"):
            r = vt.sorgu("SELECT aday_kodu, aktif FROM adaylar WHERE id = %s", (f["aday_id"],))
            aday_kodu = r[0]["aday_kodu"] if r and int(r[0]["aktif"]) else None
        return {"profil_kodu": f["profil_kodu"], "anahtar": f["anahtar"], "firma_adi": f["firma_adi"],
                "yetkili": f.get("yetkili"), "telefon": f.get("telefon"), "eposta": f.get("eposta"),
                "adres": f.get("adres"), "ulke": f["ulke"], "sehir": f["sehir"], "enlem": float(f["enlem"]),
                "boylam": float(f["boylam"]), "sektor_adi": f.get("sektor_adi"),
                "uretir": bool(f["uretir"]), "uretilen_malzemeler": bol(f.get("uretilen_malzemeler")),
                "uretim_ton_ay": f.get("uretim_ton_ay"),
                "kullanir": bool(f["kullanir"]), "kullanilan_malzemeler": bol(f.get("kullanilan_malzemeler")),
                "kullanim_alani": f.get("kullanim_alani"), "kullanim_ton_ay": f.get("kullanim_ton_ay"),
                "min_kalite": f.get("min_kalite"), "tehlikeli_atik_kabul": bool(f.get("tehlikeli_atik_kabul")),
                "aday_kodu": aday_kodu, "olusturma": f.get("olusturma"), "guncelleme": f.get("guncelleme")}

    @app.get("/api/firma")
    def firma_getir():
        f = vt.sorgu("SELECT * FROM firmalar WHERE anahtar = %s", (request.args.get("anahtar", ""),))
        if not f:
            return hata("Firma profili bulunamadı.", 404)
        return jsonify({"basarili": True, "firma": firma_json(f[0])})

    @app.post("/api/firma")
    def firma_kaydet():
        v = request.get_json(silent=True) or {}
        firma_adi = metin(v, "firma_adi", 120)
        if not firma_adi:
            return hata("'firma_adi' alanı zorunludur.", 422)
        enlem = sayi(v, "enlem", alt=-90, ust=90)
        boylam = sayi(v, "boylam", alt=-180, ust=180)
        uretir, kullanir = bool(v.get("uretir")), bool(v.get("kullanir"))
        if not (uretir or kullanir):
            return hata("Firmanın atık ürettiğini, hammadde olarak kullandığını ya da ikisini birden seçin.", 422)
        uretilen = malzeme_listesi_al(v, "uretilen_malzemeler") if uretir else []
        kullanilan = malzeme_listesi_al(v, "kullanilan_malzemeler") if kullanir else []
        if uretir and not uretilen:
            return hata("Ürettiğiniz en az bir atık malzemesini seçin.", 422)
        if kullanir and not kullanilan:
            return hata("Hammadde olarak kullandığınız en az bir malzemeyi seçin.", 422)
        uretim = sayi(v, "uretim_ton_ay", zorunlu=uretir, alt=0.001, ust=1e7) if uretir else None
        kullanim = sayi(v, "kullanim_ton_ay", zorunlu=kullanir, alt=0.001, ust=1e7) if kullanir else None
        lisans = bool(v.get("tehlikeli_atik_kabul"))
        if any(malzemeler[m]["tehlikeli"] for m in kullanilan) and not lisans:
            return hata("Tehlikeli malzemeyi hammadde olarak kabul etmek için tehlikeli atık lisansı gerekir.", 422)
        min_kalite = v.get("min_kalite") or "fark etmez"
        if min_kalite not in ("A", "B", "C", "fark etmez"):
            return hata("'min_kalite' A, B, C veya fark etmez olmalıdır.", 422)
        ulke = metin(v, "ulke", 40) or "Belirtilmedi"
        sehir = metin(v, "sehir", 80) or "Belirtilmedi"
        kaynak = v.get("kaynak") if v.get("kaynak") in ("web", "mobil") else "web"
        alanlar = {"firma_adi": firma_adi, "yetkili": metin(v, "yetkili", 80), "telefon": metin(v, "telefon", 40),
                   "eposta": metin(v, "eposta", 120), "adres": metin(v, "adres", 255), "ulke": ulke, "sehir": sehir,
                   "enlem": enlem, "boylam": boylam, "sektor_adi": metin(v, "sektor_adi", 80),
                   "uretir": int(uretir), "uretilen_malzemeler": ";".join(uretilen) or None, "uretim_ton_ay": uretim,
                   "kullanir": int(kullanir), "kullanilan_malzemeler": ";".join(kullanilan) or None,
                   "kullanim_alani": metin(v, "kullanim_alani", 255), "kullanim_ton_ay": kullanim,
                   "min_kalite": min_kalite, "tehlikeli_atik_kabul": int(lisans)}
        anahtar = str(v.get("anahtar") or "").strip()
        havuz_degisti = False
        with vt.islem() as c:
            mevcut = c.sorgu("SELECT * FROM firmalar WHERE anahtar = %s", (anahtar,)) if anahtar else []
            if anahtar and not mevcut:
                return hata("Firma profili bulunamadı (anahtar geçersiz).", 404)
            if mevcut:
                firma_id, aday_id = mevcut[0]["id"], mevcut[0]["aday_id"]
                c.calistir("UPDATE firmalar SET " + ", ".join(f"{k} = %s" for k in alanlar) +
                           ", guncelleme = CURRENT_TIMESTAMP WHERE id = %s", (*alanlar.values(), firma_id))
            else:
                anahtar = uuid.uuid4().hex
                firma_id = c.calistir(
                    "INSERT INTO firmalar (profil_kodu, anahtar, kaynak, " + ", ".join(alanlar) + ") VALUES (" +
                    ", ".join(["%s"] * (len(alanlar) + 3)) + ")",
                    ("GECICI-" + uuid.uuid4().hex[:12], anahtar, kaynak, *alanlar.values()))
                c.calistir("UPDATE firmalar SET profil_kodu = %s WHERE id = %s", (f"FIRMA-{firma_id:06d}", firma_id))
                aday_id = None
            # Hammadde kullanan firma, aday alıcı olarak eşleştirme havuzuna girer (adı gösterilmez, kodu gösterilir)
            if kullanir:
                aday_alanlari = (ulke, sehir, enlem, boylam, alanlar["sektor_adi"], kullanilan[0], kullanim, "aylık",
                                 min_kalite, int(lisans), bolge_bul(ulke), alanlar["adres"], alanlar["telefon"],
                                 alanlar["eposta"], alanlar["kullanim_alani"])
                if aday_id:
                    c.calistir("UPDATE adaylar SET ulke = %s, sehir = %s, enlem = %s, boylam = %s, sektor_adi = %s, "
                               "ana_hammadde = %s, talep_ton_ay = %s, talep_donemi = %s, min_kalite = %s, "
                               "tehlikeli_atik_kabul = %s, bolge = %s, adres = %s, telefon = %s, eposta = %s, "
                               "kullanim_alani = %s, aktif = 1, iletisim_temsili = 0 WHERE id = %s",
                               (*aday_alanlari, aday_id))
                    c.calistir("DELETE FROM aday_malzeme WHERE aday_id = %s", (aday_id,))
                else:
                    aday_id = c.calistir(
                        "INSERT INTO adaylar (aday_kodu, ulke, sehir, enlem, boylam, sektor_adi, ana_hammadde, "
                        "talep_ton_ay, talep_donemi, min_kalite, tehlikeli_atik_kabul, bolge, adres, telefon, eposta, "
                        "kullanim_alani, kaynak_turu, temsili_veri, aktif, kaynak, iletisim_temsili, firma_id) VALUES "
                        "(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                        ("GECICI-" + uuid.uuid4().hex[:12], *aday_alanlari, "Kullanıcı girişi", "yok", 1, kaynak, 0,
                         firma_id))
                    c.calistir("UPDATE adaylar SET aday_kodu = %s WHERE id = %s", (f"YENI-{aday_id:06d}", aday_id))
                    c.calistir("UPDATE firmalar SET aday_id = %s WHERE id = %s", (aday_id, firma_id))
                c.coklu("INSERT INTO aday_malzeme (aday_id, malzeme_turu, sira) VALUES (%s, %s, %s)",
                        [(aday_id, m, i + 1) for i, m in enumerate(kullanilan)])
                havuz_degisti = True
            elif aday_id:
                c.calistir("UPDATE adaylar SET aktif = 0 WHERE id = %s", (aday_id,))
                havuz_degisti = True
        if havuz_degisti:
            havuzu_yukle()
        f = vt.sorgu("SELECT * FROM firmalar WHERE id = %s", (firma_id,))[0]
        return jsonify({"basarili": True, "firma": firma_json(f),
                        "mesaj": "Firma profili kaydedildi." + (" Firmanız alıcı aday olarak eşleştirmelere katıldı."
                                                                if kullanir else "")})

    def skor_referansi_kur():
        """Yüzdelik skor için referans: geliştirme bölümündeki atıkların kurallara uygun tüm adaylarla
        eşleşmeleri (test bölümü kullanılmaz). Yalnızca açılışta bir kez hesaplanır."""
        atiklar = vt.tablo("SELECT malzeme_turu, atik_sinifi, kalite_sinifi, enlem, boylam, miktar_ton_ay "
                           "FROM atiklar WHERE bolum = 'gelistirme'")
        if atiklar.empty:
            return
        for c in ["enlem", "boylam", "miktar_ton_ay"]:
            atiklar[c] = atiklar[c].astype(float)
        with kilit:
            durum["skor_referans_cift"] = model.skor_referansi_kur(atiklar)

    wm_firma.veritabani_guncelle(vt)
    havuzu_yukle()
    skor_referansi_kur()
    return app


def temiz(satir: dict) -> dict:
    """Veritabanı satırını JSON'a uygun hâle getirir (Decimal -> float, tarih -> metin)."""
    sonuc = {}
    for k, v in satir.items():
        tur = type(v).__name__
        sonuc[k] = float(v) if tur == "Decimal" else (str(v) if tur in ("datetime", "date") else v)
    return sonuc


def yerel_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


if __name__ == "__main__":
    try:
        app = uygulama_olustur()
    except ModuleNotFoundError as e:
        if "pymysql" in str(e):
            sys.exit("PyMySQL kurulu değil. Anaconda Prompt'ta şunu çalıştırın:  pip install pymysql")
        raise
    except Exception as e:
        if "2003" in str(e) or "Can't connect" in str(e):
            sys.exit("MySQL'e bağlanılamadı. XAMPP Control Panel'de MySQL'in çalıştığından (yeşil) emin olun.")
        raise
    print("\n=== WasteMatch AI servisi çalışıyor ===")
    print(f"Bu bilgisayardan : http://localhost:{ayarlar.SUNUCU_PORTU}/api/saglik")
    print(f"Telefondan (aynı Wi-Fi): http://{yerel_ip()}:{ayarlar.SUNUCU_PORTU}/api/saglik")
    print("Durdurmak için: Ctrl + C\n")
    app.run(host=ayarlar.SUNUCU_ADRESI, port=ayarlar.SUNUCU_PORTU, debug=False, threaded=True)
