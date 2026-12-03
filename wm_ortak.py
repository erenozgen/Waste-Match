"""
WasteMatch - ortak yardımcı fonksiyonlar
=======================================

Bu modül veri işleme defteri, model defteri ve Flask servisi tarafından AYNI
şekilde kullanılır. Böylece ön tasarım raporundaki "yeni veri, analizde
belirlenen aynı dönüşümlere tabi tutulacaktır" (Bölüm 4.6) koşulu sağlanır.

İçerik
- haversine_km        : iki nokta (veya nokta-dizi) arası kuş uçuşu mesafe
- konum_xyz           : enlem/boylamı birim küre koordinatına çevirir (benzerlik için)
- tr_kucuk            : Türkçe karakterlere uygun küçük harfe çevirme
- malzeme_normalize   : serbest metni sözlükteki malzeme anahtarına eşler (belirsizse None)
- kural_uygunluk      : sert kurallar (malzeme kabulü, tehlikeli atık lisansı, kalite)
- ProfilKodlayici     : atık ve aday profillerini ortak bir özellik uzayına çevirir;
                        ölçekleyici YALNIZCA geliştirme (dev) verisiyle fit edilir.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder, RobustScaler

DUNYA_YARICAPI_KM = 6371.0088

KALITE_SIRA = {"A": 3, "B": 2, "C": 1}                     # "bilinmiyor" -> NaN
MIN_KALITE_SIRA = {"A": 3, "B": 2, "C": 1, "fark etmez": 0}


# ----------------------------------------------------------------------------
# Sözlük ve metin
# ----------------------------------------------------------------------------
def sozluk_yukle(yol):
    with open(yol, encoding="utf-8") as f:
        return json.load(f)["malzemeler"]


def tr_kucuk(metin: str) -> str:
    """Türkçe 'I/İ' dönüşümünü doğru yaparak küçük harfe çevirir."""
    return str(metin).replace("I", "ı").replace("İ", "i").lower()


def _sadelestir(metin: str) -> str:
    metin = tr_kucuk(metin)
    metin = re.sub(r"[^\wçğıöşü ]+", " ", metin)
    return re.sub(r"\s+", " ", metin).strip()


def ifade_tablosu(malzemeler: dict) -> list[tuple[str, str]]:
    """(ifade, malzeme_anahtarı) listesi: anahtar, ad, alt türler ve eş anlamlılar."""
    tablo = []
    for anahtar, m in malzemeler.items():
        ifadeler = {anahtar.replace("_", " "), m["ad"], *m["alt_turler"], *m.get("es_anlamlilar", [])}
        tablo += [(_sadelestir(i), anahtar) for i in ifadeler if _sadelestir(i)]
    return tablo


def malzeme_normalize(metin: str, malzemeler: dict, tablo=None):
    """
    Serbest metni sözlükteki malzeme anahtarına eşler.
    - En uzun eşleşen ifade kazanır ("pet şişe" > "şişe").
    - En uzun eşleşme birden fazla malzemeyi gösteriyorsa sonuç BELİRSİZ kabul
      edilir ve None döner (raporda: belirsiz türler eşleştirmeye alınmaz).
    """
    if metin is None or not str(metin).strip():
        return None
    tablo = tablo or ifade_tablosu(malzemeler)
    temiz = f" {_sadelestir(metin)} "
    eslesmeler = [(len(i), k) for i, k in tablo if f" {i} " in temiz]
    if not eslesmeler:
        return None
    en_uzun = max(u for u, _ in eslesmeler)
    adaylar = {k for u, k in eslesmeler if u == en_uzun}
    return adaylar.pop() if len(adaylar) == 1 else None


# ----------------------------------------------------------------------------
# Konum
# ----------------------------------------------------------------------------
def haversine_km(enlem1, boylam1, enlem2, boylam2):
    """Kuş uçuşu mesafe (km). Diziler numpy yayınlama (broadcast) kurallarıyla çalışır."""
    e1, b1, e2, b2 = map(np.radians, (enlem1, boylam1, enlem2, boylam2))
    a = np.sin((e2 - e1) / 2) ** 2 + np.cos(e1) * np.cos(e2) * np.sin((b2 - b1) / 2) ** 2
    return 2 * DUNYA_YARICAPI_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def konum_xyz(enlem, boylam):
    """Enlem/boylamı birim küre üzerindeki (x, y, z) noktasına çevirir.
    Ham derece değerleri yerine bu kullanılır; böylece benzerlik coğrafi yakınlığı doğru yansıtır."""
    e, b = np.radians(np.asarray(enlem, float)), np.radians(np.asarray(boylam, float))
    return np.column_stack([np.cos(e) * np.cos(b), np.cos(e) * np.sin(b), np.sin(e)])


# ----------------------------------------------------------------------------
# Sert kurallar
# ----------------------------------------------------------------------------
def kural_uygunluk(atik: pd.Series | dict, adaylar: pd.DataFrame, maks_km: float | None = None) -> pd.DataFrame:
    """
    Bir atık kaydı için adaylara sert kuralları uygular. Dönen tablo:
      malzeme_uygun, tehlike_uygun, kalite_uygun, kalite_onayi_gerekli, mesafe_km, kural_uygun
    Kurallar (ön tasarım raporu 4.3):
      - Aday atığın malzeme türünü kabul etmeli.
      - Tehlikeli atık yalnızca tehlikeli atık kabul eden adaya gidebilir.
      - Kalite biliniyorsa adayın asgari kalite koşulunu karşılamalı; kalite
        'bilinmiyor' ise aday elenmez ama 'kalite onayı gerekli' olarak işaretlenir.
      - maks_km verilirse daha uzak adaylar elenir.
    """
    kabul = adaylar["kabul_edilen_malzemeler"].str.split(";")
    malzeme_uygun = kabul.apply(lambda l: atik["malzeme_turu"] in l)
    tehlike_uygun = (atik["atik_sinifi"] != "tehlikeli") | adaylar["tehlikeli_atik_kabul"].astype(bool)
    kalite = KALITE_SIRA.get(atik["kalite_sinifi"])
    min_sira = adaylar["min_kalite"].map(MIN_KALITE_SIRA)
    if kalite is None:
        kalite_uygun = pd.Series(True, index=adaylar.index)
        onay = min_sira > 0
    else:
        kalite_uygun = kalite >= min_sira
        onay = pd.Series(False, index=adaylar.index)
    mesafe = haversine_km(atik["enlem"], atik["boylam"], adaylar["enlem"].values, adaylar["boylam"].values)
    sonuc = pd.DataFrame({
        "malzeme_uygun": malzeme_uygun.values,
        "tehlike_uygun": tehlike_uygun.values,
        "kalite_uygun": kalite_uygun.values,
        "kalite_onayi_gerekli": onay.values,
        "mesafe_km": mesafe,
    }, index=adaylar.index)
    sonuc["kural_uygun"] = sonuc[["malzeme_uygun", "tehlike_uygun", "kalite_uygun"]].all(axis=1)
    if maks_km is not None:
        sonuc["kural_uygun"] &= sonuc["mesafe_km"] <= maks_km
    return sonuc


# ----------------------------------------------------------------------------
# Ortak özellik uzayı
# ----------------------------------------------------------------------------
class ProfilKodlayici:
    """
    Atık ve aday profillerini aynı özellik uzayına çevirir:
      [malzeme (one-hot / multi-hot) | konum (x, y, z) | log miktar (ölçekli)]
    - Malzeme kategorileri sözlükten gelir (veriden öğrenilmez -> sızıntı yok).
    - Konum dönüşümü sabittir (fit gerektirmez).
    - Miktar: log1p(ton/ay) -> RobustScaler. Ölçekleyici YALNIZCA dev atık
      kayıtlarıyla fit edilir; aşırı uç değerler [-kirp, +kirp] aralığına kırpılır.
    - Blok ağırlıkları (agirliklar) model defterinde doğrulama verisiyle seçilecektir.
    """

    def __init__(self, malzeme_anahtarlari, agirliklar=None, kirp=3.0):
        self.malzeme_anahtarlari = list(malzeme_anahtarlari)
        self.agirliklar = {"malzeme": 1.0, "konum": 1.0, "miktar": 1.0, **(agirliklar or {})}
        self.kirp = kirp
        self.ohe = OneHotEncoder(categories=[self.malzeme_anahtarlari], handle_unknown="ignore")
        self.mlb = MultiLabelBinarizer(classes=self.malzeme_anahtarlari)
        self.olcekleyici = RobustScaler()
        self.fit_edildi = False

    # --- yardımcılar ---
    def _miktar(self, degerler):
        z = self.olcekleyici.transform(np.log1p(np.asarray(degerler, float)).reshape(-1, 1))
        return np.clip(z, -self.kirp, self.kirp)

    def _birlestir(self, malzeme, xyz, miktar):
        w = self.agirliklar
        return np.hstack([malzeme * w["malzeme"], xyz * w["konum"], miktar * w["miktar"]])

    # --- arayüz ---
    def fit(self, dev_atiklar: pd.DataFrame):
        self.ohe.fit(dev_atiklar[["malzeme_turu"]])
        self.mlb.fit([self.malzeme_anahtarlari])
        self.olcekleyici.fit(np.log1p(dev_atiklar[["miktar_ton_ay"]].to_numpy(float)))
        self.fit_edildi = True
        return self

    def atik_donustur(self, atiklar: pd.DataFrame) -> np.ndarray:
        assert self.fit_edildi, "Önce fit(dev_atiklar) çağrılmalı."
        malzeme = self.ohe.transform(atiklar[["malzeme_turu"]]).toarray()
        return self._birlestir(malzeme, konum_xyz(atiklar["enlem"], atiklar["boylam"]),
                               self._miktar(atiklar["miktar_ton_ay"]))

    def aday_donustur(self, adaylar: pd.DataFrame) -> np.ndarray:
        assert self.fit_edildi, "Önce fit(dev_atiklar) çağrılmalı."
        malzeme = self.mlb.transform(adaylar["kabul_edilen_malzemeler"].str.split(";")).astype(float)
        malzeme = malzeme / np.maximum(malzeme.sum(axis=1, keepdims=True), 1)  # çok tür kabul eden aday baskın olmasın
        return self._birlestir(malzeme, konum_xyz(adaylar["enlem"], adaylar["boylam"]),
                               self._miktar(adaylar["talep_ton_ay"]))

    def ozellik_adlari(self):
        return ([f"malzeme_{k}" for k in self.malzeme_anahtarlari]
                + ["konum_x", "konum_y", "konum_z", "log_miktar_olcekli"])
