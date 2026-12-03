# WasteMatch — Yapay Zekâ ile Atık–Hammadde Eşleştirme

🏆 **BAÜN TTO III. Uluslararası İnovatif Fikirler Proje Pazarı — Yeşil Teknolojiler ve Döngüsel Ekonomi alanında 2.lik** (Kasım 2026)

Bir işletmenin atığını, o atığı hammadde olarak kullanabilecek alıcılarla eşleştiren yapay zekâ destekli bir karar destek sistemi. Amaç, atıkların bertaraf edilmek yerine başka bir üretim sürecinde değerlendirilmesini kolaylaştırmak ve döngüsel ekonomiye katkı sağlamak.

## Nasıl çalışır?
- Kullanıcı atığını serbest metinle tanımlar; **TF-IDF + lojistik regresyon** sınıflandırıcısı atığı 18 malzeme sınıfından birine atar.
- Sistem; **malzeme uyumu, mesafe ve miktarı** birlikte değerlendiren **ağırlıklı en yakın komşu** modeliyle en uygun alıcıları sıralar.
- Sonuçlar web sitesi ve Android uygulaması üzerinden gösterilir.

## Veri
- Avrupa Çevre Ajansı **E-PRTR** verisi (852 bin kayıt, 32 ülke)
- Türkiye için üretilen sentetik veri; gerçekçiliği **Kolmogorov–Smirnov** testiyle doğrulandı
- Toplam 5.483 atık ve 2.195 alıcı kaydı

## Sonuç
Tesis bazında ayrılmış test setinde **0,836 NDCG@10** ile kural tabanlı yöntemleri istatistiksel olarak anlamlı farkla geçti.

## Kullanılan teknolojiler
Python · scikit-learn · Flask · MySQL · PHP · HTML · Kivy (Android)

## Ekip
- Eren Özgen
- Ece Öznalbant

Danışman: Öğr. Gör. Ali Erfidan — Balıkesir Üniversitesi
