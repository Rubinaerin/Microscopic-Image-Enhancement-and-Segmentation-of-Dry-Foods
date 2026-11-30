# Kuru Gıda Görüntü İyileştirme ve Segmentasyon

Bu proje, kuru gıda görüntülerinde klasik bilgisayarlı görü adımlarıyla
yoğunluk farkına sahip bölgeleri daha görünür hale getirmek ve ikili maske
oluşturmak için hazırlanmıştır.

## Mevcut iş akışı

1. RGB görüntüyü HSI yoğunluk kanalına dönüştürür.
2. Histogram eşitleme ile kontrastı artırır.
3. Otsu eşikleme ve morfolojik işlemlerle ikili maske üretir.
4. Morphological opening ile küçük izole pikselleri azaltır.
5. Morphological closing ile dar boşlukları doldurur ve yakın bölgeleri bağlar.

## Çalıştırma

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Tarayıcıda açılan uygulamaya JPG veya PNG görüntüsü yükleyin. Sol paneldeki
bulanıklaştırma ve morfoloji ayarları üretilen maskeyi etkiler.

## Önemli sınırlama

Binary maske yoğunluk tabanlı bölgeleri gösterir; küf, kusur veya belirli bir
materyal için doğrulama ya da sınıflandırma sonucu değildir. Örnek çıktılar
görsel iş akışını göstermeye yöneliktir, deneysel sonuç değildir.
