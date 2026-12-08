# Acil Kan Bağışı ve Kritik İhtiyaç Eşleştirme Portalı

Hastane kan taleplerini tahmin eden, bağışçı yorgunluğunu dikkate alarak acil kan ihtiyaçlarını eşleştiren ve KVKK uyumlu veri maskeleme uygulayan etkileşimli karar destek prototipi.

## Öne Çıkan Özellikler
* **Talep Tahmini:** LightGBM tabanlı özyinelemeli tahminleme yaklaşımıyla hastane kan ihtiyaçlarının öngörülmesi.
* **Bağışçı Yorgunluğu ve Eşleştirme:** Bağışçı yorgunluğunu modelleyen ve acil kan taleplerini uygun bağışçılarla eşleştiren karar mantığı.
* **Sentetik Veri ve KVKK Uyumu:** Türkiye verilerine kalibre edilmiş sentetik veri seti üretimi ve hassas bilgilerin KVKK ilkelerine uygun şekilde maskelenmesi.
* **Etkileşimli Arayüz:** Streamlit tabanlı, üç sekmeli kullanıcı arayüzü üzerinden analiz ve senaryo takibi.

## Proje Klasör Yapısı
* `app.py`: Streamlit tabanlı ana uygulama arayüzü.
* `config/`: Proje ve model yapılandırma dosyaları.
* `data/`: Veri setleri ve veri işleme çıktıları.
* `models/`: Eğitilmiş veya kaydedilmiş model dosyaları.
* `src/`: Veri üretimi, modelleme, eşleştirme ve yardımcı kaynak kodlar.
* `requirements.txt`: Gerekli Python kütüphaneleri.

## Kullanılan Teknolojiler
* **Dil:** Python
* **Veri Bilimi ve Modelleme:** LightGBM, scikit-learn, pandas, NumPy, joblib
* **Veri Üretimi ve Görselleştirme:** Faker, Matplotlib, Seaborn
* **Arayüz:** Streamlit

## Kurulum ve Çalıştırma
```bash
git clone [https://github.com/mehmetbarankaya/kan-bagisi-talep-tahmini.git](https://github.com/mehmetbarankaya/Kan-ba-talep-tahmini.git)
cd kan-bagisi-talep-tahmini
pip install -r requirements.txt
streamlit run app.py
```

## Not
Bu çalışma, Yazılım Gereksinimleri Mühendisliği dersi kapsamında geliştirilmiş bir prototiptir; gerçek hasta/bağışçı verisi yerine sentetik veri setleri kullanılmaktadır.
