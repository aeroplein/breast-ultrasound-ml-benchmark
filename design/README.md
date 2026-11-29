# BUS-BRA Sistem Tasarımı ve Mimarisi

<a id="working-plan"></a>

## 1. Proje Kapsamı ve Mimari Yerleşim

Bu belge, **BUS-BRA** meme ultrasonu veri kümesi üzerinde yürütülen kontrollü karşılaştırmalı sınıflandırma çalışmasının (benign vs. malignant) sistem mimarisini, veri ve kontrol akışlarını, UML diyagramlarını ve deney protokolünü tanımlar.

**Kapsam ve Deney Koşulları:**
- **Koşul 1 (Decision Tree):** Morfolojik şekil ve GLCM doku özniteliklerinden oluşan 11 boyutlu tabüler veri üzerinde Karar Ağacı sınıflandırması.
- **Koşul 2 (SVM):** Aynı 11 boyutlu tabüler öznitelik vektörü üzerinde Destek Vektör Makineleri sınıflandırması.
- **Koşul 3 (CNN_Full):** $128 \times 128$ normalize tam ultrason görüntüleri üzerinde derin öğrenme.
- **Koşul 4 (CNN_Lesion):** $128 \times 128$ uzman maskesiyle kırpılmış ve en-boy oranı korunmuş lezyon ROI'leri üzerinde derin öğrenme.
- **Doğrulama Protokolü:** Tüm modeller için hasta/vaka (`Case`) bazlı gruplanmış ortak 5 katlı çapraz doğrulama (5-Fold Stratified Group CV).

```text
data-mining-project/
├── busbra_end_to_end_pipeline.ipynb                # EDA hesapları, görselleştirmeler, bölme ve öznitelik doğrulaması
├── src/busbra/
│   ├── __init__.py                   # Paket tanımlayıcısı
│   ├── data.py                       # ZIP arşivi ve CSV üstveri okuyucu
│   ├── preprocessing.py              # BBox tespiti, ROI kırpma, en-boy oranlı dolgu (letterbox), normalizasyon
│   ├── features.py                   # Şekil, yoğunluk ve GLCM Haralick öznitelik çıkarımı
│   ├── evaluation.py                 # Ortak metrikler, karmaşıklık matrisi, ROC/AUC analizleri
│   ├── visualize.py                  # ROC eğrileri ve karmaşıklık matrisi görselleştirmeleri
│   └── models/                       # Model modülleri
│       ├── __init__.py
│       ├── decision_tree.py          # 5-katlı CV Karar Ağacı sınıflandırması
│       ├── svm.py                    # 5-katlı CV Destek Vektör Makineleri
│       └── cnn.py                    # CNN_Lesion ve CNN_Full ortak mimarisi
├── data/
│   ├── raw/BUSBRA.zip                # Orijinal veri arşivi
│   ├── splits/5_fold_case_split.csv  # Vaka sızıntısız 5-fold bölme manifestosu
│   └── features/features_tabular.csv # 1875 satır x 15 sütun tabüler öznitelik matrisi
├── outputs/                          # Modeller, tahminler, metrikler ve grafikler
├── reports/                          # Proje sonuç raporu
├── design/README.md                  # Sistem tasarımı ve mimari şartname
├── requirements.txt                  # Bağımlılıklar
└── README.md                         # Genel proje tanıtımı ve dokümantasyonu
```

Bu yerleşim [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/)
ve [bilimsel hesaplama iyi uygulamaları](https://doi.org/10.1371/journal.pcbi.1005510)
standartlarını temel alır.

<a id="architect-proposal"></a>

## 2. Değerlendirme ve Deney Protokolü

- Doğrulanabilen hasta kimliğiyle gruplama yapılır; bu ilişki doğrulanamazsa
  `Case` kullanılır ve sonuç yalnız Case düzeyinde ayrılmış olarak sunulur.
- Grupları koruyarak yaklaşık %80 geliştirme, %20 ayrılmış iç test hedeflenir.
  Geliştirme kısmında ortak beş gruplu çapraz doğrulama katı ile ayarlar seçilir;
  dört koşul aynı dış bölmeyi ve aynı iç kat atamalarını kullanır.
- Her katta öğrenilen ön işleme ve özellik seçimi yalnız o katın eğitim
  bölümüne uydurulur. Test, kararlar sabitlenene kadar model ve eşik seçimine
  katılmaz. Sınıf dağılımları ve grup/görüntü sayıları her aşamada kaydedilir.
- Oran bir tasarım tercihidir, kaynakların zorunlu oranı değildir. Grupların
  farklı büyüklükleri nedeniyle gerçekleşen görüntü oranı tam %80/%20 olmayabilir.
  Bu test dış merkezden gelen bir dış doğrulama değildir.
- Seed, sınıfları gözeten gruplu bölmenin uygulanabilirliği ve CNN'in nihai
  eğitimindeki epoch/erken durdurma kuralı uygulamadan önce seçilecektir.
  Bu protokol planlanmıştır; bölmeler ve deneyler henüz oluşturulmamıştır.

Gerekçe: [Roberts ve diğerleri (2021)](https://www.nature.com/articles/s42256-021-00307-0),
[Cawley ve Talbot (2010)](https://jmlr.csail.mit.edu/papers/v11/cawley10a.html),
[Varma ve Simon (2006)](https://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-7-91).
Son çalışma iç içe çapraz doğrulamayı da inceler; burada önerilen yöntem ayrı
iç test ve geliştirme içi çapraz doğrulamadır, tam iç içe CV değildir.

### 1. Amaç ve sınır

**Soru:** BUS-BRA'daki aynı test görüntülerinde benign/malignant sınıflandırma
koşulları nasıl karşılaştırılır? Decision Tree ve SVM aynı sayısal özellikleri
kullanır. CNN_Lesion ve CNN_Full aynı CNN mimarisini, sırasıyla maskenin
belirlediği görüntü bölgesini ve tam görüntüyü kullanarak ayrı ayrı eğitir.
Bu, **üç model türü ve dört koşuldur**; yeni algoritma veya veri eklenmez.

Maske lezyon koşulunda ve önerilen şekil/doku özelliklerinde ek uzman bilgisi
sağlar; tam görüntü CNN koşulunda böyle bir girdi hazırlama gereği yoktur.
Dolayısıyla karşılaştırma yalnız model adlarını değil, farklı temsil ve bilgi
gereksinimlerini de içerir. Hangi lezyon hazırlama yöntemi ve hangi özellikler
seçileceği henüz açık karardır; bir modelin daha iyi çıkacağı söylenemez.

### 2. Kontrol akışı: hangi parça kimi çağırır?

1. **Keşif:** `busbra_end_to_end_pipeline.ipynb`, `data.py` fonksiyonlarını çağırır;
   kullanıcı satırları ve EDA hesaplarını hücrelerde inceler. Hazır sayılarla
   `visualize.py` grafik üretir. Eski EDA kodu arşivde karşılaştırma kaynağıdır.
2. **Deney hazırlığı:** `data.py` veri kayıtlarını ve ortak grup bölmesini
   hazırlayacak; `preprocessing.py` görüntüleri, `features.py` klasik iki
   modelin ortak sayısal girdilerini hazırlayacak.
3. **Eğitim:** `models/` içindeki ilgili modül kendi modelini eğitip skor
   üretecek. İki CNN koşulu aynı `cnn.py` mimarisinden ayrı modeller kuracak.
4. **Değerlendirme:** `evaluation.py` ortak test kimlikleri, gerçek etiketler,
   tahmin ve skorlardan metrikleri hesaplayacak; `visualize.py` ilgili
   grafikleri çizecek. Kod, ayarlar ve sonuçlar çalıştırma kimliğiyle ilişkilendirilecek.

İlk notebook'un görevi EDA'dır. Eğitimleri tam olarak hangi hücre veya
çalıştırma girişinin başlatacağı, eğitim aşamasından önce birlikte seçilecek;
henüz ek bir notebook veya betik oluşturulması önerilmez. Hedef modül ilişkileri
[sistem mimarisi şemasında](#system-architecture), eğitimdeki sıranın ayrı
görünümü [çağrı sırası şemasında](#training-sequence) tutulur.

### 3. Veri akışı: bir kayda ne olur?

Bu tablo temsili sözleşmedir; örneğin `[H, W]` gelecekteki şekli ifade eder,
seçilmiş veya doğrulanmış bir görüntü boyutu değildir.

| Aşama | Girdi → çıktı | Bir sonraki kullanım |
| --- | --- | --- |
| Okuma | Açık ZIP + CSV iç yolu → `columns: list[str]`, `rows: list[dict]` | Notebook başlıkları ve bir satırı gösterir; `data.py` kontrolleri çalıştırır. |
| Kayıt ve kalite | Metadata satırı + ilgili ZIP yolları → görüntü ID, Case, etiket, görüntü/maskenin yolu ve kalite bulguları | Hatalar görünür biçimde raporlanır; uygun kayıtlar ve kural katalogda izlenir. |
| Bölme | Katalog + grup atama kuralı → görüntü ID/Case/bölme kayıtları | Dört koşul aynı örnekleri ve grup atamalarını kullanır. |
| Model girdisi | Bölmedeki görüntü/maskeler → sayısal özellik satırı veya görüntü dizisi | Klasik modeller aynı özellik sütunlarını; CNN koşulları kendi görüntü girdisini alır. |
| Tahmin | Seçilmiş model + test girdisi → `image_id`, gerçek etiket, tahmin ve malignant yönünde skor | Kimlikler doğrulanır; ortak test değerlendirmesi üretilir. |

CSV okuyucuda normal satır hücreleri metindir; eksik veya fazla alanlı CSV
satırlarında `None` gibi farklı değerler görülebilir ve şema kontrolü gerekir.
Pillow görüntü boyutu `(width, height)` verir; bir diziye geçildiğinde
`[height, width]` veya kanal içeren bir şekil seçilebilir. Dizi türü, boyutu,
kanal sayısı ve dönüşüm daha sonra somut örnekle kararlaştırılacaktır.
Bu kayıtlar sözlüklerle veya başka basit yapılarla temsil edilebilir; mevcut
[önerilen nesne diyagramı](#class-diagram) zorunlu OOP uygulaması değildir.

### 4. Bilimsel ve veri güvenilirliği kuralları

- **Önce veri kalitesi:** Ham CSV/PNG değiştirilmez; ID, görüntü–maske
  eşleşmesi, eksik değer, etiket, boyut ve tam tekrar bulguları kayıt altına
  alınır. Önceki rapordaki dört Height–PNG farkı için yöntem kararı modellemeden
  önce verilir. İlk değerlendirme önerisi, gerçek PNG boyutunu gözlem olarak
  tutup CSV değerini korumak ve farkı kaydetmektir; maske/BBOX koordinatlarının
  etkisi incelenmeden bu bir düzeltme veya kesin dışlama kararı değildir.
- **Gruplu bölme:** Aynı Case'in görüntüleri farklı bölmelere dağılmaz.
  Case'in hasta ile ilişkisi ayrıca doğrulanır; yalnız Case ayrımıyla hasta
  ayrımı kanıtlanmış sayılmaz. Her koşulun test görüntü ID'leri eşitliği
  kontrol edilir. [Gruplu değerlendirme gerekçesi](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data).
- **Sızıntı önleme:** Ölçekleme gibi veriden öğrenilen adımlar eğitim kısmına
  fit edilir; doğrulama ve testte aynı dönüşüm uygulanır. Ayar/checkpoint seçimi
  doğrulamadan, son karşılaştırma testten gelir. [scikit-learn açıklaması](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).
- **Ön işleme gerekçesi:** Yönergedeki eksik ve uç değerler incelenip ele
  alınır. Normalizasyon, kategorik kodlama ve sınıf dengeleme uygulanabilirliklerine
  göre gerekçelendirilir; örnekleme yapılırsa yalnız eğitim tarafında yapılır.
- **Ortak değerlendirme:** Önerilen sonuç birimi görüntüdür; Case gruplama için
  kullanılır. Accuracy, precision, recall, F1, ROC-AUC, confusion matrix,
  ortak ROC ve karşılaştırma tablosu üretilir. Skor yönü/pozitif sınıf ve karar
  eşiği testten önce sabitlenir. Tek sınıflı bir testte ROC-AUC hesaplanamaması
  gibi durumlar açıkça raporlanır; sayı uydurulmaz.
- **Tekrarlanabilirlik:** Bölme ataması, veri/versiyon kimliği, ayarlar,
  seed, paket sürümleri, model ve tahminler bir `split_id` ve `run_id` ile
  ilişkilendirilir. Mevcut `.gitignore` yeni `data/` ve `outputs/` içeriğini
  varsayılan olarak dışlar; hangi küçük kayıtların nasıl saklanıp paylaşılacağı
  veri lisansı ve mahremiyet değerlendirilerek bölme aşamasında seçilecektir.

### 5. Proje Yönergesi ve Mimari Tasarım Kararları

| Belge / Boyut | Karar ve Kapsam |
| --- | --- |
| Ders Yönergesi | Listeden en az 3 algoritma; 5-fold çapraz doğrulama; metrikler (Doğruluk, Duyarlılık, Özgüllük, F1, ROC-AUC) ve ortak ROC eğrisi; sonuç tablosu ve teknik rapor. |
| Deneysel Kapsam | Decision Tree, SVM, ortak CNN mimarisi ile iki girdi koşulu (CNN_Full ve CNN_Lesion). Toplam 4 deney koşulu. |
| Doğrulama Standardı | Hasta (`Case`) düzeyinde veri sızıntısını kesinlikle önleyen 5 katlı tabakalı gruplu çapraz doğrulama (Stratified Group 5-Fold CV). |

<a id="project-flow"></a>

## 3. Projenin Adım Adım İşlem Hattı (Pipeline)

1. **Veri Okuma ve Kalite Kontrolü (`busbra_end_to_end_pipeline.ipynb`):** Ham ultrason görüntülerinin, maskelerin ve meta verilerin taranması, görselleştirilmesi ve eksik/uyumsuzluk kontrolü.
2. **Ön İşleme (`src/busbra/preprocessing.py`):** Bounding box tespiti, lezyon ROI kırpma, en-boy oranını koruyan merkezleme/dolgulama (letterboxing, $128 \times 128$) ve Min-Max $[0.0, 1.0]$ normalizasyonu.
3. **Vaka Düzeyinde Bölme (`data/splits/5_fold_case_split.csv`):** Aynı hastaya ait görüntülerin train/test katlarına dağılmasını engelleyen sızıntısız 5-fold bölme manifestosu.
4. **Öznitelik Çıkarımı (`src/busbra/features.py`):** Klasik makine öğrenmesi modelleri için 11 boyutlu morfolojik şekil, yoğunluk ve GLCM Haralick doku özniteliklerinin çıkarılması (`data/features/features_tabular.csv`).
5. **Model Eğitimi (`src/busbra/models/`):** Decision Tree, SVM ve CNN modellerinin 5 katlı çapraz doğrulama ile eğitilmesi.
6. **Değerlendirme (`src/busbra/evaluation.py`):** Katlar arası ortalama ve standart sapma metrikleri, Out-of-fold birleşik ROC eğrisi ve hata analizi.

### Akış şeması

```mermaid
flowchart TD
    A["Ham BUS-BRA ZIP + CSV + maskeler"] --> B["Dosyaları eşleştir ve kalite durumunu kaydet"]
    B --> C["Tek görüntü kataloğu"]
    C --> D["Aynı vaka grubunu birlikte tutan eğitim / doğrulama / test bölmeleri"]
    D --> E["Görüntü hazırlama"]
    E --> F["Ortak sayısal özellik tablosu"]
    F --> G["Karar Ağacı"]
    F --> H["Eğitimden öğrenilen ölçekleme + SVM"]
    E --> I["Verilen lezyon bölgesi + CNN_Lesion"]
    E --> L["Tam görüntü + CNN_Full"]
    G --> J["Aynı test görüntüleri için skor ve tahmin"]
    H --> J
    I --> J
    L --> J
    J --> K["Ortak değerlendirme, hata incelemesi, rapor ve kod gösterimi"]
```

Patoloji etiketi öğrenme hedefidir. ID ve Case eşleştirme/bölme içindir;
Histology ve BI-RADS ilk görüntü tabanlı karşılaştırmaya otomatik özellik
olarak eklenmez. CNN_Lesion girdisi ultrasonun uzman maskesiyle belirlenen
bölgesidir; tek başına maske resmi değildir. Bu koşul test girdisini
hazırlarken de uzman maskesi gerektirir.

## Diyagramları hangi soruya göre okuyacağız?

| Tür | Yanıtladığı soru | Bu projedeki kaynak |
| --- | --- | --- |
| Entity relationship — varlık ilişkileri | Hangi veri hangi kayda bağlı? | [Varlık ilişkileri](#entity-diagram) |
| System architecture — sistem mimarisi | Hangi modül hangi işi yapıyor, aralarında ne taşınıyor? | [Sistem mimarisi](#system-architecture) |
| Class diagram — veri nesneleri | Kodda taşınacak kayıtların alanları ve ilişkileri nasıl düzenlenebilir? | [Önerilen veri nesneleri](#class-diagram) |
| Use case — kullanım amaçları | Araştırmacı ve değerlendirici sistemle ne yapmak istiyor? | [Kullanım senaryoları](#use-case-diagram) |
| Model architecture — model yapısı | Model girdiyi hangi temel işlemlerden geçirerek skora dönüştürüyor? | [Model mimarisi](#model-architecture) |
| Sequence — çağrı sırası | Bir eğitimde kim, kimi, hangi sırayla çağıracak? | [Eğitim çağrıları](#training-sequence) |
| Flowchart — akış şeması | Tek fonksiyondaki koşullar, döngüler ve hata yolları nasıl ilerliyor? | İlgili fonksiyonun dersi sırasında gerektiğinde ana ders notunda hazırlanacak. |

Class diagram aşağıda tasarım düzeyinde hazırlanmıştır. Bugünkü uygulama
fonksiyon ağırlıklıdır ve projede tanımlanmış özel sınıf yoktur. Önerilen
veri nesnelerinin `dict` veya küçük veri sınıflarıyla temsil edilmesi ilgili
kod adımında kararlaştırılacak. Diyagramı doldurmak için yeni eğitim
yöneticileri veya kalıtım zincirleri eklenmez.

Deneyin [bilimsel tasarım gerekçesi](#research-design) ve
[Algorithm 1: deney protokolü](#algorithm-protocol) de bu belgede tutulur.

<a id="entity-diagram"></a>

## Varlık ilişkileri: vaka, görüntü, veri bölmesi ve deney

Bu, proje için mantıksal bir entity-relationship (varlık–ilişki) diyagramıdır.
Varlıklar Python kayıtları, CSV tabloları ve model çıktı dosyalarıyla temsil
edilecek. Kutular ayrı Python dosyaları veya veritabanı kurma gereksinimi
anlamına gelmez.

Kaynak veride VAKA_GRUBU (`Case`), GORUNTU (`ID` ile eşlenen PNG/CSV satırı)
ve MASKE bulunur. Diğer kutular oluşturacağımız kayıtların tasarımıdır;
bölmeler, model eğitimleri ve tahminler henüz uygulanmış sayılmaz. Alan adları
ortak kayıt modelimizin önerisidir; örneğin `image_id` kaynak CSV'deki `ID`,
`case_id` ise `Case` karşılığıdır. MASKE'nin `image_id` alanı dosya eşleştirmesinden
türetilen ilişkidir; kaynak CSV'de böyle ayrı bir maske tablosu bulunduğu
iddia edilmez. Hasta ile Case arasındaki anlam ilişkisi ayrıca doğrulanacaktır.

PK = kaydı tekil yapan anahtar. FK = başka bir varlığın anahtarına bağlanan
alan. Birden fazla PK alanı birlikte tek bir anahtar oluşturur.

```mermaid
erDiagram
    VAKA_GRUBU ||--|{ GORUNTU : "icerir"
    GORUNTU ||--|| MASKE : "eslesir"
    GORUNTU ||--o| OZELLIK_KAYDI : "ozellikleri_cikarilir"
    VAKA_GRUBU ||--o{ VAKA_BOLMESI : "bir_bolmeye_atanir"
    BOLME_PLANI ||--|{ VAKA_BOLMESI : "atamalari_tutar"
    BOLME_PLANI ||--o{ EGITIM_KOSUSU : "ortak_kullanilir"
    EGITIM_KOSUSU ||--o{ TAHMIN : "uretir"
    GORUNTU ||--o{ TAHMIN : "icin_uretilir"

    VAKA_GRUBU {
        string case_id PK
    }

    GORUNTU {
        string image_id PK
        string case_id FK
        string image_path
        string pathology
        int png_width
        int png_height
    }

    MASKE {
        string image_id PK, FK
        string mask_path
    }

    OZELLIK_KAYDI {
        string image_id PK, FK
        vector feature_values
    }

    BOLME_PLANI {
        string split_id PK
        int split_seed
    }

    VAKA_BOLMESI {
        string split_id PK, FK
        string case_id PK, FK
        string subset "development veya test"
        int validation_fold "development icin 1-5; test icin bos"
    }

    EGITIM_KOSUSU {
        string run_id PK
        string split_id FK
        string condition
        int training_seed
        string model_path
    }

    TAHMIN {
        string run_id PK, FK
        string image_id PK, FK
        string predicted_label
        float malignant_score
    }
```

İlişkileri okuma:

- Bir vaka grubunda bir veya daha fazla görüntü bulunur. Bir görüntünün
  doğrulanmış eşleşmesi olan bir maskesi vardır.
- Her Case geliştirme veya test ataması alır; geliştirmedekiler bir doğrulama
  katına atanır ve diğer dört katta eğitimde kullanılır. Hasta kimliği
  doğrulanırsa aynı hastanın bütün Case'leri birlikte atanır. Tam ve lezyon
  görünümleri aynı atamaları kullanır.
- Dört deney koşulunun eğitim kayıtları aynı `split_id` değerini kullanır.
  `condition`, DecisionTree, SVM, CNN_Lesion veya CNN_Full değerini taşır.
  Parametre/seed denemeleri varsa her gerçek eğitim ayrı `run_id` alır.
- Bir eğitim birçok görüntü için tahmin üretir; aynı görüntü farklı eğitimlerin
  sonuçlarında yer alabilir. `(run_id, image_id)` hangi modelin hangi görüntü
  için sonuç verdiğini tekil olarak belirtir.
- Karar Ağacı ve SVM aynı özellik kayıtlarını kullanır. CNN koşullarında
  görüntü girdisi hazırlanır; iki görüntü görünümü yeni bağımsız vaka sayılmaz.

`||` bir, `|{` bir veya daha çok, `o{` sıfır veya daha çok ve `o|` sıfır veya
bir anlamındadır. Özellik ve tahmin ilişkilerindeki sıfır olasılığı, kayıtların
henüz üretilmemiş olmasını da temsil eder. `malignant_score`, kötü huylu sınıf
yönündeki skordur; her modelde mutlaka kalibre edilmiş olasılık olduğu varsayılmaz.
Özelliklerin adları ve boyutu özellik çıkarma aşamasında belirlenecek.

İlk fonksiyonumuz bu kutuların tamamını üretmez. `read_csv_rows`, GORUNTU ve
VAKA_GRUBU kayıtlarını kurmak için kullanacağımız ham CSV satırlarını döndürür.

<a id="system-architecture"></a>

## Sistem mimarisi — hedef, henüz uygulanmadı

Aktif dosyalar boştur. Bu şema kurulacak sorumlulukları gösterir.

```mermaid
flowchart TD
    RAW["Ham ZIP"] -.-> DATA["data.py: okuma ve kalite kontrolleri"]
    NB["busbra_end_to_end_pipeline.ipynb: çağrılar ve EDA hesapları"] -. çağırır .-> DATA
    DATA -. satırlar ve ölçümler .-> NB
    NB -. hazır değerler .-> VIS["visualize.py: grafikler"]
    VIS -. figürler .-> NB
    DATA -.-> SPLIT["Katalog ve ortak grup bölmeleri"]
    SPLIT -.-> PREP["preprocessing.py"]
    PREP -.-> FEAT["features.py"]
    FEAT -.-> DT["models/decision_tree.py"]
    FEAT -.-> SVM["models/svm.py"]
    PREP -.-> CNN["models/cnn.py: iki girdi koşulu"]
    DT -.-> EVAL["evaluation.py: aynı test üzerinde karşılaştırma"]
    SVM -.-> EVAL
    CNN -.-> EVAL
    EVAL -.-> OUT["Sonuçlar ve rapor"]
```

<a id="class-diagram"></a>

## Class diagram: önerilen veri nesneleri

**Durum: taslak; bu sınıflar Python kodunda henüz yok.** Diyagram yalnız
başlıca veri sözleşmelerini gösterir; eksiksiz alan listesi veya yazılmış
bir API değildir. `ImageRecord` gibi adlar önerilen nesne adlarıdır.
Davranışlar şimdilik `data.py`, `preprocessing.py`, `models/` ve
`evaluation.py` içindeki fonksiyonlarda kalır. Veri nesnesi kullanmak bütün
projeyi nesne yönelimli bir çerçeveye dönüştürmeyi gerektirmez.

```mermaid
classDiagram
    class ImageRecord {
        +str image_id
        +str case_id
        +str image_path
        +str mask_path
        +str pathology
        +int png_width
        +int png_height
    }
    class SplitPlan {
        +str split_id
        +int split_seed
        +dict case_assignments
        +dict validation_folds
    }
    class ExperimentConfig {
        +str condition
        +str split_id
        +int training_seed
        +dict settings
    }
    class RunResult {
        +str run_id
        +str model_path
        +str predictions_path
        +str metrics_path
    }
    class PredictionRecord {
        +str run_id
        +str image_id
        +str predicted_label
        +float malignant_score
    }

    ExperimentConfig --> SplitPlan : split_id ile baglanir
    SplitPlan ..> ImageRecord : case_id ile atar
    RunResult --> ExperimentConfig : ayarlari kaydeder
    RunResult "1" o-- "0..*" PredictionRecord : sonuclari_tutar
    PredictionRecord --> ImageRecord : image_id ile baglanir
```

ER diyagramı kayıtların veri ilişkisini, bu class diagram ise bu bilgilerin
programda hangi nesne/kayıt sözleşmeleriyle taşınabileceğini anlatır.
Kesikli ilişki bağımlılığı gösterir. Çizilen bağlantılar her kaydın bellekte
diğer nesneyi doğrudan içermesini zorunlu kılmaz; kimlikle bağlantı kurulabilir.
Örneğin `case_assignments`, Case kimliğini development/test değerine;
`validation_folds` geliştirme Case'lerini doğrulama katına bağlar. Doğrulanmış
hasta kimliği varsa aynı hastanın Case'leri birlikte atanır.

<a id="use-case-diagram"></a>

## Use case diagram: sistemle ne yapılacak?

Bu, UML use case mantığının Mermaid ile gösterimidir. Aktörler sistem
sınırının dışında, kullanım amaçları oval kutulardadır. Çizim zaman sırasını
göstermez; çağrı sırası için sequence diagram kullanılır.

```mermaid
flowchart LR
    RESEARCHER["«actor»<br/>Öğrenci / araştırmacı"]
    REVIEWER["«actor»<br/>Hoca / değerlendirici"]

    subgraph SYSTEM["BUS-BRA araştırma programı ve kayıtlı çıktıları"]
        U1(["Veriyi incele ve doğrula"])
        U2(["Ortak vaka bölmelerini oluştur"])
        U3(["Deney ayarlarını seç ve eğitimi çalıştır"])
        U4(["Seçilmiş modelleri değerlendir ve sonuçları karşılaştır"])
        U5(["Kodu, yöntemi ve sonuçları incele / göster"])
        CHECK(["Bölme bütünlüğünü denetle"])

        U2 -. "«include»" .-> CHECK
        U3 -. "«include»" .-> CHECK
    end

    RESEARCHER --- U1
    RESEARCHER --- U2
    RESEARCHER --- U3
    RESEARCHER --- U4
    RESEARCHER --- U5
    REVIEWER --- U4
    REVIEWER --- U5
```

`include`, ana kullanımın içinde gereken alt işlemi gösterir: bölme
oluştururken ve eğitim başlatmadan önce bütünlük denetimi gerekir.
Değerlendiricinin ilişkisi sonuçları ve kodu incelemektir; bu, hoca için
ayrı kullanıcı hesabı veya kontrol paneli geliştirme gereksinimi değildir.
Görüntüleri veri kümesinde yer alan kişiler bu çevrimdışı araştırma
programının kullanıcı aktörleri olarak çizilmez.

<a id="model-architecture"></a>

## Model mimarisi

Bu çizim modellerin kavramsal yapısıdır. Özelliklerin kesin ad/sayısı,
CNN'nin katman/filtre sayıları, görüntü giriş boyutu ve sınıflandırma
başlığının ayrıntısı henüz seçilmedi. Bu seçimler ilgili aşamada örnek
veriyle açıklanacak; aşağıdaki kutular uygulanmış katman tanımı değildir.

```mermaid
flowchart TD
    X["Bir görüntünün sayısal özellik vektörü<br/>Karar Ağacı ve SVM için aynı sütunlar"]
    DT["Karar Ağacı<br/>Öğrenilen koşullar ve dallar"]
    SCALE["Ölçekleme<br/>Yalnız eğitimde öğrenilen ayarlar"]
    SVM["SVM<br/>Öğrenilen karar sınırı"]
    DT_SCORE["Karar Ağacı skoru"]
    SVM_SCORE["SVM skoru"]

    LESION["CNN_Lesion girdisi<br/>Uzman maskesiyle belirlenen ultrason bölgesi"]
    FULL["CNN_Full girdisi<br/>Tam ultrason görüntüsü"]
    INPUT["Koşula göre tek görüntü girdisi<br/>İki koşul ayrı ayrı eğitilir"]
    FILTERS["Öğrenilebilir görüntü filtreleri"]
    SUMMARY["Öğrenilen özelliklerin özetlenmesi"]
    HEAD["İkili sınıflandırma başlığı"]
    CNN_SCORE["CNN'nin malignant skoru"]

    X --> DT --> DT_SCORE
    X --> SCALE --> SVM --> SVM_SCORE
    LESION --> INPUT
    FULL --> INPUT
    INPUT --> FILTERS --> SUMMARY --> HEAD --> CNN_SCORE
```

CNN dalının bir kez çizilmesi ortak mimari tanımını gösterir. İki görüntü
girdisi aynı eğitimde birleştirilmez. Her koşul için bu tanımdan ayrı bir
model nesnesi oluşturulur; eşleştirilmiş başlangıç ağırlıkları ve eğitim
ayarları kullanılır. Eğitilmiş ağırlıklar koşullar arasında aktarılmaz.
Model kayıtları ayrı tutulur. Lezyon koşulunun girdisi yalnız siyah-beyaz
maske değildir; maskenin işaretlediği ultrason görüntü bilgisidir.

SVM ve Karar Ağacı aynı özellik kayıtlarını kullanır; SVM ölçeklemesi
özelliklerin sayısal ölçeğini değiştirir. CNN görüntüden temsil öğrenir.
Dolayısıyla bütün karşılaştırma, farklı temsil ve model içeren işlem
akışlarının karşılaştırılmasıdır. `malignant_score` bütün modellerde
mutlaka kalibre edilmiş olasılık olarak yorumlanmaz.

<a id="training-run"></a>

## Eğitim çalıştırması run ne demek?

Önceki varlık diyagramındaki **eğitim koşusu**, bir modelin seçilmiş veri
bölmeleri ve belirli ayarlarla başlatıldığı **tek bir eğitim çalıştırmasıdır**.
Günlük anlatımda eğitim çalıştırması, kayıt alanlarında `run_id` diyeceğiz.

| Kavram | Bu projedeki anlamı |
| --- | --- |
| Mimari | Modelin yapısı; iki CNN için aynı temel tanım. |
| Deney koşulu | Karşılaştırdığımız durum: DecisionTree, SVM, CNN_Lesion veya CNN_Full. |
| Eğitim çalıştırması | Bu koşullardan birinin, belirli ayarlar ve seed ile gerçekten eğitildiği bir yürütme. |

Öğretim örneği; henüz gerçek eğitim kaydı değildir:

```text
run_001 → CNN_Lesion → split_A → aynı başlangıç seed'i → ayrı model kaydı
run_002 → CNN_Full   → split_A → aynı başlangıç seed'i → ayrı model kaydı
```

İki satır aynı `cnn.py` kodunu kullanabilir. Ayrı olan Python dosyası değil,
oluşturulan model nesnesi, eğitim durumu, `run_id` ve üretilen model kaydıdır.
Bir koşulu farklı ayarlarla yeniden eğitmek de yeni bir çalıştırmadır.
Bu yüzden dört deney koşulu her durumda toplam dört eğitim anlamına gelmez.
Buradaki `split_A`, önerilen ortak bölme kaydını somutlaştıran örnek addır;
henüz üretilmiş bir bölme dosyası değildir.

<a id="training-sequence"></a>

## Bir CNN eğitimindeki çağrı sırası

Aşağıdaki akış hedef davranıştır; fonksiyonların henüz yazılmış olduğu
anlamına gelmez. Önce bütün seçimler doğrulama verisiyle yapılır. İki koşulun
son ayarları sabitlendikten sonra ayrı test değerlendirmesine geçilir.

```mermaid
sequenceDiagram
    participant R as Çalıştırıcı
    participant D as Veri ve bölme kaydı
    participant P as Görüntü hazırlama
    participant C as Ortak CNN eğitim kodu
    participant O as Deney kayıtları

    R->>D: Katalog ve ortak bölmeleri oku
    D-->>R: Geliştirme, test ve beş kat kimlikleri
    R->>D: Grup çakışması ve iki koşulun kimlik eşleşmesini denetle
    D-->>R: Kontrollerin sonucu

    loop CNN koşulları, aday ayarlar ve beş kat için ayrı eğitim
        R->>P: Bu katın eğitim ve doğrulama girdilerini hazırla
        P-->>R: Bölme atamaları korunmuş görüntüler
        R->>C: Aynı mimariden yeni model ve bağımsız eğitim durumu oluştur
        C->>C: Eğitim verisiyle ağırlıkları öğren
        C->>C: Doğrulama kuralıyla model kaydını seç
        C-->>R: Eğitilmiş model ve öğrenme kayıtları
        R->>O: run_id, condition, split_id, ayarlar ve modeli sakla
    end

    Note over R,O: Kat sonuçlarıyla ayarlar seçilir; nihai eğitim kuralı uygulanır
    R->>O: Nihai ayrı model kayıtlarını al; test seçime katılmaz
    O-->>R: Ayrı eğitilmiş modeller
    R->>P: Aynı test kimliklerinin iki görüntü girdisini hazırla
    P-->>R: Lezyon ve tam görüntü test girdileri
    R->>C: Her modelle kendi girdisinde tahmin yap; eğitim yapma
    C-->>R: İki koşulun test skorları
    R->>O: Tahminleri koşul ve görüntü kimliğiyle ayrı sakla
```

Çağrı sırası diyagramındaki kontrol başarısızsa eğitim döngüsüne girilmez.
Kaynak veriden öğrenilen ölçekleme benzeri ayarlar eğitim verisinde
hesaplanır; doğrulama ve testte aynı öğrenilmiş ayarlar uygulanır.
İki koşulun örnek kimlikleri ortak olsa da piksel girdileri farklı olabilir.

<a id="research-design"></a>

## Bilimsel araştırmada sistem tasarımı

Biz bu projede iki tasarım katmanını birlikte tutuyoruz:

1. **Bilimsel tasarım:** Araştırma sorusu, gözlem/gruplama birimi, girdi ve
   hedef, karşılaştırılan koşullar, veri bölmeleri, ayar seçimi, ölçütler ve
   sonuçtan çıkarılabilecek iddianın sınırı.
2. **Yazılım tasarımı:** Bu deneyi hangi modüllerin, veri sözleşmelerinin,
   fonksiyon çağrılarının ve çıktı kayıtlarının gerçekleştireceği.

İkisi birbirine izlenebilir biçimde bağlanır. Örneğin bilimsel kural
"aynı Case farklı veri bölmelerine dağılmasın" ise yazılım karşılığı
`SplitPlan`, `data.py` içindeki bölme fonksiyonu ve eğitim öncesindeki
otomatik bütünlük denetimidir. Yalnız güzel bir blok diyagramı, deneyi
tekrarlanabilir hale getirmez.

Bu projede sırayla şu sorulara yanıt verilir:

| Tasarım kararı | Kaydedilecek somut karşılık |
| --- | --- |
| Ne soruyoruz? | Benign/malignant sınıflandırması; üç model türü ve dört koşul. |
| Hangi birim üzerinden karşılaştırıyoruz? | Görüntü tahminleri; Case ile korunan gruplar. Case'in hasta/vaka ilişkisi doğrulanacak. |
| Hangi bilgi modele veriliyor? | Ortak sayısal özellikler veya lezyon/tam görüntü; maskeli koşulda uzman bilgisi gereksinimi. |
| Başarıyı nasıl ölçeceğiz? | Ortak test kimlikleri, zorunlu metrikler, skor yönü ve önceden seçilmiş karar kuralı. |
| Neleri ortak tutuyoruz? | Veri bölmeleri; iki CNN'de mimari, başlangıç ve eğitim/ayar arama bütçesi. |
| Hangi kod gerçekleştirecek? | Modül sorumlulukları, veri nesneleri ve çağrı sırası. |
| Başkası nasıl yeniden çalıştıracak? | Sabit bölme kaydı, parametreler/seed, paket sürümleri, model ve sonuç dosyaları, çalıştırma komutları. |

ML Reproducibility Checklist; model/algoritma tanımı, varsayımlar, veri
bölmeleri, ön işleme, parametre seçimi ve eğitim/değerlendirme sayılarının
açıklanmasını ister. NeurIPS de iddiaların kapsamını ve sonuçların
yeniden üretilebilirliğini vurgular. Bunlar burada yöntem açıklamasını
iyileştiren kaynaklardır; dersimizin resmî teslim şartlarının yerine geçmez.

Makale yazımına aktarırken araştırma sorusu, veri/deney protokolü, yöntem
şeması, gerekli model yapısı ve sonuçlar öne çıkarılabilir. Class/use case
diyagramlarını iç tasarım belgesi olarak kullanırız; her makaleye bütün
UML diyagramlarını ekleme zorunluluğu varsaymayız. Bu dersin en fazla bir
sayfalık rapor şartı da korunur; ayrıntılı algoritma ve mimari burada ve
bilgisayardaki gösterimde kullanılabilir.

### Algoritma kutusu yalnız yeni yöntem için mi yazılır?

Hayır. Sözde kod, işlemlerin nasıl yürütüldüğünü anlatan bir gösterimdir;
bir algoritma kutusu kullanmak tek başına bilimsel yenilik iddiası değildir.
Yeni bir yöntem anlatılabilir; mevcut yöntemleri kullanan veri hazırlama,
eğitim/değerlendirme veya deney protokolü de açıklanabilir.

Bizim başlığımız **kontrollü karşılaştırma protokolü** olacak. Karar Ağacı,
SVM veya CNN'yi icat ettiğimizi söylemeyeceğiz. Yeni yöntem iddiası ileri
sürülürse yeni mekanizmanın tam olarak ne olduğu ve o iddiayı destekleyen
kanıt ayrıca gerekir. Bu proje için böyle bir iddia henüz kurulmadı.

Kaynaklar: [ML Reproducibility Checklist](https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist-v2.0.pdf),
[NeurIPS Paper Checklist](https://neurips.cc/public/guides/PaperChecklist).

<a id="algorithm-protocol"></a>

## Algorithm 1: kontrollü BUS-BRA sınıflandırma protokolü

**Durum: hedef işleyişin sözde kodu; çalıştırılabilir Python kodu veya
tamamlanmış deney sonucu değildir.** Kullanılan büyük harfli işlem adları
kavramsaldır; bütün bu isimlerde fonksiyonların yazılmış olduğu anlamına gelmez.

**Girdiler:** Ham görüntü/maske/CSV kaynağı D; kaydedilmiş kalite, görüntü
hazırlama ve özellik kuralları P; vaka bölme ayarları S; koşul başına sınırlı
parametre adayları H; doğrulama ve karar eşiği seçme kuralları V; eğitim seed'i.
İki CNN için tek mimari A, aynı başlangıç seed'i ve aynı eğitim/ayar arama
bütçesi kullanılır. H'nin iki CNN koşulundaki adayları aynı tutulur.

**Çıktılar:** Seçilmiş model ve dönüşümler; aynı test görüntülerinin dört
koşuldaki skor/tahminleri; metrik ve karşılaştırma tabloları, ROC ve hata
matrisleri; yeniden çalıştırma kayıtları.

```text
Algorithm 1  Controlled BUS-BRA Classification Comparison

01  catalog, issues ← BUILD_AND_VALIDATE_CATALOG(D, P.quality)
02  APPLY_RECORDED_QUALITY_POLICY(catalog, issues)
03  IF unresolved blocking issues exist: REPORT issues; STOP
04  group_key ← VERIFIED_PATIENT_ID_OR_CASE(catalog)
05  development, test ← GROUPED_HOLDOUT(catalog, group_key, S)
06  folds ← MAKE_FIVE_GROUPED_FOLDS(development, group_key, S)
07  ASSERT disjoint groups and common identities; RECORD class counts
08  conditions ← {DecisionTree, SVM, CNN_Lesion, CNN_Full}
09  FOR each condition c and candidate h:
10      FOR each fold in folds:
11          train, validation ← FOLD_RECORDS(development, fold)
12          transforms ← FIT_LEARNED_INPUT_STEPS(train, c, P, h)
13          train_input, val_input ← MAKE_INPUTS(train, validation, transforms)
14          model ← NEW_MODEL_WITH_RECORDED_INITIALIZATION(c, h, training_seed)
15          trained ← TRAIN_AND_SELECT_CHECKPOINT(model, train_input, val_input, V)
16          RECORD validation score, predictions, settings, fold and run_id
17      candidate_score ← AGGREGATE_FOLD_SCORES(c, h)
18  FOR each condition c:
19      chosen_settings, decision_rule ← SELECT_USING_DEVELOPMENT_ONLY(V)
20      final_model, transforms ← REFIT_WITH_PREDEFINED_RULE(development, chosen_settings)
21  FREEZE all models, transformations and decision rules
22  FOR each condition c:
23      scores ← PREDICT_MALIGNANT_SCORES(final_model[c], test, transforms[c])
24      labels ← APPLY_FIXED_DECISION_RULE(scores, decision_rule[c])
25      ASSERT identical test image IDs and correct score/label direction
26      SAVE test predictions, metrics and run/split references
27  PRODUCE comparison table, joint ROC curves and confusion matrices
28  RETURN models, recorded protocol and results
```

### Sözde kodda kritik ayrımlar

- Satır 02 ham CSV'yi yerinde düzeltmek anlamına gelmez. Boyut bilgisinin
  nereden alınacağı ve uyuşmazlığın nasıl kaydedileceği önceden seçilmiş
  politikaya göre uygulanır; çözümlenmemiş sorun varken devam edilmez.
- Satır 12'de veriden öğrenilen işlemler yalnız ilgili katın eğitim kayıtlarından
  öğrenilir. Sabit dönüşümler (örneğin seçilmiş deterministik görüntü
  hazırlama) için öğrenilecek parametre olmayabilir.
- `MAKE_INPUT`, X girdisini, y hedefini ve görüntü kimliklerini ayrı tutar;
  hedef, ID, Case, Histology veya BI-RADS girdi özelliklerine karıştırılmaz.
  Seçilmiş dönüşüm kaydı sonuçla birlikte saklanır; böylece testte aynı
  dönüşüm tekrar öğrenilmeden uygulanabilir.
- Satır 15'te ağırlık güncellemeleri eğitim verisiyle yapılır. Doğrulama,
  kayıt/ayar seçimi içindir. Karar Ağacı ve SVM'de aday eğitildikten sonra
  doğrulama skoru karşılaştırılır; CNN'de doğrulama kontrol noktası seçebilir.
- Satır 14 aynı başlangıcı ayrı nesnelere uygular; eğitilmiş bir CNN
  diğerine aktarılmaz. Her adayın eğitim durumu da yeniden oluşturulur.
- Satır 19'da karar kuralı önceden sabit olabilir veya V'de yazılmış
  doğrulama kuralıyla seçilebilir. Test sonuçlarından eşik seçilmez.
- Satır 23'te lezyon girdisi, protokol gereği test görüntüsünün uzman
  maskesini kullanır; tam görüntü koşulu bunu girdi hazırlamada kullanmaz.
  Bu bilgi gereksinimi raporda belirtilir. İki görünüm aynı görüntü ve Case
  bölmesini korur; bir koşulda örnek düşürülürse sessizce devam edilmez.
- Skor bir olasılık olmak zorunda değildir; malignant yönü bütün modellerde
  doğrulanır. ROC sürekli skorlarla, confusion matrix sabit karar kuralıyla
  hesaplanan etiketlerle üretilir.

Yaklaşık bölme oranları önerildi; seed, özellik listesi, CNN katmanları/giriş boyutu,
doğrulama ölçütü, karar kuralı ve parametre adayları ilgili uygulama
aşamasından önce netleştirilecektir. CNN nihai eğitimindeki epoch veya ayrı
geliştirme içi erken durdurma kuralı da test kullanılmadan seçilecektir. Bu alanlar boşken deneyin bütünüyle
yeniden üretilebilir veya uygulanmış olduğu söylenmez.

### Algoritma ile dosyaların bağlantısı

| Algoritmadaki iş | Planlanan sorumlu |
| --- | --- |
| Katalog, kalite denetimi, Case ve bölmeler | `src/busbra/data.py`; aktif dosya boş; okuma, kontroller, katalog ve bölmeler planlanan. |
| Görüntü hazırlama | `src/busbra/preprocessing.py` |
| Ortak sayısal özellikler | `src/busbra/features.py` |
| Yeni model, eğitim ve kayıt seçimi | `src/busbra/models/decision_tree.py`, `svm.py`, `cnn.py` |
| Ortak metrikler ve karşılaştırma grafikleri | `src/busbra/evaluation.py`, `src/busbra/visualize.py` |
| Uçtan uca deney ve görselleştirme akışı | `busbra_end_to_end_pipeline.ipynb` |
