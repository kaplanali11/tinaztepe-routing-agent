# Tınaztepe Akıllı Rotalama Ajanı: MDP Teorik Mimarisi (Hafta 6-7)

## 1. Problem Tanımı
İzmir'in bir noktasından DEÜ Tınaztepe Kampüsü'ne, belirsiz trafik ve sefer gecikmeleri altında **beklenen varış süresini minimize eden** bir politika bulmak. Klasik Dijkstra/A* kenar maliyetlerini sabit varsayar. Gerçekte süre rastgeledir. Bu yüzden problem bir Markov Karar Süreci (MDP) olarak, yani **stokastik en kısa yol problemi** olarak modellenmiştir.

## 2. MDP Bileşenleri

| Bileşen | Tanım | Kod |
|---|---|---|
| Durum uzayı S | (düğüm/durak, günün saati [dk], ulaşım türü) | `TinaztepeMDPState` |
| Eylem kümesi A(s) | Komşu düğüme sürüş, hatta binme, aktarma, yürüme | `TinaztepeAction`, `get_actions` |
| Geçiş olasılığı T(s'\|s,a) | Trafik/rötara bağlı varış zamanı dağılımı | `get_transition_states_and_probs` |
| Maliyet Cost(s,a,s') | Geçişte harcanan süre (dk) | `cost_functions.py` |
| Terminal durum | Tınaztepe düğümü, V = 0 | `is_end` |
| İskonto γ | 1.0 (standart stokastik en kısa yol) | `discount` |

## 3. Maliyet Fonksiyonları
**Araba:**
`C_car = (L / v) · 60 · m + w_ışık`
L uzunluk (km), v hız sınırı (km/s), m ∈ [1.0, 2.5] gün/saat trafik katsayısı, w_ışık kavşak bekleme süresi (dk).

**Toplu taşıma:**
`C_transit = t_yürüme + t_bekleme · ρ + t_araç (+ P_aktarma)`
ρ ≥ 1 sefer gecikme riski çarpanı, P_aktarma aktarma cezası (varsayılan 5 dk).

## 4. Geçiş (Belirsizlik) Modeli
Her eylem iki sonuçlu bir dağılıma sahiptir.

- **Sürüş:** Nominal trafik katsayısı m için hafif trafik 0.85·m, ağır trafik 1.4·m (üst sınır 2.5) olur. Ağır trafik olasılığı `p = clamp((m-1)/1.5, 0.05, 0.8)` ile hesaplanır.
- **Binme/Aktarma:** Rötar olasılığı r için sefer 1-r olasılıkla zamanında gelir (ρ = 1). r olasılıkla rötarlıdır (ρ = 2.5).
- **Yürüme:** Deterministiktir.

Sonraki durumun saati `t' = t + maliyet` olarak güncellenir. Bu sayede model zamana bağımlı olur (Markov özelliği, saat durumun parçası olduğu için korunur).

## 5. Bellman Denklemi ve Value Iteration

```
Q(s,a) = Σ_{s'} T(s'|s,a) · [ Cost(s,a,s') + γ · V(s') ]
V(s)   = min_a Q(s,a)
π(s)   = argmin_a Q(s,a)
```

Value Iteration, V değerleri değişimi ε'dan küçük olana kadar bu güncellemeyi tekrarlar. Zaman 5 dakikalık dilimlere ayrıklaştırıldığı ve bir zaman ufku (240 dk) kullanıldığı için erişilebilir durum uzayı sonludur ve algoritma yakınsar.

## 6. Klasik Algoritmalarla Fark
Dijkstra/A* ortalama süreyi tek bir sabit değerle temsil eder. MDP ajanı ise varış süresinin **dağılımını** hesaba katar. Ortalaması biraz yüksek ama gecikme riski düşük bir rota, riskli ama kısa görünen rotaya tercih edilebilir. Bu fark Hafta 11'deki karşılaştırmalı analizde ölçülecektir.

## 7. Veri Katmanı ve Ulaşım Altyapısı (K1)
Başlangıçtaki yer tutucu fonksiyonlar ve örnek graflar yerine gerçek İzmir ulaşım verileri sisteme entegre edilmiştir:

- **Karayolu Ağı (OSMnx & GraphML):** OpenStreetMap üzerinden Buca koridoru prototip grafı (`8.651` düğüm, `24.594` kenar) ve tüm kentsel İzmir sürüş ağı (`izmir_full_drive.graphml` — **`61.908` düğüm, `172.463` kenar**) çekilerek yerel diske önbelleklenmiştir (`core/data_loader.py`). `core/graph_adapter.py` aracılığıyla yol uzunlukları (`length_km`), hız limitleri (`speed_kph`), kavşak/trafik ışığı gecikmeleri (`signal_wait_min`) ve serbest akış süreleri (`free_min`) sayısal MDP parametrelerine dönüştürülmüştür.
- **Çok Modlu Toplu Taşıma Ağı (GTFS):** **ESHOT, İZBAN, İzmir Metro ve Tramvay** olmak üzere 4 resmi GTFS kaynağı (`scripts/download_gtfs.py`) otomatik indirilip alt klasör yapıları düzleştirilerek tek çatı altında birleştirilmiştir. `core/transit_graph.py` üzerinde durak-sefer desenleri (`.pkl`) önbelleğe alınmış; moda özgü baz rötar riskleri (Metro %3, Tramvay %7, İZBAN %12, ESHOT %22) ve 350 m yarıçaplı aktarma yürüyüşleri grafa eklenmiştir.
- **Kampüs Giriş Kapısı Kısıtları:** Buca Metrosu inşaatı nedeniyle kapalı olan **Batı Kapısı** hem karayolu kenarlarında hem de toplu taşıma durak eşleşmelerinde devre dışı bırakılmış; rota planlayıcı yalnızca aktif **Hukuk Fakültesi Kapısı** ve **Üst Giriş / Doğu Kapısı** üzerinden çalışacak şekilde yapılandırılmıştır.
- **Trafik Kalibrasyonu ve Doğrulama:** İBB İZUM'un **72.967 resmi hız, araç sayım ve kaza ölçümünden** kalibre edilen 24 saatlik trafik profili (`izum_calibrated_profile.json`) modele bağlanmıştır. Bornova, Konak, Karşıyaka, Gaziemir, Şirinyer ve Buca Koop çıkışlı uçtan uca çok modlu rota testleri ile **15/15 birim test (`tests/test_core.py`)** hatasız doğrulanmıştır.

## 8. Mevcut Varsayımlar ve Sınırlar
- Zaman 5 dakikalık dilimlere ayrıklaştırılmıştır.
- Yol ağı kentsel İzmir sınırlarını (Urla–Menderes–Çiğli–Karşıyaka–Bornova–Buca–Gaziemir) kapsar.
- İZBAN GTFS takvim verisi tarihi geçmiş dönem kaydı içerdiğinden sefer düzeni ve hat sıklığı referansı olarak kullanılmaktadır.
- `.env` dosyasında `HERE_API_KEY` veya `TOMTOM_API_KEY` tanımlandığında sokak bazlı canlı hız verileri İZUM profilinin üzerine öncelikli olarak uygulanır.
