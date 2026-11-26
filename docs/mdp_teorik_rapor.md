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

## 7. Mevcut Sınırlamalar ve Sonraki Adımlar
- Trafik katsayısı ve rötar olasılığı şimdilik yer tutucu fonksiyonlardır. Hafta 8'de K1'in gün/saat gecikme matrisiyle değiştirilecektir.
- Gerçek OSMnx grafı ve GTFS verisi Hafta 9'da ajana bağlanacaktır.
- Mevcut doğrulama mock bir NetworkX grafı üzerindedir (`python core/mdp_agent.py`).

