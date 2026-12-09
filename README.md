# Tınaztepe Akıllı Rotalama Ajanı

DEÜ Yapay Zeka dersi dönem projesi. İzmir'in herhangi bir noktasından DEÜ Tınaztepe Kampüsü'ne,
trafik ve sefer gecikmesi belirsizliği altında **beklenen varış süresini minimize eden**
MDP (Markov Karar Süreci) tabanlı rotalama ajanı. Araba ve toplu taşıma (ESHOT + İZBAN) desteklenir.

## Klasör yapısı

```
core/
  cost_functions.py   # Araba / toplu taşıma maliyet fonksiyonları        (K2)
  mdp_agent.py        # MDP durum-eylem-geçiş modeli, Value Iteration     (K2)
  delay_model.py      # Gün/saat bazlı trafik ve rötar tablosu            (K2, K1 verisiyle değişecek)
  graph_adapter.py    # OSMnx yol grafını ajan sözleşmesine çevirme       (K2)
  transit_graph.py    # ESHOT/İZBAN GTFS'ten toplu taşıma grafı           (K2)
  planner.py          # Arayüz için tek giriş noktası: plan_route()       (K2)
  data_loader.py      # Buca grafı ve durak okuma                         (K1)
scripts/
  download_izmir_graph.py  # Tüm İzmir sürüş yol ağını indirir (~76 MB)
  download_gtfs.py         # ESHOT, İZBAN, Metro ve Tramvay GTFS verilerini indirir
  calibrate_izum.py        # İBB İZUM resmi hız/sayım/kaza verilerinden MDP profilini kalibre eder
  capture_live_traffic.py  # HERE v7 / TomTom ile tüm İzmir sokaklarının canlı trafiğini çeker
data/
  izum_calibrated_profile.json  # 72.967 resmi İBB İZUM ölçümünden üretilmiş trafik & kaza profili
tests/test_core.py    # Birim testleri
docs/mdp_teorik_rapor.md
```

## Kurulum (Kişi 3 / Yeni Bilgisayar)

Büyük veri dosyaları (`izmir_full_drive.graphml` ~76 MB, `stop_times.txt` ~86 MB) GitHub'a
konulmaz (`.gitignore` içindedir); aşağıdaki komutlarla birkaç dakikada otomatik indirilir:

```bash
pip install -r requirements.txt
python scripts/download_izmir_graph.py   # Tüm İzmir yol ağı
python scripts/download_gtfs.py          # ESHOT + İZBAN + Metro + Tramvay GTFS
```

*(Not: `data/izum_calibrated_profile.json` repoda hazır gelir; İBB İZUM Excel kaynaklarından sıfırdan üretmek isterseniz `python scripts/calibrate_izum.py` çalıştırabilirsiniz.)*

### İsteğe Bağlı: Sokak Bazlı Canlı Trafik (HERE Traffic v7 / TomTom)

Ücretsiz bir [HERE Developer](https://developer.here.com/) (aylık 250.000 ücretsiz istek) veya
[TomTom Developer](https://developer.tomtom.com/) anahtarı alıp proje kökünde `.env` dosyasına eklerseniz
sistem tüm İzmir sokaklarının anlık hız ve `jamFactor` verisini otomatik kullanır ve saatlik snapshot kaydeder:

```env
HERE_API_KEY=sizin_anahtariniz
```

```bash
python scripts/capture_live_traffic.py   # Anlık İzmir sokak trafiğini indirip saatlik snapshot kaydeder
```

## Arayüz Entegrasyonu (Kişi 3 İçin)

```python
from core.planner import plan_route

r = plan_route(
    lat=38.4189, lon=27.1287,
    hour=8,                # 0-23
    day_type="weekday",    # "weekday" | "saturday" | "sunday"
    mode="transit",        # "car" | "transit"
    weather="clear",       # "clear" | "rain" | "storm"
    gate="auto",           # "auto" (en hızlı açık kapı) | "hukuk" | "ust"
)
# r.entry_gate            -> Seçilen aktif kampüs girişi (okunabilir ad)
# r.gate_key              -> "hukuk" | "ust"
# r.expected_min          -> MDP beklenen varış süresi (dk)
# r.baseline_expected_min -> Klasik Dijkstra rotasının o saatteki süresi (dk)
# r.improvement_pct       -> İyileşme oranı (%)
# r.coords                -> Haritada çizilecek MDP rotası [(lat, lon), ...]
# r.baseline_coords       -> Karşılaştırma için Dijkstra rotası [(lat, lon), ...]
# r.lines                 -> Binilen hatlar (örn. ["İZBAN ...", "ESHOT 304"])
# r.steps                 -> Adım adım Türkçe yol tarifi listesi
# r.to_dict()             -> JSON'a hazır sözlük çıktısı
```

```bash
streamlit run app.py                            # harita arayüzü (K3)
python -m core.planner                          # örnek karşılaştırma
python core/mdp_agent.py                        # mock graf demosu
python -m unittest discover -s tests -v         # testler
```

## Yöntem (özet)

- **Durum:** (düğüm/durak, günün saati, ulaşım türü). **Eylem:** sür, yürü, bin, aktarma yap.
- **Geçiş:** her eylemin iki sonucu var: hafif/ağır trafik (araba), zamanında/rötarlı sefer (toplu taşıma).
- **Maliyet:** araba `(L/v)·60·m + ışık`; toplu taşıma `yürüme + bekleme·ρ + araç içi + aktarma cezası`.
- **Çözüm:** Bellman denklemi, Value Iteration. Büyük grafta hedef koridoru alt grafı ve hedefe
  serbest akış süresi (alt sınır) ile hızlandırılır.
- **Taban çizgisi:** belirsizlik yok sayılırsa klasik Dijkstra süresi (`free_flow_min`).

## Varsayımlar ve sınırlar

- **Hibrit Trafik Modeli:** Varsayılan olarak İBB İZUM'un **72.967 resmi ölçümünden** (Ana Arter Hız/Süre, Araç Sayım ve 25.480 Kaza/Arıza kaydı) kalibre edilmiş 24 saatlik eğriler ve 39 İzmir ana arterinin gerçek kaza/sıkışıklık risk katsayıları kullanılır; `.env` içinde `HERE_API_KEY` / `TOMTOM_API_KEY` veya kayıtlı saatlik snapshot varsa sokak bazlı canlı hızlar öncelikli devreye girer.
- Yol ağı: kentsel İzmir (Urla-Menderes-Çiğli-Karşıyaka-Bornova-Buca-Gaziemir). Dışı kapsam dışı.
- İZBAN takvim verisi eski (2022-2025); sefer düzeni olarak kullanılıyor.
- Zaman 5 dk çözünürlükte ayrıklaştırılmıştır.
