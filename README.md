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
  download_izmir_graph.py  # Tüm İzmir yol ağını indirir
tests/test_core.py    # Birim testleri
docs/mdp_teorik_rapor.md
```

## Kurulum

```bash
pip install -r requirements.txt
python scripts/download_izmir_graph.py        # data/izmir_full_drive.graphml (~76 MB, birkaç dk)
```

GTFS verisini `data/gtfs_izmir/eshot/` ve `data/gtfs_izmir/izban/` altına açın
(büyük dosyalar GitHub'a eklenmez, `.gitignore` içindedir):

- ESHOT: https://www.eshot.gov.tr/gtfs/bus-eshot-gtfs.zip
- İZBAN: https://www.izban.com.tr/gtfs/rail-izban-gtfs.zip

## Kullanım

```python
from core.planner import plan_route
r = plan_route(38.4189, 27.1287, hour=8, day_type="weekday", mode="car")   # veya "transit"
print(r.expected_min, r.free_flow_min, r.coords, r.lines)
```

```bash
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

- Trafik katsayısı ve rötar olasılığı **sentetik** (`delay_model.py`); gerçek veriyle değiştirilecek.
- Yol ağı: kentsel İzmir (Urla-Menderes-Çiğli-Karşıyaka-Bornova-Buca-Gaziemir). Dışı kapsam dışı.
- İZBAN takvim verisi eski (2022-2025); sefer düzeni olarak kullanılıyor.
- Zaman 5 dk çözünürlükte ayrıklaştırılmıştır.
