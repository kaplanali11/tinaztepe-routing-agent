"""Sokak bazlı canlı trafik (HERE Traffic API v7 / TomTom Flow API) ve saatlik snapshot katmanı.

Çalışma mantığı (3 katmanlı hibrit yapı):
  1. Canlı API (HERE_API_KEY veya TOMTOM_API_KEY tanımlıysa):
     - HERE v7 tek bir Bounding Box sorgusuyla tüm kentsel İzmir sokaklarının anlık hız,
       serbest akış hızı ve `jamFactor (0..10)` verisini çeker.
     - TomTom Flow API İzmir'in ana koridor noktalarındaki akış segmentlerini çeker.
  2. Saatlik Snapshot (`data/traffic_snapshots/{day_type}_{hour:02d}.json`):
     - Çekilen sokak bazlı trafik verisi gün tipi ve saate göre kaydedilir; böylece gece
       test yaparken bile daha önce kaydedilmiş gerçek 08:00 sokak trafiği kullanılır.
  3. İBB İZUM Resmi Açık Veri Kalibrasyonu (`data/izum_calibrated_profile.json`):
     - Canlı anahtar veya o saatin snapshot'ı yoksa (veya snapshot kapsamı dışındaki
       ara sokaklarda) 72.967 resmi İZUM ölçümünden çıkarılan saatlik/cadde bazlı profil devreye girer.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import json
import math
import os
import urllib.parse
import urllib.request
from typing import Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SNAPSHOT_DIR = os.path.join(ROOT, "data", "traffic_snapshots")

# Kentsel İzmir sınır kutusu (west, south, east, north)
IZMIR_BBOX = (26.85, 38.20, 27.40, 38.56)

# TomTom yedek örnekleme noktaları (ana İzmir koridorları)
TOMTOM_PROBES: Tuple[Tuple[str, float, float], ...] = (
    ("Akçay Cd. Gaziemir", 38.3320, 27.1365),
    ("Yeşildere Cd.", 38.3965, 27.1445),
    ("Şirinyer Menderes Cd.", 38.3895, 27.1550),
    ("Buca Doğuş Cd.", 38.3720, 27.1945),
    ("DEÜ Doğu Çevreyolu", 38.3665, 27.2135),
    ("Konak M.Kemal Sahil", 38.4120, 27.1190),
    ("Altınyol Bayraklı", 38.4560, 27.1635),
    ("Ankara Cd. Bornova", 38.4525, 27.2040),
    ("Anadolu Cd. Karşıyaka", 38.4680, 27.1120),
    ("Yeşillik Cd. Karabağlar", 38.3740, 27.1345),
    ("Çevreyolu Balçova", 38.3830, 27.0650),
    ("Çevreyolu Işıkkent", 38.4310, 27.2260),
)

_CELL_DEG = 0.003  # ~300 m mekansal ızgara hücresi
_MEM_CACHE: Dict[Tuple[str, int], Tuple[Optional["TrafficOverlay"], str]] = {}


def _load_dotenv() -> Dict[str, str]:
    """Proje kökündeki .env dosyasından (varsa) anahtarları okur."""
    env_path = os.path.join(ROOT, ".env")
    out: Dict[str, str] = {}
    if not os.path.exists(env_path):
        return out
    try:
        with open(env_path, encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        pass
    return out


def get_api_key(name: str) -> str:
    """Önce ortam değişkenine, yoksa .env dosyasına bakar."""
    val = os.environ.get(name, "").strip()
    if val:
        return val
    return _load_dotenv().get(name, "").strip()


class TrafficOverlay:
    """Sokak bazlı hız/sıkışıklık noktalarını O(1) ızgara aramasıyla OSM kenarlarına eşler."""

    def __init__(self, points: List[Tuple[float, float, float, float]], provider: str = "HERE") -> None:
        # her kayıt: (lat, lon, traffic_multiplier, heavy_prob)
        self.points = points
        self.provider = provider
        self._grid: Dict[Tuple[int, int], List[Tuple[float, float, float, float]]] = defaultdict(list)
        for pt in points:
            cx = int(pt[0] / _CELL_DEG)
            cy = int(pt[1] / _CELL_DEG)
            self._grid[(cx, cy)].append(pt)

    def __len__(self) -> int:
        return len(self.points)

    def lookup(self, lat: Optional[float], lon: Optional[float],
               max_dist_m: float = 220.0) -> Optional[Tuple[float, float]]:
        """Verilen (lat, lon) kenar orta noktasına en yakın canlı trafik ölçümünü döndürür."""
        if lat is None or lon is None or not self.points:
            return None
        cx, cy = int(lat / _CELL_DEG), int(lon / _CELL_DEG)
        kx = 111_320.0 * math.cos(math.radians(lat))
        best_d = max_dist_m
        best_val: Optional[Tuple[float, float]] = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for pla, plo, mult, hprob in self._grid.get((cx + dx, cy + dy), ()):
                    d = math.hypot((pla - lat) * 110_540.0, (plo - lon) * kx)
                    if d < best_d:
                        best_d = d
                        best_val = (mult, hprob)
        return best_val


def fetch_here_flow(api_key: str,
                    bbox: Tuple[float, float, float, float] = IZMIR_BBOX,
                    timeout: int = 20) -> List[Tuple[float, float, float, float]]:
    """HERE Traffic API v7 üzerinden tüm İzmir sokaklarının anlık akış verisini çeker."""
    west, south, east, north = bbox
    params = urllib.parse.urlencode({
        "in": f"bbox:{west},{south},{east},{north}",
        "locationReferencing": "shape",
        "apiKey": api_key,
    })
    url = f"https://data.traffic.hereapi.com/v7/flow?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "tinaztepe-routing-agent/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    points: List[Tuple[float, float, float, float]] = []
    for item in data.get("results", ()):
        flow = item.get("currentFlow", {})
        speed = float(flow.get("speedUncapped") or flow.get("speed") or 0.0)
        free_flow = float(flow.get("freeFlow") or 0.0)
        jam = float(flow.get("jamFactor") or 0.0)  # 0..10
        if speed <= 0.5 or free_flow <= 0.5:
            if jam >= 9.5:
                mult, hprob = 2.5, 0.85
            else:
                continue
        else:
            mult = max(1.0, min(2.5, free_flow / speed))
            hprob = max(0.05, min(0.85, jam / 10.0))

        links = item.get("location", {}).get("shape", {}).get("links", ())
        for link in links:
            pts = link.get("points", ())
            # Çok sık noktaları seyrelt (hafıza ve hız için)
            step = max(1, len(pts) // 6)
            for p in pts[::step]:
                la, lo = p.get("lat"), p.get("lng")
                if la is not None and lo is not None:
                    points.append((round(float(la), 5), round(float(lo), 5),
                                   round(mult, 3), round(hprob, 3)))
    return points


def fetch_tomtom_flow(api_key: str, timeout: int = 15) -> List[Tuple[float, float, float, float]]:
    """TomTom Traffic Flow API üzerinden İzmir ana koridor segmentlerinin anlık hızını çeker."""
    points: List[Tuple[float, float, float, float]] = []
    for _, lat, lon in TOMTOM_PROBES:
        url = (
            "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/12/json?"
            + urllib.parse.urlencode({"point": f"{lat},{lon}", "key": api_key})
        )
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "tinaztepe-routing-agent/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8")).get("flowSegmentData", {})
        except Exception:
            continue
        cur = float(payload.get("currentSpeed") or 0.0)
        free = float(payload.get("freeFlowSpeed") or 0.0)
        if cur <= 1.0 or free <= 1.0:
            continue
        mult = max(1.0, min(2.5, free / cur))
        hprob = max(0.05, min(0.85, (mult - 1.0) / 1.5))
        coords = payload.get("coordinates", {}).get("coordinate", ())
        for c in coords:
            la, lo = c.get("latitude"), c.get("longitude")
            if la is not None and lo is not None:
                points.append((round(float(la), 5), round(float(lo), 5),
                               round(mult, 3), round(hprob, 3)))
    return points


def snapshot_path(day_type: str, hour: int) -> str:
    norm_day = "weekday" if day_type == "weekday" else "weekend"
    return os.path.join(SNAPSHOT_DIR, f"{norm_day}_{int(hour) % 24:02d}.json")


def save_snapshot(points: List[Tuple[float, float, float, float]],
                  day_type: str, hour: int, provider: str) -> str:
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    path = snapshot_path(day_type, hour)
    payload = {
        "provider": provider,
        "day_type": "weekday" if day_type == "weekday" else "weekend",
        "hour": int(hour) % 24,
        "captured_at": datetime.now().isoformat(timespec="seconds"),
        "count": len(points),
        "points": points,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    _MEM_CACHE.pop((payload["day_type"], payload["hour"]), None)
    return path


def load_snapshot(day_type: str, hour: int) -> Optional[TrafficOverlay]:
    path = snapshot_path(day_type, hour)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        pts = [tuple(p) for p in data.get("points", ())]
        if not pts:
            return None
        return TrafficOverlay(pts, provider=f"{data.get('provider', 'Live')} Snapshot ({data.get('captured_at', '')[:10]})")
    except (OSError, ValueError, TypeError):
        return None


def capture_live_snapshot(day_type: Optional[str] = None,
                          hour: Optional[int] = None) -> Tuple[Optional[TrafficOverlay], str]:
    """HERE veya TomTom üzerinden anlık İzmir trafiğini çekip snapshot olarak kaydeder."""
    now = datetime.now()
    eff_day = day_type or ("weekend" if now.weekday() >= 5 else "weekday")
    eff_hour = int(now.hour if hour is None else hour) % 24

    here_key = get_api_key("HERE_API_KEY")
    if here_key:
        pts = fetch_here_flow(here_key)
        if pts:
            save_snapshot(pts, eff_day, eff_hour, "HERE Traffic v7")
            ov = TrafficOverlay(pts, provider="HERE Traffic v7 Canlı")
            _MEM_CACHE[(eff_day, eff_hour)] = (ov, ov.provider)
            return ov, ov.provider

    tt_key = get_api_key("TOMTOM_API_KEY")
    if tt_key:
        pts = fetch_tomtom_flow(tt_key)
        if pts:
            save_snapshot(pts, eff_day, eff_hour, "TomTom Flow")
            ov = TrafficOverlay(pts, provider="TomTom Flow Canlı")
            _MEM_CACHE[(eff_day, eff_hour)] = (ov, ov.provider)
            return ov, ov.provider

    return None, "API anahtarı tanımlı değil"


def get_traffic_overlay(day_type: str, hour: int,
                        allow_live_fetch: bool = True) -> Tuple[Optional[TrafficOverlay], str]:
    """Sorgulanan gün ve saat için varsa canlı veya kayıtlı sokak bazlı trafik katmanını döndürür."""
    norm_day = "weekday" if day_type == "weekday" else "weekend"
    h = int(hour) % 24
    cache_key = (norm_day, h)
    if cache_key in _MEM_CACHE:
        return _MEM_CACHE[cache_key]

    # 1) Kayıtlı snapshot varsa yükle
    snap = load_snapshot(norm_day, h)
    if snap is not None:
        res = (snap, f"{snap.provider} + İBB İZUM")
        _MEM_CACHE[cache_key] = res
        return res

    # 2) API anahtarı varsa ve sorgulanan saat şu anki saate eşitse otomatik canlı çek
    if allow_live_fetch and (get_api_key("HERE_API_KEY") or get_api_key("TOMTOM_API_KEY")):
        now = datetime.now()
        now_day = "weekend" if now.weekday() >= 5 else "weekday"
        if now_day == norm_day and now.hour == h:
            try:
                ov, label = capture_live_snapshot(norm_day, h)
                if ov is not None:
                    res = (ov, f"{label} + İBB İZUM")
                    _MEM_CACHE[cache_key] = res
                    return res
            except Exception:
                pass

    res = (None, "İBB İZUM Resmi Açık Veri Kalibrasyonu (72.967 ölçüm)")
    _MEM_CACHE[cache_key] = res
    return res
