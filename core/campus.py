"""DEÜ Tınaztepe Kampüsü kapıları: yol ağı, toplu taşıma ve planlayıcı için TEK doğruluk kaynağı.

Konumlar OpenStreetMap kapı/bariyer verisinden, hat-kapı eşleşmesi ESHOT GTFS durak sıralarından ve
shapes.txt güzergâhlarından çıkarılmıştır:

    AKTİF kapılar
      hukuk : Hukuk Fakültesi kapısı (OSM bariyerli kapı 38.3726, 27.1964). Doğuş Cd. / Beş Selviler
              tarafından girilir. Giren hatlar: 171, 277, 304, 353, 465, 470-472, 476, 490, 515, 676, 878
              (Beş Selviler -> Spor Salonu -> Kütüphane koridoru).
      ust   : OSM "DEÜ Merkez Yerleşkesi Doğu Kapısı" (38.3691, 27.2145), Mühendislik tarafı.
              "Kampüs Çıkış" durakları (41447, 41448) buradadır. Giren hatlar: 290, 390, 690.

    KAPALI kapı
      bati  : OSM "DEÜ Merkez Yerleşkesi Batı Kapısı" (38.3758, 27.1936), Buca Metrosu inşaatı nedeniyle
              kapalıdır. Yalnızca hat 412 ("Tınaztepe" durağı) bu kapıdan girdiği için 412 devre dışıdır.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class Gate:
    """Aktif kampüs girişi."""
    key: str
    label: str
    lat: float
    lon: float
    attach_radius_m: float  # Toplu taşımada bu yarıçaptaki duraklar kapıya yürüyerek bağlanır


@dataclass(frozen=True)
class ClosedGate:
    """Kapalı kampüs girişi (yol kenarları ve bu kapıdan giren hatlar devre dışı bırakılır)."""
    label: str
    lat: float
    lon: float
    radius_m: float


ACTIVE_GATES: Dict[str, Gate] = {
    "hukuk": Gate("hukuk", "Hukuk Fakültesi Kapısı (Doğuş Cd. / Beş Selviler)",
                  38.37262, 27.19635, 330.0),
    "ust": Gate("ust", "Üst Giriş - Doğu Kapısı (Mühendislik / Kampüs Çıkış)",
                38.36912, 27.21447, 100.0),
}

CLOSED_GATES: Dict[str, ClosedGate] = {
    "bati": ClosedGate("Batı Kapısı (Buca Metrosu inşaatı nedeniyle kapalı)",
                       38.37585, 27.19360, 150.0),
}

# Eski API uyumluluğu: "dogu" Hukuk tarafındaki (Buca Doğu) kapı olarak yorumlanır
GATE_ALIASES: Dict[str, str] = {"dogu": "hukuk", "doğu": "hukuk"}

CAMPUS_CENTER: Tuple[float, float] = (38.3702, 27.2054)  # harita merkezi


def dist_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """İki nokta arası yaklaşık mesafe (metre, eş dikdörtgensel yaklaşım)."""
    kx = 111_320.0 * math.cos(math.radians(lat1))
    return math.hypot((lat2 - lat1) * 110_540.0, (lon2 - lon1) * kx)


def in_closed_gate_zone(lat: float, lon: float) -> bool:
    """Nokta kapalı bir kapının yakınında mı?"""
    return any(dist_m(lat, lon, c.lat, c.lon) <= c.radius_m for c in CLOSED_GATES.values())


def resolve_gates(gate: str) -> List[str]:
    """'auto' -> tüm aktif kapılar; aksi halde tek kapı anahtarı (takma adlar çözülür)."""
    if gate == "auto":
        return list(ACTIVE_GATES.keys())
    key = GATE_ALIASES.get(gate, gate)
    if key not in ACTIVE_GATES:
        raise ValueError(f"Geçersiz kapı: {gate!r}. Seçenekler: 'auto', "
                         + ", ".join(repr(k) for k in ACTIVE_GATES))
    return [key]
