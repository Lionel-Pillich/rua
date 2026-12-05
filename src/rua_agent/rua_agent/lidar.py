"""LiDAR proximity sensor source: distance bands slow down the next motion, and the nearest band stops a running one.

A demonstration proximity source (not a rated safety function), mirroring the three-zone
detection from lidar-proximity-alert-system (SLAMTEC RPLIDAR C1, 2-point background filtering).
Behind `LidarMonitor` sits a source returning `(ranges_m, angles_rad, age_s)` or a direct
distance reading: `RplidarSource` (rplidarc1 serial), `RosLidarSource` (LaserScan), or `MockLidarSource`.
"""

import asyncio
import math
import threading
import time
from pathlib import Path

import numpy as np

from .scene import HarnessError

DEFAULT_ZONES = (
    ("CRITICAL", 0.30, 0.0),   # <= 30 cm: stop running motion and block new ones
    ("NEAR", 0.48, 0.35),      # 30..48 cm: slow down to 35 %
    ("FAR", 0.60, 0.65),       # 48..60 cm: slow down to 65 %
)
N_BINS = 720
FRESH_S = 0.5
CHANGE_M = 0.12
BACKGROUND_TOL_M = 0.055


def classify_distance(distance_m, zones=DEFAULT_ZONES):
    """Return `(band, speed_scale)` for `distance_m` (None -> clear, scale 1.0)."""
    if distance_m is None or not math.isfinite(distance_m):
        return None, 1.0
    for name, radius_m, scale in sorted(zones, key=lambda z: z[1]):
        if distance_m <= radius_m:
            return name, float(scale)
    return None, 1.0


def load_background(path):
    """Load `background.npz` (`baseline`, `cloud`, `bins`, `version`) written by lidar_three_zone_alarm.py."""
    p = Path(path)
    with np.load(p, allow_pickle=False) as b:
        if int(b["version"]) != 1:
            raise ValueError(f"unsupported lidar background version {int(b['version'])}")
        ref = np.asarray(b["baseline"], dtype=float)
        cloud = np.asarray(b["cloud"], dtype=float)
        bins = int(b["bins"])
        if ref.shape != (bins,) or cloud.ndim != 2 or cloud.shape[1] != 2 or not len(cloud) or not np.isfinite(cloud).all():
            raise ValueError("invalid lidar background arrays")
    return ref, cloud


def detect_intrusion(ranges_m, angles_rad, baseline=None, background_cloud=None, max_range=0.60,
                     change_tol=CHANGE_M, background_tol=BACKGROUND_TOL_M):
    """Nearest non-background return within `max_range` (m), or None when clear."""
    rr = np.asarray(ranges_m, dtype=float)
    aa = np.asarray(angles_rad, dtype=float)
    candidates = np.isfinite(rr) & (rr > 0) & (rr <= max_range)
    if not candidates.any():
        return None
    if baseline is None and background_cloud is None:
        return float(np.min(rr[candidates]))

    indices = np.flatnonzero(candidates)
    matched = np.zeros(len(rr), dtype=bool)
    if background_cloud is not None and len(background_cloud):
        local = np.column_stack((rr[indices] * np.cos(aa[indices]), rr[indices] * np.sin(aa[indices])))
        for j in range(0, len(indices), 32):
            q = local[j:j + 32]
            dist2 = np.sum((q[:, None, :] - background_cloud[None, :, :]) ** 2, axis=2)
            matched[indices[j:j + 32]] = np.min(dist2, axis=1) <= background_tol ** 2

    if baseline is not None and len(baseline) == len(rr):
        known = np.isfinite(baseline)
        new = candidates & ~matched & known & (rr < baseline - change_tol)
        unk = candidates & ~matched & ~known
        hits = new | unk
    else:
        hits = candidates & ~matched
    return float(np.min(rr[hits])) if hits.any() else None


class MockLidarSource:
    """In-memory LiDAR source for simulation and offline tests."""

    def __init__(self, distance_m=None):
        self._lock = threading.Lock()
        self._distance = distance_m
        self._updated = time.monotonic()

    def set_distance(self, distance_m):
        with self._lock:
            self._distance = None if distance_m is None else float(distance_m)
            self._updated = time.monotonic()

    def reading(self):
        with self._lock:
            return self._distance, time.monotonic() - self._updated, None

    def close(self):
        pass


class RplidarSource:
    """SLAMTEC RPLIDAR C1 serial source (`rplidarc1`), matching lidar_three_zone_alarm.py."""

    def __init__(self, port="COM6", baudrate=460800, background_path=None, max_range=0.60,
                 change_tol=CHANGE_M, background_tol=BACKGROUND_TOL_M, fresh_s=FRESH_S):
        self.port, self.baudrate = port, int(baudrate)
        self.max_range, self.change_tol, self.background_tol, self.fresh_s = float(max_range), float(change_tol), float(background_tol), float(fresh_s)
        self.baseline, self.background_cloud = load_background(background_path) if background_path else (None, None)
        self._n = len(self.baseline) if self.baseline is not None else N_BINS
        self._angles = np.deg2rad(np.arange(self._n) * (360.0 / self._n))
        self._ranges = np.full(self._n, np.nan)
        self._timestamps = np.zeros(self._n)
        self._last = 0.0
        self._error = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self):
        try:
            asyncio.run(self._scan())
        except Exception as exc:
            with self._lock:
                self._error = repr(exc)

    async def _scan(self):
        from rplidarc1 import RPLidar  # optional hardware dependency
        lidar = RPLidar(self.port, self.baudrate)

        async def consume():
            while not self._stop.is_set():
                try:
                    s = await asyncio.wait_for(lidar.output_queue.get(), 0.2)
                except asyncio.TimeoutError:
                    continue
                a, r = s.get("a_deg"), s.get("d_mm")
                if a is None or not np.isfinite(a):
                    continue
                idx = int((a % 360.0) * (self._n / 360.0)) % self._n
                now = time.monotonic()
                valid = r is not None and np.isfinite(r) and r > 0
                with self._lock:
                    self._last = now
                    self._timestamps[idx] = now
                    self._ranges[idx] = r / 1000.0 if valid else np.nan
            lidar.stop_event.set()

        try:
            async with asyncio.TaskGroup() as tg:
                tg.create_task(consume())
                tg.create_task(lidar.simple_scan(make_return_dict=False))
        finally:
            lidar.stop_event.set()
            lidar.reset()

    def reading(self):
        now = time.monotonic()
        with self._lock:
            rr, tt, latest, err = self._ranges.copy(), self._timestamps.copy(), self._last, self._error
        if err or latest <= 0:
            return None, None if latest <= 0 else now - latest, err or "no scan received yet"
        age = now - latest
        if age > self.fresh_s:
            return None, age, f"stale scan ({age:.2f} s)"
        rr[now - tt >= self.fresh_s] = np.nan
        dist = detect_intrusion(rr, self._angles, self.baseline, self.background_cloud,
                                max_range=self.max_range, change_tol=self.change_tol,
                                background_tol=self.background_tol)
        return dist, age, None

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2.0)


class RosLidarSource:
    """ROS 2 `sensor_msgs/msg/LaserScan` source."""

    def __init__(self, node, topic="/scan", background_path=None, max_range=0.60,
                 change_tol=CHANGE_M, background_tol=BACKGROUND_TOL_M, fresh_s=FRESH_S):
        from sensor_msgs.msg import LaserScan
        self.topic = topic
        self.max_range, self.change_tol, self.background_tol, self.fresh_s = float(max_range), float(change_tol), float(background_tol), float(fresh_s)
        self.baseline, self.background_cloud = load_background(background_path) if background_path else (None, None)
        self._lock = threading.Lock()
        self._msg = None
        self._last = 0.0
        node.create_subscription(LaserScan, topic, self._on_scan, 1)

    def _on_scan(self, msg):
        with self._lock:
            self._msg = msg
            self._last = time.monotonic()

    def reading(self):
        now = time.monotonic()
        with self._lock:
            msg, latest = self._msg, self._last
        if msg is None:
            return None, None, f"no scan on {self.topic}"
        age = now - latest
        if age > self.fresh_s:
            return None, age, f"stale scan on {self.topic} ({age:.2f} s)"
        rr = np.asarray(msg.ranges, dtype=float)
        rr[(rr < msg.range_min) | (rr > msg.range_max)] = np.nan
        angles = msg.angle_min + np.arange(len(rr)) * msg.angle_increment
        dist = detect_intrusion(rr, angles, self.baseline, self.background_cloud,
                                max_range=self.max_range, change_tol=self.change_tol,
                                background_tol=self.background_tol)
        return dist, age, None

    def close(self):
        pass


class LidarMonitor:
    """Wraps a LiDAR source: exposes status/speed_scale and optionally calls `on_stop` on CRITICAL."""

    def __init__(self, source, zones=DEFAULT_ZONES, stop_on_critical=True, on_stop=None, poll_s=0.05):
        self.source = source
        self.zones = tuple((str(n), float(r), float(s)) for n, r, s in zones)
        self.stop_on_critical = bool(stop_on_critical)
        self._on_stop = on_stop
        self._poll_s = float(poll_s)
        self._stop_triggered = False
        self._stop_ev = threading.Event()
        self._watch_thread = None
        if self.stop_on_critical and self._on_stop is not None:
            self._watch_thread = threading.Thread(target=self._watch, daemon=True)
            self._watch_thread.start()

    def _watch(self):
        while not self._stop_ev.wait(self._poll_s):
            st = self.status()
            if st["band"] == "CRITICAL":
                if not self._stop_triggered:
                    self._stop_triggered = True
                    try:
                        self._on_stop()
                    except Exception:
                        pass
            else:
                self._stop_triggered = False

    def status(self):
        dist, age, err = self.source.reading()
        band, scale = classify_distance(dist, self.zones)
        return {
            "ok": err is None,
            "distance_m": None if dist is None else round(float(dist), 4),
            "band": band,
            "speed_scale": scale,
            "age_s": None if age is None else round(float(age), 3),
            "error": err,
        }

    def speed_scale(self):
        st = self.status()
        if st["band"] == "CRITICAL" or st["speed_scale"] <= 0:
            raise HarnessError(f"lidar proximity CRITICAL ({st['distance_m'] * 100:.1f} cm): motion blocked until clear")
        return st["speed_scale"]

    def close(self):
        self._stop_ev.set()
        if self._watch_thread is not None:
            self._watch_thread.join(timeout=1.0)
        self.source.close()


def build_lidar_monitor(cfg, ros_node=None, on_stop=None, cfg_dir=None):
    """Build a `LidarMonitor` from `cfg['lidar']`, or return None when disabled."""
    lc = (cfg or {}).get("lidar") or {}
    backend = lc.get("backend", "none")
    if not backend or backend == "none":
        return None
    zones = tuple(tuple(z) for z in lc.get("zones", DEFAULT_ZONES))
    max_range = max(r for _, r, _ in zones)
    bg = lc.get("background")
    if bg and not Path(bg).is_absolute() and cfg_dir is not None:
        bg = str(Path(cfg_dir) / bg)
    kw = {
        "max_range": max_range,
        "change_tol": lc.get("change_tol_m", CHANGE_M),
        "background_tol": lc.get("background_tol_m", BACKGROUND_TOL_M),
        "fresh_s": lc.get("fresh_s", FRESH_S),
    }
    if backend == "rplidar":
        src = RplidarSource(port=lc.get("port", "COM6"), baudrate=lc.get("baudrate", 460800), background_path=bg, **kw)
    elif backend == "ros":
        if ros_node is None:
            raise HarnessError("lidar backend 'ros' requires an active ROS node")
        src = RosLidarSource(ros_node, topic=lc.get("topic", "/scan"), background_path=bg, **kw)
    elif backend == "mock":
        src = MockLidarSource(distance_m=lc.get("distance_m"))
    else:
        raise HarnessError(f"lidar backend must be rplidar, ros, mock or none, not {backend!r}")
    return LidarMonitor(src, zones=zones, stop_on_critical=lc.get("stop_on_critical", True), on_stop=on_stop)
