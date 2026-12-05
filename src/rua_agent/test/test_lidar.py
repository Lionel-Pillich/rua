"""Offline tests for the LiDAR proximity sensor source (lidar.py)."""

import time
from pathlib import Path

import numpy as np
import pytest

from rua_agent.lidar import (
    LidarMonitor,
    MockLidarSource,
    build_lidar_monitor,
    classify_distance,
    detect_intrusion,
    load_background,
)
from rua_agent.scene import HarnessError


def test_classify_distance_bands():
    assert classify_distance(None) == (None, 1.0)
    assert classify_distance(0.80) == (None, 1.0)
    assert classify_distance(0.55) == ("FAR", 0.65)
    assert classify_distance(0.40) == ("NEAR", 0.35)
    assert classify_distance(0.25) == ("CRITICAL", 0.0)


def test_detect_intrusion_filters_background_and_finds_nearest():
    n = 720
    angles = np.deg2rad(np.arange(n) * 0.5)
    baseline = np.full(n, 0.50)
    cloud = np.column_stack((baseline * np.cos(angles), baseline * np.sin(angles)))

    # Static scene matches baseline -> clear
    assert detect_intrusion(baseline.copy(), angles, baseline=baseline, background_cloud=cloud) is None

    # Closer object at bin 10 (0.35 m < 0.50 - 0.12) -> detected at 0.35 m
    ranges = baseline.copy()
    ranges[10] = 0.35
    assert detect_intrusion(ranges, angles, baseline=baseline, background_cloud=cloud) == pytest.approx(0.35)

    # Unknown baseline bin within max_range and outside cloud -> detected
    baseline_unk = baseline.copy()
    baseline_unk[20] = np.nan
    ranges_unk = baseline.copy()
    ranges_unk[20] = 0.25
    assert detect_intrusion(ranges_unk, angles, baseline=baseline_unk, background_cloud=cloud) == pytest.approx(0.25)


def test_load_shipped_background():
    bg_path = Path(__file__).resolve().parents[1] / "config" / "lidar" / "background.npz"
    ref, cloud = load_background(bg_path)
    assert ref.shape == (720,)
    assert cloud.ndim == 2 and cloud.shape[1] == 2 and len(cloud) > 0


def test_monitor_scales_speed_blocks_and_stops_on_critical():
    stops = []
    src = MockLidarSource(distance_m=0.55)
    mon = LidarMonitor(src, stop_on_critical=True, on_stop=lambda: stops.append(1), poll_s=0.01)
    try:
        assert mon.status()["band"] == "FAR"
        assert mon.speed_scale() == pytest.approx(0.65)

        src.set_distance(0.40)
        assert mon.status()["band"] == "NEAR"
        assert mon.speed_scale() == pytest.approx(0.35)

        src.set_distance(0.20)
        with pytest.raises(HarnessError, match="CRITICAL"):
            mon.speed_scale()
        time.sleep(0.05)
        assert len(stops) == 1

        # Clearing and re-entering CRITICAL triggers stop once per entry
        src.set_distance(0.80)
        time.sleep(0.03)
        assert mon.speed_scale() == 1.0
        src.set_distance(0.15)
        time.sleep(0.05)
        assert len(stops) == 2
    finally:
        mon.close()


def test_build_lidar_monitor():
    assert build_lidar_monitor({}) is None
    assert build_lidar_monitor({"lidar": {"backend": "none"}}) is None
    mon = build_lidar_monitor({"lidar": {"backend": "mock", "distance_m": 0.45, "stop_on_critical": False}})
    assert mon is not None
    assert mon.status()["band"] == "NEAR"
    mon.close()
