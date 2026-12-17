import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from unittest.mock import patch

from dev_settings import dev_settings
from fastapi.testclient import TestClient

from learnguard_backend.api.app import create_app
from learnguard_backend.services import oulad_signals


def test_health_reports_background_warmup(tmp_path):
    started, release = threading.Event(), threading.Event()

    def warm(_path):
        started.set()
        assert release.wait(5)

    with (
        patch("learnguard_backend.api.app.warm_oulad_cache", warm),
        TestClient(create_app(dev_settings(oulad_data_dir=str(tmp_path)))) as client,
    ):
        try:
            assert started.wait(5)
            response = client.get("/health")
            assert response.status_code == 200
            assert response.json()["dependencies"]["oulad_cache"] == "warming"
        finally:
            release.set()
        deadline = time.monotonic() + 5
        while client.get("/health").json()["dependencies"]["oulad_cache"] != "ready":
            assert time.monotonic() < deadline
            time.sleep(0.01)


def test_missing_oulad_does_not_prevent_startup(tmp_path):
    missing = tmp_path / "missing"
    with TestClient(create_app(dev_settings(oulad_data_dir=str(missing)))) as client:
        deadline = time.monotonic() + 5
        while True:
            health = client.get("/health")
            assert health.status_code == 200
            if health.json()["dependencies"]["oulad_cache"] == "unavailable":
                break
            assert time.monotonic() < deadline
            time.sleep(0.01)
        response = client.get("/predictions/AAA/2014J/0123456789abcdef/activity")
        assert response.status_code == 503
        assert "oulad_data_not_configured" in response.json()["detail"]


def test_warmup_populates_presentation_cache(tmp_path):
    (tmp_path / "studentInfo.csv").write_text(
        "code_module,code_presentation,id_student\nAAA,2014J,1\nBBB,2014J,2\n"
    )
    for name in ("studentVle.csv", "assessments.csv", "studentAssessment.csv"):
        (tmp_path / name).write_text("")
    oulad_signals._presentation.cache_clear()
    oulad_signals.warm_oulad_cache(str(tmp_path))
    before = oulad_signals._presentation.cache_info()
    oulad_signals.compute_signals(str(tmp_path), [("AAA", "2014J", "x")], 27)
    after = oulad_signals._presentation.cache_info()
    assert before.currsize == 2
    assert after.hits == before.hits + 1


def test_simultaneous_signal_load_is_single_flight(tmp_path):
    oulad_signals._presentation.cache_clear()
    oulad_signals._submissions.cache_clear()
    started, release = threading.Event(), threading.Event()
    original = oulad_signals._presentation.__wrapped__
    calls = []

    def slow(*args):
        calls.append(1)
        started.set()
        assert release.wait(5)
        return original(*args)

    with (
        patch.object(oulad_signals, "_presentation", lru_cache(maxsize=None)(slow)),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        first = pool.submit(oulad_signals.compute_signals, str(tmp_path), [("AAA", "2014J", "x")], 27)
        assert started.wait(5)
        second = pool.submit(oulad_signals.compute_signals, str(tmp_path), [("AAA", "2014J", "x")], 27)
        release.set()
        first.result()
        second.result()
    assert len(calls) == 1
