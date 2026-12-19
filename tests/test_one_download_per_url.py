"""One url is downloaded by one writer at a time, whoever asks.

App tracker `bugs/civitai-model-re-download-inside-run-fails`, measured on the
Linux SSH test machine, 2026-12-19: a run was fetching its missing checkpoint
inside its prompt when a prefetch of the same file started for the next queued
run. Both appended to one `.part` file; the prefetch renamed it away first, the
run failed with "Download produced no data", and the prefetch's file failed its
hash. The node already waited for a running prefetch; nothing made a prefetch
wait for a running node. `fetch.download_file` now holds a per-url lock.
"""

import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import fetch


def _recording_download(monkeypatch, hold_seconds=0.3):
    """Replace the transfer with one that records how many run at once."""
    state = {"inside": 0, "most": 0, "calls": 0}
    guard = threading.Lock()

    def fake(url, dir, **_kwargs):
        with guard:
            state["inside"] += 1
            state["calls"] += 1
            state["most"] = max(state["most"], state["inside"])
        time.sleep(hold_seconds)
        with guard:
            state["inside"] -= 1
        return os.path.join(dir, "model.safetensors")

    monkeypatch.setattr(fetch, "_download_file", fake)
    monkeypatch.setattr(fetch, "ensure_model_extension", lambda p: p)
    return state


def test_a_second_request_for_a_url_being_downloaded_waits_for_the_first(monkeypatch, tmp_path):
    state = _recording_download(monkeypatch)
    url = "https://civitai.com/api/download/models/128713?type=Model"
    threads = [threading.Thread(target=fetch.download_file, args=(url, str(tmp_path))) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert state["calls"] == 2
    assert state["most"] == 1


def test_two_different_urls_still_download_at_once(monkeypatch, tmp_path):
    state = _recording_download(monkeypatch)
    threads = [
        threading.Thread(target=fetch.download_file, args=(f"https://example.test/{n}.safetensors", str(tmp_path)))
        for n in ("a", "b")
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert state["most"] == 2


def test_the_waiter_still_hears_its_own_stop(monkeypatch, tmp_path):
    _recording_download(monkeypatch, hold_seconds=1.0)
    monkeypatch.setattr(fetch, "DOWNLOAD_LOCK_POLL_SECONDS", 0.05)
    url = "https://example.test/stop.safetensors"
    first = threading.Thread(target=fetch.download_file, args=(url, str(tmp_path)))
    first.start()
    time.sleep(0.1)

    class Stopped(Exception):
        pass

    def stop():
        raise Stopped()

    outcome = []

    def second():
        with fetch.own_interrupt_check(stop):
            try:
                fetch.download_file(url, str(tmp_path))
                outcome.append("downloaded")
            except Stopped:
                outcome.append("stopped")

    started = time.time()
    waiter = threading.Thread(target=second)
    waiter.start()
    waiter.join(5)
    first.join(5)
    assert outcome == ["stopped"]
    assert time.time() - started < 0.9


def test_the_lock_is_released_when_the_download_fails(monkeypatch, tmp_path):
    def failing(url, dir, **_kwargs):
        raise RuntimeError("no network")

    monkeypatch.setattr(fetch, "_download_file", failing)
    url = "https://example.test/fails.safetensors"
    for _ in range(2):
        try:
            fetch.download_file(url, str(tmp_path))
        except RuntimeError:
            pass
    assert fetch._download_lock_for(url).acquire(blocking=False)
    fetch._download_lock_for(url).release()
