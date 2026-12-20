"""Milestone 3: the background job runner (one job at a time, progress, crashes, server restarts)."""

import threading
import time

from clipit import jobs
from clipit.errors import FriendlyError

VIDEO = "0123456789ab"


def wait_until_finished(name: str, store, video_id: str = VIDEO) -> dict:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        record = jobs.read_job(video_id, name, store)
        if record and record["status"] in ("done", "error"):
            return record
        time.sleep(0.01)
    raise AssertionError(f"job {name} never finished")


def test_starting_a_running_job_again_does_not_run_it_twice(store):
    release, calls = threading.Event(), []

    def work(report):
        calls.append(1)
        report(0.5, "Halfway")
        release.wait(5)
        return "All done"

    first = jobs.start_job(VIDEO, "track", work, store)
    assert first["status"] == "queued" and first["started_at"] is None
    second = jobs.start_job(VIDEO, "track", work, store)  # a double click
    assert second["status"] in ("queued", "running")
    assert jobs.read_job(VIDEO, "track", store)["error"] is None  # really running, not "interrupted"
    release.set()
    done = wait_until_finished("track", store)
    assert (done["status"], done["progress"], done["message"]) == ("done", 1.0, "All done")
    assert done["started_at"] and done["finished_at"]
    assert calls == [1]

    # Once finished, it can be started again.
    jobs.start_job(VIDEO, "track", lambda report: "Again", store)
    assert wait_until_finished("track", store)["message"] == "Again"


def test_only_one_job_runs_at_a_time(store):
    release = threading.Event()
    jobs.start_job(VIDEO, "track", lambda report: release.wait(5) and "first", store)
    jobs.start_job(VIDEO, "debug", lambda report: "second", store)
    time.sleep(0.05)
    assert jobs.read_job(VIDEO, "debug", store)["status"] == "queued"  # waits for the first one
    release.set()
    assert wait_until_finished("track", store)["message"] == "first"
    assert wait_until_finished("debug", store)["message"] == "second"


def test_a_friendly_error_is_shown_as_written(store, monkeypatch):
    monkeypatch.setattr(jobs, "RUN_INLINE", True)

    def work(report):
        raise FriendlyError("The video has no frames we can decode.")

    record = jobs.start_job(VIDEO, "track", work, store)
    assert record["status"] == "error" and record["error"] == "The video has no frames we can decode."
    assert record["finished_at"] and not jobs.is_active(VIDEO, "track")


def test_any_other_crash_is_recorded_without_its_details(store, monkeypatch):
    # Crash messages can contain ffmpeg output or server file paths, and job records are public.
    monkeypatch.setattr(jobs, "RUN_INLINE", True)

    def work(report):
        raise RuntimeError("ffmpeg failed: /Users/someone/clipit/storage/videos/abc/source.mp4: bad data")

    record = jobs.start_job(VIDEO, "track", work, store)
    assert record["status"] == "error" and record["error"] == jobs.CRASHED
    assert "/Users" not in str(record)
    assert record["finished_at"] and not jobs.is_active(VIDEO, "track")


def test_time_left_is_estimated_from_progress(store, monkeypatch):
    monkeypatch.setattr(jobs, "RUN_INLINE", True)
    monkeypatch.setattr(jobs, "MIN_SAVE_INTERVAL_S", 0.0)
    clock = [1000.0]
    monkeypatch.setattr(jobs.time, "monotonic", lambda: clock[0])
    seen = []

    def work(report):
        clock[0] += 30  # 25% done after 30 seconds...
        report(0.25, "A quarter")
        seen.append(jobs.read_job(VIDEO, "track", store))
        return "done"

    jobs.start_job(VIDEO, "track", work, store)
    assert seen[0]["eta_seconds"] == 90  # ...so about 90 seconds to go
    assert (seen[0]["progress"], seen[0]["message"]) == (0.25, "A quarter")


def test_a_job_left_running_by_a_stopped_server_says_interrupted(store):
    store.write_json(jobs.job_key(VIDEO, "track"), jobs._record("track", "running", "Finding players"))
    record = jobs.read_job(VIDEO, "track", store)
    assert (record["status"], record["error"]) == ("error", jobs.INTERRUPTED)
    assert store.read_json(jobs.job_key(VIDEO, "track"))["status"] == "error"  # saved, too
    assert jobs.read_job(VIDEO, "never-started", store) is None


def test_shutting_down_the_server_interrupts_a_running_job(store):
    started = threading.Event()

    def work(report):
        started.set()
        for _ in range(500):  # a long job that reports progress often, like the detection pass
            report(0.1, "Working")
            time.sleep(0.01)
        return "should not get here"

    jobs.start_job(VIDEO, "track", work, store)
    assert started.wait(5)
    jobs.stop_all()
    record = wait_until_finished("track", store)
    assert (record["status"], record["error"], record["message"]) == (
        "error",
        jobs.INTERRUPTED,
        jobs.INTERRUPTED,
    )
    # The next job started (the server is back up) runs normally.
    jobs.start_job(VIDEO, "track", lambda report: "fine", store)
    assert wait_until_finished("track", store)["message"] == "fine"
