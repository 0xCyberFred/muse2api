"""Continuous generation scheduling tests with all Muse calls mocked."""
from __future__ import annotations

from unittest.mock import Mock

import pytest

import app
from continuous_video import ContinuousVideoError, VideoSegment, make_storyboard


@pytest.fixture
def continuous_runner(monkeypatch):
    account = {
        "id": "account-1",
        "cookies": {"hatch_sess": "fixture-cookie"},
        "cookies_exp": {},
        "proxy": {"server": "http://proxy.example:8080"},
    }
    monkeypatch.setattr(app.store, "accounts", [account])

    calls = {"account_acquire": 0, "account_release": [], "slot_acquire": 0,
             "slot_release": 0, "proxy_bind": [], "proxy_clear": 0,
             "generation": [], "frame": [], "mark": []}

    def acquire_account(timeout=None):
        calls["account_acquire"] += 1
        return account

    def release_account(account_id):
        calls["account_release"].append(account_id)

    def acquire_slot(timeout=None):
        calls["slot_acquire"] += 1
        return True

    def release_slot():
        calls["slot_release"] += 1

    def generate(cookies, prompt, **kwargs):
        calls["generation"].append({"cookies": cookies, "prompt": prompt, **kwargs})
        index = len(calls["generation"])
        return {"path": f"/fixture/segment-{index}.mp4",
                "filename": f"segment-{index}.mp4", "size": 10, "kind": "video"}

    monkeypatch.setattr(app.ACCOUNT_POOL, "acquire", acquire_account)
    monkeypatch.setattr(app.ACCOUNT_POOL, "release", release_account)
    monkeypatch.setattr(app.GEN_LOCK, "acquire", acquire_slot)
    monkeypatch.setattr(app.GEN_LOCK, "release", release_slot)
    monkeypatch.setattr(app, "_bind_account_proxy",
                        lambda value: calls["proxy_bind"].append(value["id"]))
    monkeypatch.setattr(app, "_clear_account_proxy",
                        lambda: calls.__setitem__("proxy_clear", calls["proxy_clear"] + 1))
    monkeypatch.setattr(app, "_renew_and_persist", lambda account_id, **_: account)
    monkeypatch.setattr(app.engine, "start", lambda: None)
    monkeypatch.setattr(app.engine, "generate", generate)
    monkeypatch.setattr(app.engine, "close_current_page", lambda: None)
    monkeypatch.setattr(app, "_sync_cookies", lambda account_id: None)
    monkeypatch.setattr(app.store, "mark",
                        lambda account_id, ok, note="": calls["mark"].append((account_id, ok, note)))
    monkeypatch.setattr(app, "probe_video",
                        lambda path: {"duration": 10, "width": 320, "height": 240, "audio": False})

    def extract_frame(path, duration=None):
        calls["frame"].append((path, duration))
        return "data:image/png;base64,frame"

    monkeypatch.setattr(app, "last_frame", extract_frame)
    monkeypatch.setattr(app, "assemble_video", lambda media_dir, segments, expected: {
        "filename": "joined.mp4", "size": 20, "kind": "video", "duration": expected,
    })
    return account, calls


@pytest.mark.parametrize("continuity,second_references", [
    ("last_frame", ["data:image/png;base64,frame", "reference"]),
    ("conversation", None),
])
def test_segments_share_account_and_thread(continuous_runner, continuity, second_references):
    account, calls = continuous_runner
    storyboard = make_storyboard([
        VideoSegment(prompt="Caller-defined first scene"),
        VideoSegment(prompt="Caller-defined second scene"),
    ])
    context = {"prompt": "Keep the subject consistent", "duration": 20,
               "continuity": continuity, "reference_mode": "reference"}

    result, account_id, completed = app._run_continuous_generation(
        context, storyboard, ["reference"], timeout=120)

    assert account_id == account["id"]
    assert result["filename"] == "joined.mp4"
    assert len(completed) == 2
    assert calls["account_acquire"] == 1
    assert calls["account_release"] == [account["id"]]
    assert calls["slot_acquire"] == calls["slot_release"] == 1
    assert calls["proxy_bind"] == [account["id"]]
    assert calls["proxy_clear"] == 1
    assert [call["account_id"] for call in calls["generation"]] == [account["id"], account["id"]]
    assert [call["reuse_thread"] for call in calls["generation"]] == [False, True]
    assert calls["generation"][0]["reference_images"] == ["reference"]
    assert calls["generation"][1].get("reference_images") == second_references
    if continuity == "last_frame":
        assert calls["frame"] == [("/fixture/segment-1.mp4", 10)]
    else:
        assert calls["frame"] == []


def test_auth_failure_keeps_segment_status_and_releases_leases(continuous_runner, monkeypatch):
    account, calls = continuous_runner
    storyboard = make_storyboard([
        VideoSegment(prompt="Caller-defined first scene"),
        VideoSegment(prompt="Caller-defined second scene"),
    ])
    context = {"prompt": "", "duration": 20,
               "continuity": "conversation", "reference_mode": "reference"}
    monkeypatch.setattr(app.engine, "generate",
                        Mock(side_effect=app.MuseAuthError("session expired")))

    with pytest.raises(ContinuousVideoError) as caught:
        app._run_continuous_generation(context, storyboard, [], timeout=120)

    assert caught.value.account_id == account["id"]
    assert [segment["status"] for segment in caught.value.segments] == ["failed", "pending"]
    assert calls["account_release"] == [account["id"]]
    assert calls["slot_acquire"] == calls["slot_release"] == 1
    assert calls["mark"] == [(account["id"], False, "session expired")]
