"""Exercise versioned video generation through the HTTP API with local media."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import threading
import time
from unittest.mock import Mock
import uuid

from fastapi.testclient import TestClient
import pytest

import app
from config import Config
from generation_timing import QueuePolicy
from store import Store


@pytest.fixture
def video_api(tmp_path, monkeypatch):
    cfg = Config(base_dir=str(tmp_path), profile_root=str(tmp_path / "profiles"))
    cfg.ensure_dirs()
    store = Store(cfg)
    account = store.add_account({"hatch_sess": "fixture"}, "fixture")
    store.add_account({"hatch_sess": "other"}, "other")
    monkeypatch.setattr(app, "CFG", cfg)
    monkeypatch.setattr(app, "store", store)
    monkeypatch.setattr(app, "ACCOUNT_POOL", app.AccountPoolManager(store))
    monkeypatch.setattr(app, "GEN_LOCK", app.ConcurrencyLock(2))
    monkeypatch.setattr(app, "QUEUE_POLICY", QueuePolicy(str(tmp_path / "queue.json")))
    monkeypatch.setattr(app, "VIDEO_HEDGE", False)
    monkeypatch.setattr(app, "_renew_and_persist", lambda aid, **_: store.get_account(aid))
    monkeypatch.setattr(app, "_sync_cookies", lambda aid: None)
    monkeypatch.setattr(app.engine, "start", lambda: None)
    monkeypatch.setattr(app.engine, "ensure_page", lambda *args, **kwargs: None)
    monkeypatch.setattr(app.engine, "close_current_page", lambda: None)
    monkeypatch.setattr(app.engine, "reset_thread", lambda **kwargs: None)
    fixture = tmp_path / "fixture.mp4"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
        "color=red:s=160x120:d=1", "-c:v", "libx264", "-threads", "1", "-y", str(fixture),
    ], check=True, capture_output=True)
    calls = []
    current_context = {}

    def generate(cookies, prompt, **kwargs):
        calls.append({"prompt": prompt, **kwargs})
        current_context.clear()
        current_context.update(path="/thread/fixture", revision=len(calls),
                               head={"seq": len(calls), "message_id": str(len(calls))})
        path = Path(cfg.media_dir) / (uuid.uuid4().hex + ".mp4")
        shutil.copyfile(fixture, path)
        return {"filename": path.name, "path": str(path), "size": path.stat().st_size,
                "kind": "video", "video_context": dict(current_context)}

    monkeypatch.setattr(app.engine, "generate", generate)
    monkeypatch.setattr(app.engine, "resume_video_context", lambda context: context == current_context)
    app.app.dependency_overrides[app.auth] = lambda: None
    client = TestClient(app.app)

    def finish(task_id):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            response = client.get("/v1/videos/" + task_id)
            assert response.status_code == 200
            task = response.json()
            if task["status"] not in ("queued", "processing"):
                return task
            time.sleep(0.02)
        raise AssertionError("video worker did not finish")

    def create(prompt="first", parent_id=None, **kwargs):
        payload = {"prompt": prompt, "duration": 1, **kwargs}
        if parent_id:
            payload["parent_id"] = parent_id
        response = client.post("/v1/videos", json=payload)
        assert response.status_code == 200, response.text
        return finish(response.json()["id"])

    yield client, create, finish, calls, account
    client.close()
    app.app.dependency_overrides.pop(app.auth, None)
    assert not app.GEN_LOCK.locked()
    assert not app.ACCOUNT_POOL.busy_accounts


def test_approve_continue_replace_and_assemble(video_api):
    client, create, finish, calls, account = video_api
    first = create(continuity="conversation", size="16:9", extra="Keep the same character")
    assert first["status"] == "completed", first
    assert len(calls) == 1
    assert not app.GEN_LOCK.locked() and not app.ACCOUNT_POOL.busy_accounts

    second = create("second version A", first["id"])
    assert second["status"] == "completed", second
    assert second["context_source"] == "conversation"
    assert calls[-1]["reuse_thread"] is True

    replacement = create("second version B", first["id"])
    assert replacement["status"] == "completed", replacement
    assert replacement["context_source"] == "reference"
    assert calls[-1]["reuse_thread"] is False
    assert any(ref.startswith("data:video/") for ref in calls[-1]["reference_images"])
    assert "second version A" not in calls[-1]["prompt"]
    assert "画幅 16:9" in calls[-1]["prompt"]
    assert "Keep the same character" in calls[-1]["prompt"]
    assert replacement["account"] == second["account"] == first["account"] == account["id"]

    third = create("third", replacement["id"])
    assert third["status"] == "completed", third
    assert third["segment_index"] == 3 and third["root_id"] == first["id"]
    response = client.post("/v1/videos/assemble", json={
        "segment_ids": [first["id"], replacement["id"], third["id"]]})
    assert response.status_code == 200, response.text
    merged = finish(response.json()["id"])
    assert merged["status"] == "completed", merged
    assert merged["result"]["duration"] == 3
    assert len(calls) == 4
    children = client.get("/v1/videos/" + first["id"]).json()["children"]
    assert {item["id"] for item in children} == {second["id"], replacement["id"]}

    response = client.post("/v1/videos/assemble", json={
        "segment_ids": [first["id"], second["id"], third["id"]]})
    assert response.status_code == 400


def test_context_survives_store_reload_and_stays_private(video_api, monkeypatch):
    client, create, _, calls, _ = video_api
    first = create(continuity="last_frame")
    state_path = app._video_state_path(first["id"])
    assert state_path.stat().st_mode & 0o077 == 0
    assert "video_context" not in json.dumps(client.get("/v1/videos/" + first["id"]).json())
    reloaded = Store(app.CFG)
    monkeypatch.setattr(app, "store", reloaded)
    monkeypatch.setattr(app, "ACCOUNT_POOL", app.AccountPoolManager(reloaded))
    second = create("second", first["id"])
    assert second["status"] == "completed", second
    assert second["context_source"] == "conversation"
    assert calls[-1]["reference_images"][0].startswith("data:image/png;")


def test_legacy_task_continues_from_its_saved_video(video_api):
    _, create, _, calls, _ = video_api
    first = create()
    app._video_state_path(first["id"]).unlink()
    for key in ("duration", "parent_id", "root_id", "segment_index"):
        app.store.tasks[first["id"]].pop(key, None)
    app.store.tasks[first["id"]]["result"].pop("duration", None)
    second = create("continue old clip", first["id"])
    assert second["status"] == "completed", second
    assert second["context_source"] == "reference"
    assert len(calls) == 2


def test_idempotency_prevents_duplicate_generation(video_api):
    client, _, finish, calls, _ = video_api
    payload = {"prompt": "first", "duration": 1}
    headers = {"Idempotency-Key": "video-fixture"}
    first = client.post("/v1/videos", json=payload, headers=headers)
    repeated = client.post("/v1/videos", json=payload, headers=headers)
    assert first.status_code == repeated.status_code == 200
    assert first.json()["id"] == repeated.json()["id"]
    assert finish(first.json()["id"])["status"] == "completed"
    assert len(calls) == 1
    conflict = client.post("/v1/videos", json={**payload, "prompt": "different"}, headers=headers)
    assert conflict.status_code == 409


def test_six_segment_limit_and_pending_parent_validation(video_api):
    client, create, _, calls, _ = video_api
    first = create()
    current = first
    for index in range(2, 7):
        current = create(str(index), current["id"])
        assert current["status"] == "completed", current
    rejected = client.post("/v1/videos", json={"parent_id": current["id"], "prompt": "seventh"})
    assert rejected.status_code == 400
    assert len(calls) == 6
    pending = app.store.create_task("video", "pending")
    rejected = client.post("/v1/videos", json={"parent_id": pending["id"], "prompt": "next"})
    assert rejected.status_code == 409


def test_failed_continuation_releases_account_and_preserves_parent(video_api, monkeypatch):
    _, create, _, _, _ = video_api
    first = create()
    before = dict(app.store.get_task(first["id"]))
    generate = Mock(side_effect=app.MuseAuthError("expired"))
    monkeypatch.setattr(app.engine, "generate", generate)
    second = create("fail", first["id"])
    assert second["status"] == "failed"
    assert second["account"] == first["account"]
    assert app.store.get_task(first["id"]) == before
    assert generate.call_count == 1


def test_deleted_parent_file_rejected_before_generation(video_api):
    client, create, _, calls, _ = video_api
    first = create()
    (Path(app.CFG.media_dir) / first["result"]["filename"]).unlink()
    rejected = client.post("/v1/videos", json={"parent_id": first["id"], "prompt": "next"})
    assert rejected.status_code == 409
    assert len(calls) == 1


def test_concurrent_candidates_serialize_on_parent_account(video_api, monkeypatch):
    client, create, finish, calls, _ = video_api
    first = create(continuity="conversation")
    original_generate = app.engine.generate
    entered = threading.Event()
    release = threading.Event()
    active = 0
    maximum_active = 0
    lock = threading.Lock()

    def generate(*args, **kwargs):
        nonlocal active, maximum_active
        with lock:
            active += 1
            maximum_active = max(maximum_active, active)
        entered.set()
        try:
            assert release.wait(5)
            return original_generate(*args, **kwargs)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(app.engine, "generate", generate)
    payload = {"parent_id": first["id"], "prompt": "candidate A", "duration": 1}
    second = client.post("/v1/videos", json=payload)
    assert entered.wait(5)
    replacement = client.post("/v1/videos", json={**payload, "prompt": "candidate B"})
    release.set()
    second = finish(second.json()["id"])
    replacement = finish(replacement.json()["id"])
    assert second["status"] == replacement["status"] == "completed"
    assert second["context_source"] == "conversation"
    assert replacement["context_source"] == "reference"
    assert maximum_active == 1
    assert len(calls) == 3


def test_inherited_settings_are_part_of_idempotency_identity(video_api):
    client, create, finish, calls, _ = video_api
    first = create(continuity="conversation")
    payload = {"parent_id": first["id"], "prompt": "next", "duration": 1}
    headers = {"Idempotency-Key": "inherited-setting"}
    second = client.post("/v1/videos", json=payload, headers=headers)
    conflict = client.post("/v1/videos", json={**payload, "continuity": "last_frame"},
                           headers=headers)
    assert conflict.status_code == 409
    assert finish(second.json()["id"])["status"] == "completed"
    assert len(calls) == 2


def test_invalid_duration_and_continuity_rejected_before_generation(video_api):
    client, _, _, calls, _ = video_api
    assert client.post("/v1/videos", json={"prompt": "first", "duration": 0}).status_code == 422
    assert client.post("/v1/videos", json={"prompt": "first", "continuity": "invalid"}).status_code == 400
    assert not calls


def test_task_removal_cleans_private_context(video_api):
    client, create, _, _, _ = video_api
    first = create()
    second = create("second", first["id"])
    assert client.delete("/admin/tasks/" + second["id"]).status_code == 200
    assert not app._video_state_path(second["id"]).exists()
    app._save_video_state(second["id"], {"references": []})
    assert not app._video_state_path(second["id"]).exists()
    assert client.post("/admin/tasks/clear", json={"keep": 0}).status_code == 200
    assert not app._video_state_path(first["id"]).exists()


def test_restored_conversation_reuses_its_ten_original_references(video_api):
    _, create, _, calls, _ = video_api
    references = ["data:image/png;base64,Zml4dHVyZQ=="] * 10
    first = create(continuity="conversation", images=references)
    assert first["status"] == "completed", first
    second = create("continue", first["id"])
    assert second["status"] == "completed", second
    assert second["context_source"] == "conversation"
    assert calls[-1]["reference_images"] is None


@pytest.mark.parametrize("reference_field", ["images", "image", "image_url", "reference_image"])
@pytest.mark.parametrize("continuity", ["conversation", "last_frame"])
def test_explicit_reference_is_reattached_in_restored_conversation(
        video_api, reference_field, continuity):
    _, create, _, calls, _ = video_api
    reference = "data:image/png;base64,Zml4dHVyZQ=="
    first = create(continuity=continuity, images=[reference])
    explicit_reference = [reference] if reference_field == "images" else reference

    second = create("Keep the subject shown in the reference", first["id"],
                    **{reference_field: explicit_reference})

    assert second["status"] == "completed", second
    assert second["context_source"] == "conversation"
    assert calls[-1]["reuse_thread"] is True
    uploaded = calls[-1]["reference_images"]
    assert uploaded[-1] == reference
    assert len(uploaded) == (2 if continuity == "last_frame" else 1)
    if continuity == "last_frame":
        assert uploaded[0].startswith("data:image/png;")
        assert uploaded[0] != reference
    assert app._load_video_state(second["id"])["references"] == [reference]


def test_explicit_reference_override_is_inherited_by_the_next_segment(video_api):
    _, create, _, calls, _ = video_api
    original = "data:image/png;base64,b3JpZ2luYWw="
    replacement = "data:image/png;base64,cmVwbGFjZW1lbnQ="
    first = create(continuity="conversation", images=[original])
    second = create("Use the updated reference", first["id"], images=[replacement])

    assert second["status"] == "completed", second
    assert calls[-1]["reference_images"] == [replacement]
    third = create("Continue", second["id"])
    assert third["status"] == "completed", third
    assert calls[-1]["reference_images"] is None
    assert app._load_video_state(third["id"])["references"] == [replacement]


def test_explicit_empty_references_clear_inherited_uploads(video_api):
    _, create, _, calls, _ = video_api
    first = create(continuity="conversation", images=["data:image/png;base64,Zml4dHVyZQ=="])
    second = create("Continue", first["id"], images=[])

    assert second["status"] == "completed", second
    assert calls[-1]["reference_images"] is None
    assert app._load_video_state(second["id"])["references"] == []
    third = create("Continue again", second["id"])
    assert third["status"] == "completed", third
    assert calls[-1]["reference_images"] is None
    assert app._load_video_state(third["id"])["references"] == []


def test_replacement_attaches_explicit_reference_with_selected_video_history(video_api):
    _, create, _, calls, _ = video_api
    reference = "data:image/png;base64,Zml4dHVyZQ=="
    first = create(continuity="conversation", images=[reference])
    second = create("Second version A", first["id"])
    assert second["status"] == "completed", second

    replacement = create("Second version B", first["id"], images=[reference])

    assert replacement["status"] == "completed", replacement
    assert replacement["context_source"] == "reference"
    assert calls[-1]["reuse_thread"] is False
    uploaded = calls[-1]["reference_images"]
    assert len(uploaded) == 2
    assert uploaded[0].startswith("data:video/")
    assert uploaded[1] == reference


def test_restored_conversation_reattaches_ten_explicit_references(video_api):
    _, create, _, calls, _ = video_api
    references = ["data:image/png;base64,Zml4dHVyZQ=="] * app.MAX_REFERENCE_IMAGES
    first = create(continuity="conversation", images=references)
    second = create("Continue with the same references", first["id"], images=references)

    assert second["status"] == "completed", second
    assert second["context_source"] == "conversation"
    assert calls[-1]["reference_images"] == references


def test_reattached_references_count_towards_last_frame_attachment_limit(video_api):
    _, create, _, calls, _ = video_api
    references = ["data:image/png;base64,Zml4dHVyZQ=="] * app.MAX_REFERENCE_IMAGES
    first = create(continuity="conversation", images=references)
    second = create("Continue with a last frame", first["id"],
                    continuity="last_frame", images=references)

    assert second["status"] == "failed", second
    assert "附件限制" in second["error"]
    assert len(calls) == 1
