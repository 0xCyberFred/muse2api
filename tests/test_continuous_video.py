"""Offline validation and FFmpeg regressions for continuous video plans."""
from __future__ import annotations

import base64
import hashlib
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import continuous_video
from continuous_video import (VideoSegment, assemble_video, last_frame,
                              make_storyboard, media_path, probe_video,
                              normalize_segment, segment_prompt)
from engine import MuseEngine, MuseGenerationError


def test_storyboard_requires_two_to_six_custom_segments():
    with pytest.raises(ValueError):
        make_storyboard([VideoSegment(prompt="only")])
    with pytest.raises(ValueError):
        make_storyboard([VideoSegment(prompt=str(i)) for i in range(7)])
    assert len(make_storyboard([VideoSegment(prompt="a"), VideoSegment(prompt="b")])) == 2
    assert len(make_storyboard([VideoSegment(prompt=str(i)) for i in range(6)])) == 6


def test_storyboard_supports_explicit_durations_and_checks_total():
    segments = [VideoSegment(prompt="a", duration=7), VideoSegment(prompt="b", duration=8)]
    assert [s["duration"] for s in make_storyboard(segments, total_duration=15)] == [7, 8]
    with pytest.raises(ValueError):
        make_storyboard(segments, total_duration=16)
    with pytest.raises(ValueError):
        make_storyboard([VideoSegment(prompt="a", duration=7), VideoSegment(prompt="b")])


def test_segment_prompt_does_not_assume_a_default_aspect_ratio():
    prompt = segment_prompt(
        {"prompt": "", "duration": 20, "continuity": "conversation"},
        {"index": 1, "duration": 10, "prompt": "First caller-defined scene"},
        count=2, has_references=False)
    assert "9:16" not in prompt
    assert "First caller-defined scene" in prompt


def _make_clip(path: Path, duration: int, size: str = "320x240", audio: bool = False):
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi",
        "-i", f"color=c={'red' if duration % 2 else 'blue'}:s={size}:r=24",
    ]
    if audio:
        command += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
    command += ["-t", str(duration), "-map", "0:v:0"]
    if audio:
        command += ["-map", "1:a:0"]
    command += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if audio:
        command += ["-c:a", "aac", "-shortest"]
    command += ["-y", str(path)]
    subprocess.run(command, check=True, capture_output=True)


def test_last_frame_and_assembly(tmp_path):
    _make_clip(tmp_path / "a.mp4", 2, "320x240")
    _make_clip(tmp_path / "b.mp4", 2, "240x320", audio=True)
    first_frame = last_frame(tmp_path / "a.mp4", duration=1)
    assert first_frame.startswith("data:image/png;base64,")
    segments = [
        {"filename": "a.mp4", "duration": 1},
        {"filename": "b.mp4", "duration": 2},
    ]
    result = assemble_video(str(tmp_path), segments, expected=3)
    output = tmp_path / result["filename"]
    assert output.is_file()
    assert abs(probe_video(output)["duration"] - 3) <= 0.5


def test_media_path_rejects_traversal_and_symlink(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"x")
    with pytest.raises(MuseGenerationError):
        media_path(str(media), "../outside.mp4")
    link = media / "link.mp4"
    link.symlink_to(outside)
    with pytest.raises(MuseGenerationError):
        media_path(str(media), "link.mp4")


def test_accumulated_response_extracts_new_tail(tmp_path):
    cumulative = tmp_path / "cumulative.mp4"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=red:s=160x120:d=1",
        "-f", "lavfi", "-i", "color=blue:s=160x120:d=1", "-filter_complex",
        "[0:v][1:v]concat=n=2:v=1:a=0[out]", "-map", "[out]", "-threads", "1",
        "-c:v", "libx264", "-y", str(cumulative),
    ], check=True, capture_output=True)
    result = normalize_segment(str(tmp_path), {"filename": cumulative.name}, 1, previous_duration=1)
    assert result["source_filename"] == cumulative.name
    assert result["source_start"] == pytest.approx(1, abs=0.05)
    assert probe_video(tmp_path / result["filename"])["duration"] == pytest.approx(1, abs=0.1)
    pixel = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-ss", "0.5", "-i", str(tmp_path / result["filename"]),
        "-vf", "scale=1:1", "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ])
    assert pixel[2] > 150 and pixel[0] < 50


def test_five_segment_history_compresses_reference_and_cleans_temporary_files(tmp_path, monkeypatch):
    _make_clip(tmp_path / "source.mp4", 1)
    segments = [{"filename": "source.mp4", "duration": 1} for _ in range(5)]
    limit = 64 * 1024
    original_assemble = continuous_video.assemble_video

    def assemble_with_large_container(*args, **kwargs):
        result = original_assemble(*args, **kwargs)
        path = Path(kwargs["output_dir"]) / result["filename"]
        with path.open("r+b") as output:
            output.seek(0, 2)
            end = output.tell() + limit
            output.write(struct.pack(">I4s", limit, b"free"))
            output.truncate(end)
        assert path.stat().st_size > limit
        return result

    monkeypatch.setattr(continuous_video, "MAX_REFERENCE_IMAGE_BYTES", limit)
    monkeypatch.setattr(continuous_video, "assemble_video", assemble_with_large_container)
    reference = continuous_video.history_reference(str(tmp_path), segments)
    data = base64.b64decode(reference.split(",", 1)[1])
    assert len(data) < limit
    output = tmp_path / "reference.mp4"
    output.write_bytes(data)
    assert probe_video(output)["duration"] == pytest.approx(5, abs=0.1)
    assert not list(tmp_path.glob(".video-history-*"))


def test_late_history_attachment_is_skipped_after_conversation_resume(tmp_path, monkeypatch):
    engine = MuseEngine(SimpleNamespace(profile_dir=str(tmp_path), media_dir=str(tmp_path)))
    history = b"already generated parent video"
    fresh = b"new continuation video"
    attachments = [{"src": "late-history", "vSrc": "late-history"},
                   {"src": "new-result", "vSrc": "new-result"}]
    monkeypatch.setattr(engine, "ensure_page", lambda *a, **k: None)
    monkeypatch.setattr(engine, "_scroll_bottom", lambda: None)
    monkeypatch.setattr(engine, "_clear_attachments", lambda: None)
    monkeypatch.setattr(engine, "attachments", lambda: [])
    monkeypatch.setattr(engine, "_agent_count", lambda: 0)
    monkeypatch.setattr(engine, "_send", lambda _: "clicked")
    monkeypatch.setattr(engine, "_wait_attachment", lambda *a, **k: attachments.pop(0))
    monkeypatch.setattr(engine, "extract_bytes", lambda src, expect: (
        history if src == "late-history" else fresh, "video/mp4", src))
    monkeypatch.setattr("engine.time.sleep", lambda _: None)
    result = engine.generate({}, "continue", expect="video", reuse_thread=True,
                             excluded_media_hashes={hashlib.sha256(history).hexdigest()})
    assert Path(result["path"]).read_bytes() == fresh
    assert not attachments
