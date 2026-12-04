"""Caller-defined continuous video plans and local media processing."""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid

from pydantic import BaseModel, Field

from engine import MAX_REFERENCE_IMAGE_BYTES, MuseGenerationError


class VideoSegment(BaseModel):
    prompt: str = Field(min_length=1, max_length=6000)
    duration: int | None = Field(default=None, ge=1, le=10)


class ContinuousVideoError(MuseGenerationError):
    """A continuous task failed after zero or more segments had completed."""

    def __init__(self, message: str, segments: list[dict] | None = None,
                 account_id: str | None = None):
        super().__init__(message)
        self.segments = list(segments or [])
        self.account_id = account_id


def segment_durations(segments: list[VideoSegment], segment_duration: int = 10,
                      total_duration: int | None = None) -> list[int]:
    """Validate a caller-supplied 2–6 segment plan.

    The 2–6 segment API limit follows the report in issue #47. Upstream support
    still depends on Muse accepting successive video requests in one thread.
    A caller can use one common ``segment_duration`` or set a duration on every
    segment when the total is shorter than six segments.
    """
    if not 2 <= len(segments) <= 6:
        raise ValueError("连续视频必须提供 2 到 6 个自定义 segments")
    if not 1 <= segment_duration <= 10:
        raise ValueError("segment_duration 必须在 1 到 10 秒之间")
    explicit = [segment.duration for segment in segments]
    if any(value is not None for value in explicit) and any(value is None for value in explicit):
        raise ValueError("segments.duration 要么全部填写，要么全部省略")
    durations = ([int(value) for value in explicit]
                 if all(value is not None for value in explicit)
                 else [segment_duration] * len(segments))
    expected = sum(durations)
    if total_duration is not None and total_duration != expected:
        raise ValueError(f"duration 应为各段时长之和 {expected} 秒")
    if expected < 2 or expected > 60:
        raise ValueError("连续视频总时长必须在 2 到 60 秒之间")
    return durations


def make_storyboard(segments: list[VideoSegment], segment_duration: int = 10,
                    total_duration: int | None = None) -> list[dict]:
    durations = segment_durations(segments, segment_duration, total_duration)
    return [{"index": index + 1, "duration": seconds, "prompt": segment.prompt,
             "status": "pending"}
            for index, (segment, seconds) in enumerate(zip(segments, durations))]


def segment_prompt(request: dict, segment: dict, count: int | None,
                   has_references: bool) -> str:
    """Turn one caller-authored segment into a concise Muse instruction."""
    parts = []
    if request.get("prompt", "").strip():
        parts.append(request["prompt"].strip())
    framing = request.get("aspect_ratio") or request.get("size")
    framing_text = f"画幅 {framing}。" if framing else ""
    position = (f"总计 {request['duration']} 秒的第 {segment['index']}/{count} 段"
                if count is not None else f"第 {segment['index']} 段")
    parts.append(f"制作同一连续视频作品，这是{position}，"
                 f"本段生成 {segment['duration']} 秒。{framing_text}")
    parts.append("保持本作品已确定的主体或角色外观、服装、道具、场景、光线、声音和视觉风格，镜头与动作自然衔接。")
    if segment["index"] > 1:
        parts.append("延续已选定的上一段结尾，生成接下来的内容，镜头与动作从结尾继续。")
        if request.get("continuity", "last_frame") == "last_frame":
            parts.append("第 1 个附件是上一段最后一帧，严格作为本段第一帧，从这一姿态与构图继续运动；"
                         "其余附件沿用原上传顺序，仅作主体、角色、场景、风格或声音参考。"
                         "用户原始素材编号仍指向原上传素材，不把新增末帧计入原始素材编号。")
    elif has_references:
        if request.get("reference_mode") == "first_frame":
            parts.append("第 1 个附件严格作为第一帧，其余附件作为主体、角色、场景或视觉风格参考。")
        else:
            parts.append("本次附件作为主体、角色、场景或视觉风格参考，根据本段描述设计起始画面。")
    parts.append(segment["prompt"])
    if request.get("resolution"):
        parts.append("画质：" + request["resolution"])
    if request.get("extra"):
        parts.append(request["extra"])
    return "\n".join(parts)


def require_media_tools():
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise MuseGenerationError(f"连续视频需要安装 {tool}")


def media_path(media_dir: str, filename: str) -> Path:
    path = Path(media_dir) / filename
    if Path(filename).name != filename or path.is_symlink() or not path.is_file():
        raise MuseGenerationError("分段视频文件不存在或路径无效")
    return path


def _run_media(command: list[str], timeout: float):
    try:
        return subprocess.run(command, check=True, capture_output=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        detail = (getattr(exc, "stderr", b"") or b"").decode(errors="replace")[-500:]
        raise MuseGenerationError(f"视频处理失败：{detail or type(exc).__name__}") from exc


def probe_video(path: Path) -> dict:
    result = _run_media([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-show_streams",
        "-show_format", "-of", "json", str(path),
    ], 30)
    try:
        value = json.loads(result.stdout)
        video = next(s for s in value["streams"] if s["codec_type"] == "video")
        duration = float(video.get("duration") or value["format"]["duration"])
        width, height = int(video["width"]), int(video["height"])
        if not math.isfinite(duration) or duration <= 0 or min(width, height) <= 0:
            raise ValueError("invalid video dimensions or duration")
    except (KeyError, ValueError, StopIteration, TypeError) as exc:
        raise MuseGenerationError("无法确认成片视频的时长或画面尺寸") from exc
    return {"duration": duration, "width": width, "height": height,
            "audio": any(s["codec_type"] == "audio" for s in value["streams"])}


def check_duration(metadata: dict, expected: float):
    if abs(metadata["duration"] - expected) > 0.5:
        raise MuseGenerationError(
            f"成片时长 {metadata['duration']:.2f} 秒，与期望 {expected:g} 秒不符")


def check_segment_duration(metadata: dict, expected: float):
    """Ensure a source contains enough media for the requested trimmed segment."""
    if metadata["duration"] + 0.5 < expected:
        raise MuseGenerationError(
            f"分段时长 {metadata['duration']:.2f} 秒，小于请求的 {expected:g} 秒")


def last_frame(path: Path, duration: float | None = None) -> str:
    """Decode the final frame, including variable-frame-rate sources."""
    with tempfile.TemporaryDirectory(prefix="muse-last-frame-") as directory:
        destination = Path(directory) / "frame.png"
        filters = []
        if duration is not None:
            filters.append(f"trim=end={duration:g}")
        filters.append(
            "scale=w='min(1920,iw)':h='min(1920,ih)':force_original_aspect_ratio=decrease")
        _run_media([
            "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file",
            "-threads", "1", "-i", str(path), "-map", "0:v:0", "-an", "-sn",
            "-vf", ",".join(filters),
            "-fps_mode", "passthrough", "-update", "1", "-threads", "1", "-y", str(destination),
        ], 120)
        if not destination.is_file():
            raise MuseGenerationError("未能提取上一段末帧")
        return "data:image/png;base64," + base64.b64encode(destination.read_bytes()).decode("ascii")


def normalize_segment(media_dir: str, result: dict, duration: int,
                      previous_duration: int = 0) -> dict:
    """Extract the new segment when Muse returns the accumulated movie."""
    source = media_path(media_dir, result["filename"])
    info = probe_video(source)
    check_segment_duration(info, duration)
    start = 0.0
    if previous_duration and info["duration"] > duration + 0.5:
        check_duration(info, previous_duration + duration)
        start = info["duration"] - duration
    if abs(info["duration"] - duration) <= 0.5:
        return {**result, **info, "requested_duration": duration}

    name = uuid.uuid4().hex + ".mp4"
    with tempfile.TemporaryDirectory(prefix=".video-segment-", dir=media_dir) as directory:
        destination = Path(directory) / name
        _run_media([
            "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file",
            "-threads", "1", "-i", str(source), "-ss", str(start), "-t", str(duration),
            "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "libx264", "-preset", "fast",
            "-crf", "20", "-pix_fmt", "yuv420p", "-threads", "1", "-c:a", "aac",
            "-movflags", "+faststart", "-y", str(destination),
        ], 180)
        info = probe_video(destination)
        check_duration(info, duration)
        destination.replace(Path(media_dir) / name)
    destination = Path(media_dir) / name
    return {**result, **info, "filename": name, "path": str(destination),
            "size": destination.stat().st_size, "kind": "video", "requested_duration": duration,
            "source_filename": source.name, "source_start": round(start, 3)}


def history_reference(media_dir: str, segments: list[dict]) -> str:
    """Upload the chosen branch's approved footage as a bounded-size reference."""
    with tempfile.TemporaryDirectory(prefix=".video-history-", dir=media_dir) as directory:
        if len(segments) == 1:
            source = media_path(media_dir, segments[0]["filename"])
        else:
            merged = assemble_video(media_dir, segments,
                                    sum(item["duration"] for item in segments),
                                    output_dir=directory)
            source = Path(directory) / merged["filename"]
        if source.stat().st_size > MAX_REFERENCE_IMAGE_BYTES:
            destination = Path(directory) / "reference.mp4"
            _run_media([
                "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file",
                "-threads", "1", "-i", str(source), "-map", "0:v:0", "-map", "0:a:0?",
                "-vf", "scale=w='min(1280,iw)':h='min(720,ih)':"
                "force_original_aspect_ratio=decrease:force_divisible_by=2",
                "-c:v", "libx264", "-preset", "fast", "-crf", "28", "-maxrate", "2M",
                "-bufsize", "4M", "-threads", "1", "-c:a", "aac", "-b:a", "96k",
                "-movflags", "+faststart", "-y", str(destination),
            ], 180)
            source = destination
        if source.stat().st_size > MAX_REFERENCE_IMAGE_BYTES:
            raise MuseGenerationError("选定路径的参考视频超过 Muse 单附件大小限制")
        return "data:video/mp4;base64," + base64.b64encode(source.read_bytes()).decode("ascii")


def assemble_video(media_dir: str, segments: list[dict], expected: int,
                   output_dir: str | None = None) -> dict:
    """Normalize video/audio streams and concatenate, then atomically publish."""
    if not 2 <= len(segments) <= 6:
        raise MuseGenerationError("连续视频必须包含 2 到 6 个已生成分段")
    if expected < 2 or expected > 60:
        raise MuseGenerationError("连续视频总时长必须在 2 到 60 秒之间")
    paths = [media_path(media_dir, segment["filename"]) for segment in segments]
    metadata = [probe_video(path) for path in paths]
    for segment, info in zip(segments, metadata):
        check_segment_duration(info, segment["duration"])
    width, height = metadata[0]["width"], metadata[0]["height"]
    width, height = width - width % 2, height - height % 2
    name = uuid.uuid4().hex + ".mp4"
    output_dir = output_dir or media_dir
    with tempfile.TemporaryDirectory(prefix=".video-assembly-", dir=output_dir) as directory:
        normalized = []
        for index, (path, info, segment) in enumerate(zip(paths, metadata, segments)):
            output = Path(directory) / f"{index}.mp4"
            command = ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file",
                       "-threads", "1", "-i", str(path)]
            if not info["audio"]:
                command += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
            command += [
                "-map", "0:v:0", "-map", "0:a:0" if info["audio"] else "1:a:0",
                "-vf", f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30",
                "-af", "aresample=48000,apad", "-t", str(segment["duration"]),
                "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-threads", "1", "-c:a", "aac", "-ar", "48000", "-ac", "2",
                "-video_track_timescale", "90000", "-y", str(output),
            ]
            _run_media(command, 180)
            normalized.append(output)
        manifest = Path(directory) / "segments.txt"
        manifest.write_text("".join(f"file '{path.name}'\n" for path in normalized))
        output = Path(directory) / "complete.mp4"
        _run_media([
            "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file",
            "-f", "concat", "-safe", "1", "-i", str(manifest), "-c", "copy",
            "-movflags", "+faststart", "-y", str(output),
        ], 120)
        final = probe_video(output)
        check_duration(final, expected)
        output.replace(Path(output_dir) / name)
    return {"filename": name, "size": (Path(output_dir) / name).stat().st_size,
            "kind": "video", **final}
