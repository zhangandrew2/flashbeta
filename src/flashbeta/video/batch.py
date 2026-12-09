"""Run extraction over many videos listed in a manifest."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flashbeta.errors import FlashbetaError
from flashbeta.moonboard2016 import Catalogue
from flashbeta.video.extract import extract_from_video


@dataclass(frozen=True)
class BatchJob:
    """Everything one worker needs. Kept to plain values so it can cross a process boundary."""

    row: dict[str, Any]
    videos: Path
    catalogue: Path
    out: Path
    models: Path
    stride: int


def _failure(row: dict[str, Any], reason: str) -> dict[str, Any]:
    return {**row, "complete": False, "issues": [reason], "moves": []}


def run_job(job: BatchJob) -> dict[str, Any]:
    """Extract one video and write its result file. Problems become a recorded failure."""
    video_id = str(job.row["video_id"])
    target = job.out / f"{video_id}.json"
    if target.exists():
        return json.loads(target.read_text())
    video = job.videos / f"{video_id}.mp4"
    if not video.exists():
        # Not written to disk, so the video is picked up once it has been added.
        return _failure(job.row, "video file not found")
    try:
        problem = Catalogue.load(job.catalogue).problem(str(job.row.get("problem_name")))
        extraction = extract_from_video(
            video,
            problem,
            model_dir=job.models,
            stride=job.stride,
            track_cache=job.out / "tracks" / f"{video_id}.json",
            registration_cache=job.out / "registrations" / f"{video_id}.json",
        )
        result = {**job.row, **extraction.to_dict()}
    except FlashbetaError as error:
        result = _failure(job.row, str(error))
    job.out.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=1))
    return result


def run_batch(jobs: list[BatchJob], workers: int = 1) -> list[dict[str, Any]]:
    if workers <= 1:
        return [run_job(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_job, jobs))


def summarise(results: list[dict[str, Any]]) -> str:
    """Counts of usable results and the most common reasons the rest were set aside."""
    complete = sum(bool(result.get("complete")) for result in results)
    reasons: dict[str, int] = {}
    for result in results:
        for issue in result.get("issues", []):
            reasons[issue] = reasons.get(issue, 0) + 1
    lines = [f"{complete} of {len(results)} videos read as full ascents"]
    for reason, count in sorted(reasons.items(), key=lambda item: -item[1])[:8]:
        lines.append(f"  {count:>4}  {reason}")
    return "\n".join(lines)
