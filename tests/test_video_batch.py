import json

from flashbeta.moonboard2016 import Catalogue, catalogue_from_scrape
from flashbeta.video.batch import BatchJob, run_batch, summarise

RAW = {
    "1": {
        "url": "https://moonboard.com/Problems/View/1/batch-problem",
        "start": [[5, 4]],
        "mid": [[4, 7], [7, 9], [6, 12], [4, 14]],
        "end": [[6, 17]],
        "grade": "6B+",
        "is_benchmark": True,
        "repeats": 1,
    }
}


def job(tmp_path, row):
    Catalogue(catalogue_from_scrape(RAW), {}).save(tmp_path / "cat")
    return BatchJob(row, tmp_path / "videos", tmp_path / "cat", tmp_path / "out", tmp_path, 1)


def test_a_missing_video_is_reported_but_not_saved_so_it_can_be_added_later(tmp_path):
    row = {"video_id": "abc", "problem_name": "batch problem", "channel": "someone"}
    results = run_batch([job(tmp_path, row)])
    assert results[0]["complete"] is False
    assert results[0]["issues"] == ["video file not found"]
    assert results[0]["channel"] == "someone"
    assert not (tmp_path / "out" / "abc.json").exists()


def test_an_unknown_problem_is_recorded_as_a_failure(tmp_path):
    (tmp_path / "videos").mkdir()
    (tmp_path / "videos" / "abc.mp4").write_bytes(b"not a video")
    row = {"video_id": "abc", "problem_name": "no such problem"}
    results = run_batch([job(tmp_path, row)])
    assert "No MoonBoard 2016 problem called" in results[0]["issues"][0]
    assert json.loads((tmp_path / "out" / "abc.json").read_text())["complete"] is False


def test_an_existing_result_is_reused(tmp_path):
    (tmp_path / "out").mkdir()
    done = {"video_id": "abc", "complete": True, "issues": [], "moves": []}
    (tmp_path / "out" / "abc.json").write_text(json.dumps(done))
    assert run_batch([job(tmp_path, {"video_id": "abc", "problem_name": "x"})]) == [done]


def test_summary_counts_full_ascents_and_ranks_the_reasons():
    results = [
        {"complete": True, "issues": []},
        {"complete": False, "issues": ["no hand reached the finish hold"]},
        {"complete": False, "issues": ["no hand reached the finish hold", "other"]},
    ]
    text = summarise(results)
    assert text.splitlines()[0] == "1 of 3 videos read as full ascents"
    assert "   2  no hand reached the finish hold" in text
