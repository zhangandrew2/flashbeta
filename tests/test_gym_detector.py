import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from flashbeta.errors import FlashbetaError
from flashbeta.gym import detector
from flashbeta.gym.detector import Detection, HoldDetector, decode, ensure_model, letterbox


def test_letterbox_fits_a_wide_photo_into_the_square_centred_on_grey():
    image = np.full((50, 100, 3), 200, dtype=np.uint8)
    square, scale, left, top = letterbox(image, size=64)
    assert square.shape == (64, 64, 3)
    assert scale == pytest.approx(0.64)
    assert (left, top) == (0, 16)
    assert (square[:16] == 114).all()
    assert (square[48:] == 114).all()
    assert (square[16:48] == 200).all()


def test_decode_maps_boxes_back_to_the_photo_and_drops_weak_ones():
    rows = np.array(
        [[10, 26, 30, 46, 0.9, 0], [0, 0, 5, 5, 0.3, 0], [40, 20, 70, 60, 0.8, 1]],
        dtype=np.float32,
    )
    found = decode(rows, scale=0.5, offset=(0, 16), shape=(80, 100), min_score=0.5)
    assert [item.volume for item in found] == [False, True]
    assert found[0].box == (20.0, 20.0, 60.0, 60.0)
    assert found[1].box == (80.0, 8.0, 100.0, 80.0)  # clipped to the photo


class FakeSession:
    def __init__(self, rows):
        self.rows = rows
        self.fed = None

    def get_inputs(self):
        return [SimpleNamespace(name="images")]

    def run(self, _outputs, feed):
        self.fed = feed["images"]
        return [self.rows[None]]


def test_detector_feeds_an_rgb_square_scaled_to_one_and_returns_photo_boxes():
    image = np.zeros((640, 1280, 3), dtype=np.uint8)
    image[..., 2] = 255  # red, in OpenCV's BGR order
    session = FakeSession(np.array([[640, 640, 704, 704, 0.95, 0]], dtype=np.float32))
    found = HoldDetector(session).detect(image)
    assert session.fed.shape == (1, 3, 1280, 1280)
    assert session.fed.dtype == np.float32
    assert session.fed[0, 0, 640, 640] == 1.0  # red comes first
    assert session.fed[0, 2, 640, 640] == 0.0
    assert len(found) == 1
    assert found[0].box == (640.0, 320.0, 704.0, 384.0)
    assert found[0].score == pytest.approx(0.95)
    assert not found[0].volume


def test_detection_knows_its_centre_area_and_what_it_contains():
    box = Detection((10, 20, 30, 60), 0.9, volume=False)
    assert box.centre == (20, 40)
    assert box.area == 800
    assert box.contains(10, 60)
    assert not box.contains(31, 40)


def test_ensure_model_downloads_once_and_checks_the_file(tmp_path, monkeypatch):
    payload = b"model bytes"
    monkeypatch.setattr(detector, "MODEL_SHA256", hashlib.sha256(payload).hexdigest())
    calls = []

    def fake_download(url, path):
        calls.append(url)
        Path(path).write_bytes(payload)

    monkeypatch.setattr(detector.urllib.request, "urlretrieve", fake_download)
    first = ensure_model(tmp_path)
    second = ensure_model(tmp_path)
    assert first == second == tmp_path / detector.MODEL_NAME
    assert first.read_bytes() == payload
    assert calls == [detector.MODEL_URL]


def test_ensure_model_rejects_a_download_that_does_not_match(tmp_path, monkeypatch):
    monkeypatch.setattr(
        detector.urllib.request, "urlretrieve", lambda url, path: Path(path).write_bytes(b"x")
    )
    with pytest.raises(FlashbetaError, match="did not match"):
        ensure_model(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_ensure_model_explains_a_failed_download(tmp_path, monkeypatch):
    def offline(url, path):
        raise OSError("no network")

    monkeypatch.setattr(detector.urllib.request, "urlretrieve", offline)
    with pytest.raises(FlashbetaError, match="Check your connection"):
        ensure_model(tmp_path)
