import http.client
import json
import threading

import cv2
import pytest

from flashbeta.gym import labels
from flashbeta.gym.label_server import LabelServer
from flashbeta.gym.wall import colour_holds


@pytest.fixture
def server(gym_wall, tmp_path):
    image, detections = gym_wall
    cv2.imwrite(str(tmp_path / "wall.png"), image)
    (tmp_path / "secret.txt").write_text("private")
    draft = labels.draft("wall.png", 300, 300, colour_holds(image, detections))
    labels.save(labels.label_path(tmp_path / "wall.png"), draft)
    running = LabelServer(tmp_path)
    thread = threading.Thread(target=running.serve_forever, daemon=True)
    thread.start()
    yield running, tmp_path, draft
    running.shutdown()
    running.server_close()


def request(server, method, path, body=None, host=None):
    port = server.server_address[1]
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {"Host": host or f"127.0.0.1:{port}"}
    payload = None
    if body is not None:
        payload = body if isinstance(body, bytes) else json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    connection.request(method, path, body=payload, headers=headers)
    response = connection.getresponse()
    data = response.read()
    connection.close()
    return response.status, response.getheader("Content-Type"), data


def test_serves_the_page_the_photo_list_and_the_photo(server):
    running, folder, _ = server
    status, kind, page = request(running, "GET", "/")
    assert status == 200
    assert kind.startswith("text/html")
    assert b"flashbeta labeller" in page
    status, _, listing = request(running, "GET", "/api/photos")
    assert json.loads(listing)[0]["name"] == "wall.png"
    assert json.loads(listing)[0]["progress"]["done"] is False
    status, kind, photo = request(running, "GET", "/photo/wall.png")
    assert (status, kind) == (200, "image/png")
    assert photo == (folder / "wall.png").read_bytes()


def test_saves_a_valid_label_and_reports_progress(server):
    running, folder, draft = server
    draft["holds"][0].update(in_problem=True, type="jug", role="start")
    draft["holds"][1].update(in_problem=True, type="crimp", role="finish")
    status, _, body = request(running, "PUT", "/labels/wall.png", draft)
    assert status == 200
    assert json.loads(body)["done"] is True
    saved = labels.load(folder / "labels" / "wall.json")
    assert saved["holds"][1]["role"] == "finish"
    status, _, body = request(running, "GET", "/labels/wall.png")
    assert json.loads(body)["holds"][0]["type"] == "jug"


def test_refuses_a_malformed_label_and_keeps_the_old_one(server):
    running, folder, draft = server
    draft["holds"][0]["type"] = "banana"
    status, _, body = request(running, "PUT", "/labels/wall.png", draft)
    assert status == 400
    assert "type must be one of" in json.loads(body)["error"]
    assert labels.load(folder / "labels" / "wall.json")["holds"][0]["type"] == ""
    status, _, body = request(running, "PUT", "/labels/wall.png", b"{not json")
    assert status == 400


@pytest.mark.parametrize(
    "path", ["/photo/secret.txt", "/photo/..%2Fsecret.txt", "/photo/../secret.txt", "/nothing"]
)
def test_serves_nothing_but_the_photos_it_lists(server, path):
    running, _, _ = server
    status, _, body = request(running, "GET", path)
    assert status == 404
    assert b"private" not in body


def test_answers_only_requests_addressed_to_this_computer(server):
    running, _, draft = server
    assert request(running, "GET", "/", host="evil.example:80")[0] == 403
    assert request(running, "PUT", "/labels/wall.png", draft, host="evil.example")[0] == 403


def test_refuses_labels_for_unknown_photos(server):
    running, _, draft = server
    assert request(running, "PUT", "/labels/other.png", draft)[0] == 404
