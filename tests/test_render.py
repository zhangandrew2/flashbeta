import xml.etree.ElementTree as ET

from flashbeta.climber import Climber
from flashbeta.problem import problem_from_dict
from flashbeta.render import render_svg
from flashbeta.solver import solve

SVG = "{http://www.w3.org/2000/svg}"
PROBLEM = problem_from_dict(
    {
        "name": "render <test> & co",
        "board": "moonboard",
        "angle_deg": 40,
        "holds": [
            {"id": "D5", "role": "start"},
            {"id": "G5", "role": "start"},
            {"id": "F8"},
            {"id": "C3", "role": "foot"},
            {"id": "F12", "role": "finish"},
        ],
    }
)


def test_problem_alone_renders_every_hold_and_no_moves():
    root = ET.fromstring(render_svg(PROBLEM))
    titles = [el.text for el in root.iter(f"{SVG}title")]
    assert sorted(titles) == sorted(
        ["D5 (start)", "G5 (start)", "F8 (hand)", "C3 (foot)", "F12 (finish)"]
    )
    assert not [g for g in root.iter(f"{SVG}g") if g.get("class") == "move"]


def test_beta_adds_one_numbered_label_per_move():
    beta = solve(PROBLEM, Climber(height_cm=175))
    root = ET.fromstring(render_svg(PROBLEM, beta))
    labels = [g for g in root.iter(f"{SVG}g") if g.get("class") == "move"]
    numbers = [g.find(f"{SVG}text").text for g in labels]
    assert numbers == [str(n) for n in range(1, len(beta.moves) + 1)]
    assert len(list(root.iter(f"{SVG}polyline"))) == 2


def test_names_with_markup_characters_stay_valid_xml():
    root = ET.fromstring(render_svg(PROBLEM))
    assert any(el.text == "render <test> & co" for el in root.iter(f"{SVG}text"))


def test_custom_walls_render_without_a_grid():
    problem = problem_from_dict(
        {
            "name": "gym",
            "holds": [
                {"id": "a", "role": "start", "x_cm": 10, "y_cm": 120},
                {"id": "b", "role": "finish", "x_cm": 40, "y_cm": 210},
            ],
        }
    )
    root = ET.fromstring(render_svg(problem))
    assert not [c for c in root.iter(f"{SVG}circle") if c.get("class") == "nut"]
