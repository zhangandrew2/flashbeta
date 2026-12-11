# flashbeta

Photograph a boulder problem and get a suggested move sequence for your height and reach.

In climbing, that sequence is called *beta*. The end goal is a tool that reads the holds from a
photo and proposes beta sized to the climber. The project is being built in the order that
removes the most risk first.

## Status

**Working today:** a hand-sequence solver for training boards.

- Give it a problem (a list of holds) and a climber (height and arm span).
- It returns the cheapest order of hand moves from the start holds to the finish.
- The search is exact, so the answer is optimal for the cost model. When a beta looks wrong,
  the cost model is at fault, not the search.

- Feet are chosen per hand position: the least awkward foothold among the problem's holds and
  the kickboard. When none is in range the feet cut loose, at a cost. This is where height
  matters.

**Started: gym walls.** `flashbeta holds` finds every hold in a photo of a gym wall and picks
out one problem by colour (see [From a gym photo](#from-a-gym-photo)).

**Not modelled yet:** body position between holds, momentum, and hold direction. The cost
weights are fitted to recorded ascents (see Results). The body proportions are still guesses.

## Try it

```sh
uv sync
uv run flashbeta solve examples/zigzag.json --height 175 --span 178
```

```
start  L D5  R G5
 1  R  F8    feet: kickboard
 2  L  C10   feet: D5
 3  R  G12   feet: D5
 4  L  E15   feet: F8
 5  R  F18   feet: G12
skipped: none
cost: 6.32
```

Add `--svg beta.svg` to draw the beta on the board:

<img src="docs/zigzag.svg" alt="A five-move beta drawn on a MoonBoard grid" width="360">

Add `--truth beta.json` to score the result against a recorded beta. The score is
1 − (edit distance ÷ longer sequence length), reported twice: once comparing hands and holds,
once comparing the order of holds only.

### Problem file

```json
{
  "name": "my problem",
  "board": "moonboard",
  "angle_deg": 40,
  "holds": [
    {"id": "D5", "role": "start"},
    {"id": "F8", "difficulty": 0.2},
    {"id": "F18", "role": "finish"}
  ]
}
```

- `role` is `start`, `hand` (the default), `finish` or `foot` (feet only). One or two of each end.
- `difficulty` runs from 0 (a jug) to 1 (barely holdable). It defaults to 0.
- `angle_deg` is degrees past vertical: 0 is a vertical wall, 40 is a standard MoonBoard.
- `kickboard_y_cm` is the height of kickboard footholds. MoonBoard problems get one by default;
  set it to `null` to remove it.
- MoonBoard hold ids (`A1` to `K18`) get their positions from Moon's panel template: a 20 cm
  grid, with 22 cm between the rows either side of a panel join. Any other wall
  uses `"x_cm"` and `"y_cm"` on each hold.

### Recorded beta file

```json
{"moves": [{"hand": "R", "hold": "F8"}, {"hand": "L", "hold": "C10"}]}
```

## How the solver scores a move

A move takes one hand to a new hold while the other hand stays put. It is impossible if the two
hands would end up further apart than 90% of the climber's arm span. Otherwise its cost is the sum
of:

| Term | What it measures |
|---|---|
| Reach | How stretched the hands end up, squared |
| Hold | How poor the target hold is |
| Travel | How far the moving hand goes, squared |
| Cross | How far the moving hand ends up past the other hand |
| Down | How far the moving hand goes down the wall |
| Match | A flat cost for bringing both hands onto one hold |
| Feet | How stretched, scrunched or off to the side the best foothold leaves the body |
| Cut | A flat cost when no foothold is in range and the feet come off |
| Bump | A flat cost for moving the same hand twice in a row |
| Lead | How far the moving hand already is above the other hand |

Reach, hold, feet and cut are multiplied by a steepness factor (1 on a vertical wall, about 1.64 at 40°).
Leaving a marked hold unused adds a fixed penalty, so a climber skips a hold only when it is out
of reach or far out of the way.

## Reading beta from video

Board problem databases store holds and grades but not the order of moves, so the solver is
scored against sequences read from video of real ascents.

```sh
uv sync --extra video
uv run flashbeta moonboard2016 import --scrape SCRAPE --left-scores L.csv --right-scores R.csv --out data/moonboard2016
uv run flashbeta extract ascent.mp4 --catalogue data/moonboard2016 --name "an easy problem" --out result.json
```

1. **Locate the board.** A MoonBoard lights an LED under each hold of the current problem:
   green for starts, blue for hand holds, red for the finish. Their wall positions are known
   from Moon's panel template, so matching them to the detected dots gives the camera mapping
   with nobody marking the image.
2. **Track the climber.** A pose model follows the hands through the video.
3. **Read the holds.** A hand has used a hold when it stays on it. Holds passed on the way are
   ignored.

The result is flagged when it does not read as a full ascent: a hand not starting on a start
hold, the finish never reached, or a hand tracked too rarely.

The problem set and hold ratings come from
[MoonBoardRNN](https://github.com/jrchang612/MoonBoardRNN) (Apache-2.0). They are read from
your own download and are not copied into this repository.

## Results so far

Ground truth: 201 ascents of MoonBoard 2016 benchmark problems (200 distinct problems, 6B+ to
7C) read from public fixed-camera clips: 199 by shortuglybeta (climber A), who gives their height
and span as 166 cm, and 2 by andyliu84 (see [Credits](#credits)). Of 279 clips processed, 201
read as full ascents. I checked six of them at
random against the footage, frame by frame: all 45 contacts matched.

| Method | Cases | Hands and holds | Holds only | Exact |
|---|---|---|---|---|
| flashbeta, hand-picked weights | 201 | 0.779 | 0.839 | 42.8% |
| flashbeta, fitted weights, held out | 201 | 0.870 | 0.912 | 57.7% |
| flashbeta, fitted, on BetaMove's cases | 159 | 0.870 | 0.917 | 59.1% |
| BetaMove (published predictions) | 159 | 0.814 | 0.878 | 47.8% |

- **Score:** 1 − edit distance ÷ longer length. Every sequence is cut at the first hold of the
  finish, because a climber then matches it and a predictor does not.
- **Held out:** five-fold cross-validation by problem. Each ascent is scored with weights
  fitted on the other four folds. Every fold improved on the hand-picked weights.
- **Against BetaMove:** on the 159 shared cases the fitted solver is better on 45, equal on
  97 and worse on 17. The mean difference is 0.056 (95% bootstrap interval 0.026 to 0.087).
- **Lead:** the newest term, a cost for moving the hand that is already higher, raised the
  held-out score from 0.857 to 0.870 (95% interval of the gain 0.002 to 0.027). It changed 8
  of 201 predictions, 6 for the better, mostly by picking the right first hand. On climber B,
  who played no part in fitting it, the score rose from 0.847 to 0.867: within noise, with 2
  ascents better and 2 worse.

Read these with care:

- The weights were fitted to one climber, so part of the gain is learning how they climb.
  BetaMove was tuned by its authors to a different expert.
- BetaMove reported 19 of 20 exact matches against one expert's predicted sequences. Against
  what this climber actually did, it matches exactly on 48%.
- The ground truth is itself machine-read, from one climber on one board set.
- In 64 of the 201 ascents, one hand's start was not seen and is assumed to be the start hold
  the rules require.

### A second climber

The fitted weights were then tested on a climber the fit never saw: 35 ascents by JLimClimb
(climber B), filmed in another gym (height not given, run at 170 cm), read the same way.

| Method, scored on climber B | Cases | Hands and holds | Holds only | Exact |
|---|---|---|---|---|
| flashbeta, hand-picked weights | 35 | 0.694 | 0.778 | 25.7% |
| flashbeta, weights fitted on climber A | 35 | 0.867 | 0.907 | 60.0% |
| flashbeta, weights fitted on climber B alone, held out | 35 | 0.781 | 0.864 | 45.7% |
| flashbeta, fitted on A, on BetaMove's cases | 21 | 0.857 | 0.887 | 57.1% |
| BetaMove (published predictions) | 21 | 0.754 | 0.830 | 28.6% |

- **The fit transfers.** Climber A's 201 ascents beat a fit on climber B's own 35, so more
  data from someone else beats a small personal fit.
- **Height barely matters here.** Running climber B at 160, 170 or 180 cm moves the fitted
  score between 0.851 and 0.867.
- **The human ceiling.** On the 31 problems both climbed, the two climbers' sequences agree
  at 0.914 (22 identical). The solver agrees with them at 0.865 and 0.855.
- **Caveat.** 31 of climber B's 35 problems are also in climber A's data. With eleven global
  weights the model cannot memorise sequences, but this is a new climber on mostly familiar
  problems, not new problems.
- Only 35 of their 102 clips read: their board is filmed steeply from below under bright light,
  so its LEDs are faint and coloured mats and doors flood the candidates. A wider candidate
  pool recovered none of the failures and cost climber A's clips, so it was not adopted.

```sh
uv run flashbeta extract-batch manifest.json --videos videos/ --catalogue data/moonboard2016 --out extractions/
uv run flashbeta evaluate extractions/ --catalogue data/moonboard2016 --height 166 --betamove PREDICTIONS
uv run flashbeta calibrate extractions/ --catalogue data/moonboard2016 --height 166 --out weights.json
```

`calibrate` starts every fit from the hand-picked weights (`HAND_PICKED` in `costs.py`). The
defaults were fitted on all 201 ascents, so starting there would leak the held-out problems
into the fit.

## From a photo

On a MoonBoard the lit LEDs say which problem is set, so a single photo is enough:

```sh
uv run flashbeta photo board.jpg --catalogue data/moonboard2016 --height 166 --out beta.jpg
```

It finds the LEDs, works out which benchmark problem they belong to, solves it for your size
and draws the numbered moves on the photo. Give `--name` if you know the problem, or `--all`
to search every problem rather than only benchmarks.

It prints how many of the problem's lights it saw. When some are hidden and another problem
fits the visible ones just as well, it names that problem too and asks for `--name`.

Tested on frames from 120 of the ascent clips above, each searched against all 367
benchmark problems at three moments:

| Frame | Named right | Tie flagged, right one second | No answer | Wrong |
|---|---|---|---|---|
| Board with nobody on it | 120 | 0 | 0 | 0 |
| Climber on the start holds | 86 | 1 | 33 | 0 |
| Climber halfway up | 30 | 0 | 88 | 2 |

- Both wrong answers are mid-climb frames where the climber hides so many lights that the real
  problem never fits.
- A stricter rule, refusing any problem with more than one light unseen, removed those two but
  lost 14 of the 120 empty-board frames. It was not adopted.
- These are frames from phone video, not still photos.

## From a gym photo

Phase 2 starts here: find every hold on a gym wall and pick out one problem by its colour.

```sh
uv sync --extra gym
uv run flashbeta holds wall.jpg --colour yellow --out yellow.jpg --json holds.json
```

```
Found 121 holds and 10 volumes.
Hold colours: black 28, blue 20, yellow 20, red 13, pink 13, grey 12, white 10, green 5.
Picked 20 yellow holds, numbered from the lowest.
```

- **Finding holds.** The detector is a YOLO26l model that andples fine-tuned on Blackcreed's
  Climbing Holds and Volumes set (see [Credits](#credits)). Its authors report precision 0.924
  and recall 0.917 on that set's test split. flashbeta runs an ONNX export of it on ONNX
  Runtime, without PyTorch: about a second per photo on a laptop CPU. It downloads once, 100 MB,
  from this repository's `hold-detector-v1` release and is checked against its SHA-256. On five
  example walls the export returns the same 865 boxes as the original running the same file.
- **Naming colours.** A hold's colour is the median of the pixels in its box that stand out from
  the wall around it. It is named from its lightness, chroma and hue. `--at X,Y` picks the
  problem of the hold at that pixel instead of naming a colour.
- **Not measured yet.** The colour names were tuned by eye on one gym photo. Red against pink and
  black against dark grey are the weak spots. Labelled photos of set problems will measure them.

### Labelling gym photos

`flashbeta label PHOTOS_DIR` opens a page on this computer for labelling photos of set
problems. [docs/pilot-photos.md](docs/pilot-photos.md) says what to shoot and how to label it.

- Each photo starts with every hold the detector found. One click on a hold adds every hold of
  its colour to the problem. Clicks then fix the mistakes, and a drag draws a hold it missed.
- Keys <kbd>1</kbd>–<kbd>6</kbd> set each hold's type (jug, crimp, sloper, pinch, pocket, foot),
  and <kbd>S</kbd> and <kbd>F</kbd> mark the start and finish.
- Labels save as you go, as one JSON file per photo in a `labels` folder next to the photos.
  They record the detector's misses and false boxes and the time spent per photo, so a pilot
  of about 15 photos measures both the detector and the size of the labelling job.
- The page listens on 127.0.0.1 only and answers only requests addressed to it.

Next: label the pilot photos, then measure colour picking against them. After that come hold
types, start and finish holds, and the wall's scale, so the solver can run on a gym problem.

## Comparing with vision-language models

Phase 3 puts the same problems to a general vision-language model: a photo of the lit board and
a question. Its answer is scored exactly like the solver's. The harness never calls a model or a
paid service. It writes the questions as files, any model answers them, and it scores the
answers.

```sh
uv run flashbeta vision-baseline data/extractions --catalogue data/moonboard2016 \
  --videos data/videos --answers data/vlm/some-model-photo --limit 10 --heldout data/heldout.json
```

- **The question.** For each problem the command writes two files into the run folder's
  `questions/`:
  - `<video>.jpg`: the board with the climber removed, scaled to 1,568 pixels on the long edge.
  - `<video>.txt`: what the lights mean, how holds are named, and the climber's height and span.
    It also gives the JSON shape of the answer: the lit holds, where each hand starts, and every
    move to the finish.

  `--give-holds` also lists the lit holds in words, which tests sequencing without the reading.
- **The answer.** Save each answer as `<video>.json` in the run folder, then run the command
  again. Text around the JSON, such as a code fence, is ignored. An answer is never scored
  against a question it was not asked: if the question would now read differently, the command
  stops and asks for a new folder.
- **The score.** The same similarity as the solver's, on the same ascents, next to the solver's
  held-out predictions. It also reports how many lit holds the model read correctly.

### First run: 10 problems

Claude Opus 5.5 answered the first 10 recorded ascents, by video id, in both modes. Each answer
came from a fresh session that saw only that problem's photo and question.

| Method | Hands and holds | Holds only | Exact | Lit holds read |
|---|---|---|---|---|
| flashbeta, fitted weights, held out | 0.776 | 0.843 | 20% | given |
| Claude Opus 5.5, photo and hold list | 0.701 | 0.777 | 20% | given |
| Claude Opus 5.5, photo only | 0.676 | 0.757 | 20% | 92% (6 missed, 2 not lit) |

- **Ten problems are too few to call it.** With the hold list, the solver scored higher on 3
  problems, lower on 2 and the same on 5.
- **These 10 are harder than average.** The solver averages 0.870 over all 201 ascents and 0.776
  on these.
- **The model read the board well.** From the photo alone it found 92% of the lit holds, though
  the LEDs are small.
- **Caveat.** The photos are frames from the creators' videos, and many carry the problem's
  name and grade as a caption. Photos you take yourself would not.

## Roadmap

| Phase | What | State |
|---|---|---|
| 1 | Sequence solver on the MoonBoard, scored against real climbs | Working: fitted to 201 ascents, tested on a second climber |
| 2 | Hold detection on gym photos, with a labelled dataset | Started: holds found and grouped by colour, labeller ready; needs about 15 photos of set problems |
| 3 | Comparison with vision-language models on the same problems | First run, 10 problems: the solver leads, 0.776 to 0.701; too few to call |

Next for phase 1: your own filmed climbs as the headline evaluation. The solver's most common
misses are moves people make unpredictably:

- **Same hand twice.** Across climber A's 201 ascents the climber moves the same hand twice in
  a row 74 times and the solver 5. No simple situation makes a repeat likely. It follows 3% of
  moves that leave the moving hand 30 cm or more above the other, and 18% of moves that leave
  the hands within 30 cm of level (climber B: 5% and 11%). Alternating is the better guess
  every time, so the solver alternates.
- **Matching to split a long move.** Climbers sometimes bring a hand to the other's hold on
  the way to a far one. Yet their move lengths and the solver's are distributed alike, so
  there is no general habit of avoiding long moves to model.

Telling these apart needs more than hold positions: body position, hold direction, or the
climber's own habits.

Kilter Board problems are out of scope for now: Kilter's terms of use forbid collecting its
climb data automatically.

## Prior work

- Duh and Chang, [Recurrent Neural Network for MoonBoard Climbing Route Classification and
  Generation](https://arxiv.org/abs/2102.01788). Its BetaMove step predicts hand sequences with a
  beam search and reports matching an expert's sequence on 19 of 20 test problems.
- Rimbot, Jaggi and Barba, [Using Machine Learning for move sequence visualization and generation
  in climbing](https://arxiv.org/abs/2503.00458).
- Maschek and Schedl, [The Way Up: A Dataset for Hold Usage Detection in Sport
  Climbing](https://openaccess.thecvf.com/content/CVPR2025W/CVSPORTS/papers/Maschek_The_Way_Up_A_Dataset_for_Hold_Usage_Detection_in_CVPRW_2025_paper.pdf).
- Petashvili and Rodda, [Board-to-Board: Evaluating Moonboard Grade Prediction
  Generalization](https://arxiv.org/abs/2311.12419).

## Credits

The ascents come from public YouTube videos. Thank you to the climbers who posted them:

| Channel | Used as | Clips | Read as ascents |
|---|---|---|---|
| [shortuglybeta](https://www.youtube.com/@shortuglybeta) | Climber A: one-problem shorts from a fixed camera | 268 | 199 |
| [JLimClimb](https://www.youtube.com/@JLimClimb) | Climber B: the second-climber test | 102 | 35 |
| [andyliu84](https://www.youtube.com/@andyliu84) | Benchmark beta videos | 11 | 2 |

The videos were analysed on one machine. No video, frame or pose track is in this repository.

Problems and per-hold ratings come from the MoonBoard 2016 set published with
[MoonBoardRNN](https://github.com/jrchang612/MoonBoardRNN) (Apache-2.0).

The hold detector is from andples'
[climbing-hold-segmentation](https://github.com/andples/climbing-hold-segmentation) (MIT),
trained on Blackcreed's
[Climbing Holds and Volumes](https://universe.roboflow.com/blackcreed-xpgxh/climbing-holds-and-volumes)
dataset (CC BY 4.0) with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
(AGPL-3.0). The release's `NOTICE.txt` carries the licence notice.

## Development

```sh
uv sync --all-extras
uv run pre-commit install
uv run pytest
uv run ruff check && uv run ruff format --check
```
