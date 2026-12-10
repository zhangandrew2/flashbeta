# Pilot photos: what to shoot and how to label them

Phase 2 needs labelled photos of set problems at your gym. The pilot is about 15 photos. It
tells us how big the full labelling job is: the handoff's estimate of 2,000 to 3,000 holds
across 150 photos was a guess, and the labeller records how long each photo takes. The labels
also give the first measured accuracy for picking out a problem by colour.

## Before you go

- Ask the gym whether photos of the walls are fine.
- Set your phone to save JPEG: Settings → Camera → Formats → Most Compatible. If you already
  have HEIC photos, convert them on a Mac with
  `mkdir converted && sips -s format jpeg *.HEIC --out converted`.

## Taking the photos

- One set problem per photo, with the whole problem in frame from start to finish, including its
  start and finish tags.
- Face the wall square on, from about halfway up the problem. Step back rather than zoom.
- Mix the problems: different colours, crimpy and slopey ones, steep ones, ones on volumes.
- No people in the photo. Wait until nobody is climbing in the frame: other climbers must not
  be identifiable in anything published.
- Use the gym's normal light, without flash.
- Note each problem's grade. The labeller has a box for it.

Keep the photos outside the repository, for example in `data/gym/pilot/`, which git ignores.

## Labelling

```sh
uv sync --extra gym
uv run flashbeta label data/gym/pilot
```

The first run downloads the hold detector (100 MB) and finds the holds in every photo. Then a
page opens in your browser. It runs on your computer only.

1. Click any hold of the problem. Every hold of that colour is added.
2. Click any that are not part of the problem to remove them. Drag to draw a hold the detector
   missed. Press <kbd>X</kbd> on a box that is not a hold at all, such as a tag or a bolt.
3. Give every problem hold a type with <kbd>1</kbd>–<kbd>6</kbd>. <kbd>Tab</kbd> jumps to the
   next one without a type.
4. Mark the start holds with <kbd>S</kbd> and the finish with <kbd>F</kbd>.
5. Go to the next photo with <kbd>]</kbd>. Each change saves on its own, to a `labels` folder
   next to the photos.

A photo is done when every problem hold has a type and the problem has a start and a finish.

## Hold types

| Key | Type | What it is |
|---|---|---|
| 1 | jug | A big positive hold you can wrap your fingers around |
| 2 | crimp | A small edge held with the fingertips |
| 3 | sloper | A rounded hold with no edge, held by friction |
| 4 | pinch | Held by squeezing between thumb and fingers |
| 5 | pocket | A hole for one to three fingers |
| 6 | foot | A foot chip, used only for feet |

When a hold could be two types, pick the way you would hold it on this problem.
