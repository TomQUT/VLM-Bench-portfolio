# Hazard-onset labels

`clips.csv` holds one ground-truth timeline per clip, in seconds from the
start of the video. Nothing else needs to be labeled — the benchmark runner
already recorded every window (`data/results/*.json`), and
`vlm_bench/scoring.py` turns these timestamps into a hazard/no-hazard call
for every window automatically.

## Columns

| column | meaning |
|---|---|
| `onset_s` | The moment the hazard starts developing — e.g. a worker enters the danger zone of moving machinery, or a vehicle starts tipping. Leave blank if the clip has no hazard at all (a true negative clip). |
| `critical_s` | The moment contact becomes imminent, or the worker is caught. Optional — only needed if you later want to score "did the model catch it in time," not just "did it ever flag it." Leave blank if you're not using it yet. |
| `end_s` | The moment the hazard ends, if it does within the clip. Leave blank if it runs to the end of the clip. |

## How to pick the times

Watch each clip with a scrubbable timeline (VLC, the Files app preview, or
the player you already used last time) and note, to the nearest ~0.5s:

- **onset_s** — first frame where you'd call it "a hazard is present or
  developing," using the same definition the severity-guide prompt uses.
- **critical_s** — first frame where the second contact is imminent or has
  happened. Skip if the clip never gets there.
- **end_s** — first frame after the hazard has resolved (person clear,
  machine stopped). Skip if it's still live when the clip cuts.

A few minutes per clip for `onset_s` alone; `critical_s`/`end_s` add a bit
more if you want them. You don't need frame-accurate numbers — the scoring
script rounds each window to the nearest frame at the benchmark's fps (2
by default), so anything within ~0.25s of the real onset lands on the same
window either way.

## Negative clips

You still have none. Every window in a hazard-free clip is a true negative,
so no manual timestamping is needed for those — just add a row with
`onset_s` left blank (as already done for any clip you don't have a hazard
time for) and drop the clip into `data/videos/`.

## Once the CSV is filled in

```bash
python -m vlm_bench.scoring
```

This scores every `data/results/rtx3070/*.json` file against
`labels/clips.csv` and prints accuracy/precision/recall/F1 per model, using
the `json`-prompt's `hazard_present` field as the model's answer for each
window. See `vlm_bench/scoring.py --help` for options (other result files,
other label files, a `--csv` report file, etc).
