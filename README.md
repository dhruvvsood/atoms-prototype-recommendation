# Atoms game recommender: prototype

Prototype for the Atoms engineering assignment. Given the first three games of a session, it ranks the rest of the session's games so the ones the player will enjoy playing come first.

There are two rankers:

- **v1, a hand-written formula.** No training. Scores each game by its play quality, the player's taste for its family and mechanic, what happened in the first three games, and a penalty when the game is harder than the player's skill.
- **v2, a small LightGBM LambdaRank model** over the same features (150 trees of 7 leaves).

The design behind it (research, system design, evaluation) is in [`docs/report.pdf`](docs/report.pdf).

## Results

Validation set (days 24–26, 604 sessions), scored with the provided `evaluate.py`:

| Ranker | NDCG@5 | Cold users NDCG@5 | vs baseline |
| --- | --- | --- | --- |
| Popularity baseline | 0.403 | 0.380 | – |
| v1 formula | 0.503 | 0.410 | +25% |
| v2 LightGBM | **0.525** | **0.458** | +30% |

- Gain over the baseline: +0.125, 95% bootstrap interval +0.097 to +0.155.
- Five random seeds: 0.520 to 0.525.
- The formula gets about 80% of the model's gain with no training, which is why I'd ship it first.

By player history:

| History | Baseline | v2 |
| --- | --- | --- |
| None (60 sessions) | 0.429 | 0.416 |
| Under 30 impressions | 0.322 | 0.506 |
| 30–150 impressions | 0.392 | 0.533 |
| 150+ impressions | 0.407 | 0.539 |

## Running it

You need Python 3.9 or newer.

**1. Add the data.** The dataset and helper scripts from the assignment are not in this repo. Copy all of them into `data/`:

```
data/
  games.csv  users.csv  friends.csv  train_impressions.csv  val_events.csv
  val_prefix.csv  val_slates.csv  val_labels.csv  test_prefix.csv  test_slates.csv
  evaluate.py  common.py  baseline_popularity.py
```

**2. Install the libraries** (pandas, numpy, lightgbm):

```bash
pip install -r requirements.txt
```

On macOS, if LightGBM fails to import, run `brew install libomp`.

**3. Run everything** (about 15–30 seconds):

```bash
bash run_all.sh                                       # macOS / Linux
powershell -ExecutionPolicy Bypass -File run_all.ps1  # Windows
```

This runs the baseline, the formula and the model, scores all three on validation, runs the checks, and copies the final file to `rankings_test.csv`. The output should end with `ALL CHECKS PASSED`, and the model's line should show `"ndcg@5": 0.5249`.

## What's in the repo

```
src/
  features.py     raw logs -> about 60 features per (session, game)
  formula.py      v1: one readable scoring line, no training
  model.py        v2: trains LightGBM on past days, writes val and test rankings
  checks.py       submission format, no test labels read, time order, both rankers beat the baseline
  robustness.py   5 seeds, bootstrap interval, scores by player history and slate size
docs/
  report.pdf          summary and design document
  architecture.png    pipeline diagram
rankings_test.csv     final test rankings (session_id, game_id, score)
run_all.sh / run_all.ps1
```

The features cover game play quality and preview appeal (kept separate), the player's taste per family and mechanic, skill against game difficulty, what happened in the first three games of the session, repeat history and friend signals.

## How it avoids leaking the future

- The training task is rebuilt from past days exactly like the real one: sessions with 7+ games, first 3 as the prefix, the rest as the slate.
- There are four training folds over days 8–23, and each fold only sees history from earlier days.
- Validation features use days 0–23 only. Test features use days 0–26 (train plus validation), which the assignment allows.
- Test labels are never read. `checks.py` verifies this and the time order.

## Choosing the model size

`model.py` prints the score on its own training folds next to validation. Bigger models memorised the training folds:

| Model | Train NDCG@5 | Val NDCG@5 |
| --- | --- | --- |
| 800 trees, 31 leaves | 0.920 | 0.493 |
| 400 trees, 15 leaves | 0.720 | 0.516 |
| **150 trees, 7 leaves (used)** | 0.567 | **0.525** |

The size was chosen on validation. The test set was not used for any choice.

## Other commands

```bash
python3 src/formula.py --taste 15 --session 0.5 --overreach 0.15   # formula weights
python3 src/model.py --rounds 150 --leaves 7 --lr 0.03 --seed 7    # model settings
python3 src/model.py --ablate      # retrain without each feature group
python3 src/robustness.py          # seeds, confidence interval, breakdowns
```

Removing a feature group, starting from 0.525: taste profile −0.053, in-session state −0.018. Friends, repeat history, item-item similarity and skill fit change the score by less than ±0.005, which is within noise.

## Known weaknesses

- **Players with no history** do slightly worse than the baseline (0.416 vs 0.429). For brand-new players I'd use the formula and a few calibration games instead.
- **New games** get only 2% of top-5 slots. A model trained on past logs can't explore; the design adds a separate exploration slot for that.
- **Long slates** (20+ games) score 0.337, against 0.205 for the baseline.
- **27% of sessions** still rank below the baseline.
- **The test window is harder:** 4.7% of its rows are games with no history, against 2.2% in validation, so expect a lower test score.

The offline score is also a weak proxy. The slates were picked by an older feed, the label counts any play over 20 seconds (so attractive previews get some credit), and it scores a single session while the real goal is players coming back. It's good for ruling ideas out; only an online test can confirm one.

## Note on AI use

I used Claude for data exploration, parts of the code and drafting the write-up. The design decisions are mine, and I checked every number in the report against the evaluator's output. The report lists where the AI got things wrong.
