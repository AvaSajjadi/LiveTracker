# Climbing hand counts

Hand counts of flies above and below a red line (half the tube height) in pictures from the five public FreeClimber-FNG climbing clips (`data/raw/assay_clips/freeclimber_fng/`). Counted by Ava Sajjadi on 2026-11-19.

| Folder | Pictures | Vials | Use |
|---|---|---|---|
| `tuning/` | 20 (4 per clip) | 100 | used to fix and tune `assay.py`; `counts.csv` is the careful recount, `counts_first_pass.csv` the first pass (fixed vial totals, "below" not really counted) |
| `test/` | 10 (2 per clip, halfway between tuning frames) | 50 | scored once, 2026-11-19: mean error 0.44 flies above the line (FreeClimber 0.72); now spent |

`counts_blank_template.csv` is the empty form. The pictures are not in git; `python scripts/make_climb_count_pack.py [--test]` rebuilds them exactly (it will not overwrite filled counts). Score with `python scripts/score_climb_hand_counts.py [--test]`.

Limits: one counter; same five videos for tuning and test.
