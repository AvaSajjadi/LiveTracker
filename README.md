# LiveTracker

**Laboratory software that watches a camera or a recording of animals, scores their behavior frame by frame, and
raises alerts only for rules a researcher has approved.**

LiveTracker began with a problem a biologist brought to our team: finding the moments that matter in hours of video of
interacting mice (an attack, a mount, a close investigation) still means watching the footage or labelling it frame by
frame, and closed-loop experiments need those moments while they happen. The software was built for the UMass Boston
PEAAII Hackathon (October 2026), where it won first place, and has been developed since.

> Status: research software. It has been run on public datasets, on recorded videos, and on a live camera filming a
> screen that plays a recorded experiment. It has not been validated on a real cage in a laboratory.

## What it does

- **Live pose.** Finds both animals in every camera picture and gives 7 keypoints per mouse (or 5 per fly), using the
  EthoLive pose network.
- **Tracking quality.** Flags missing, frozen, jumping, out-of-frame and low-confidence points; a frame with lost
  tracking is never read as an animal standing still.
- **Behavior scores.** Runs the EthoLive behavior model causally on a trailing buffer and writes per-frame
  probabilities (mouse: attack, investigation, mount; fly: lunge, wing threat, tussle, hold).
- **Rules in plain English.** A researcher types "Alert me if the mice fight for more than 2 seconds". An offline
  parser proposes a structured rule; an optional language-model reader can propose one for loose wording, and code
  checks every field. No rule is active until the researcher confirms it.
- **Deterministic monitor.** Approved rules plus scores become alert, ask or log events, written to an append-only
  journal with crash recovery. No language model is in this loop.
- **Unattended runs.** A separate run program follows a schedule (for N hours, or from one time to another), keeps
  running when the browser closes, sends short messages (log file, or a phone through ntfy) and writes a report.
- **Investigation.** An evidence-grounded agent answers questions about saved validation runs; every number in an
  answer must come from a tool, and results are worded as associations only.
- **Experiment blocks.** Learning-free measurements for common assays: fly climbing counts, one animal in an arena
  (zones, entries, distance), entry order, still periods, choice index. A chat agent fills an experiment form and runs
  them, with code that refuses numbers the scientist never gave.

## Supported animals and behaviors

| Animal | What works | Evidence |
|---|---|---|
| Mouse pairs (one black, one white, top view) | pose, attack / investigation / mount, alerts | EthoLive 0.4: 0.847 class-averaged F1 on the CalMS21 Task 1 test set; 0.773 on 77 further CalMS21 Task 2 videos |
| Fly pairs (male-male, 30 fps) | pose, lunge / wing threat / tussle / hold | validation only; trained on two camera setups; does not transfer to an unseen camera without its own training data |
| Fly courtship pairs | wing extension, circling, attempted copulation, copulation | validation only (separate model) |
| Fly climbing vials | flies above a line, per vial | 0.44 flies mean error per vial on 10 fresh hand-counted pictures from the same 5 public clips (FreeClimber: 0.72); one counter |
| One animal in an arena | position, zone time, entries, distance | agrees with published DeepLabCut tracks on 27 of 28 open field and plus maze videos (median 6 px) |
| Crabs | not implemented | no labelled data available yet |

Models and their full evaluation are in the [EthoLive](https://github.com/AvaSajjadi/EthoLive) repository.

## Architecture

```mermaid
flowchart TB
    subgraph Input
        CAM["Live camera<br/>run_sources, camera_live, screen_map"]
        REC["Recording + keypoints<br/>uploads"]
    end
    subgraph EthoLive["EthoLive (separate package)"]
        EYES["Pose network<br/>etholive.model.Eyes"]
        SCORER["Streaming scorer<br/>etholive.live_scoring.LiveScorer"]
    end
    subgraph LiveTracker
        UI["Dashboard (Streamlit)<br/>app.py, pages/"]
        RULES["Rules: parser, optional LLM reader,<br/>researcher Confirm (agent, rule_workflow, rules)"]
        RUN["Run program<br/>monitor_runner, run_control, run_schedule"]
        MON["Monitor<br/>monitor"]
        LOG["Event journal and export<br/>event_log"]
        OUT["Live charts, messages, report<br/>live_view, notify, summary, biologist_report"]
        INV["Investigation and Live Agent<br/>investigation_*"]
        ASSAY["Experiment blocks and agent<br/>assay, plan_form, assay_agent, scout"]
    end
    CAM --> EYES --> SCORER
    REC --> SCORER
    SCORER -- "per-frame scores (INTERFACES.md section 2)" --> MON
    UI --> RULES -- "approved rules (section 3)" --> MON
    UI --> RUN --> MON
    MON -- "events (section 4)" --> LOG --> OUT
    LOG --> INV
    UI --> ASSAY
```

Data formats between components are defined in [`INTERFACES.md`](INTERFACES.md). The technical walkthrough, including
the EthoLive interface, is in [`docs/architecture.md`](docs/architecture.md).

## Installation

Python 3.10 or newer. LiveTracker depends on the EthoLive package, which is installed from its own repository.

```bash
git clone https://github.com/AvaSajjadi/EthoLive.git
git clone https://github.com/AvaSajjadi/live-tracker.git
cd live-tracker
python -m venv .venv && source .venv/bin/activate
pip install -e "../EthoLive[video]"
pip install -e ".[camera,dev]"                 # add ,claude for the optional language-model features
python scripts/fetch_models.py --from ../EthoLive/models   # model files, checked by SHA-256
pytest -q
```

The optional language-model features (rule reader, report writer, experiment agent with a hosted model) need an
`ANTHROPIC_API_KEY` in `.env` (see [`.env.example`](.env.example)). Everything else, including all tests, runs offline.
The experiment agent can also use a local model through Ollama.

## Quick start

```bash
streamlit run app.py          # http://localhost:8501
```

1. **Upload:** connect a camera, or choose a recording with its keypoints, or the synthetic demo.
2. **Rules:** type `Alert me if the mice fight for more than 2 seconds`, then **Propose rule** and **Confirm**.
3. **Replay:** check that both animals have a skeleton drawn on them.
4. **Real session:** start. Alerts, live charts and the report appear on the page.

A recorded walkthrough is in [`latest_demo/`](latest_demo/). Without a camera, `example_pose_demo.csv` (synthetic,
labelled as such everywhere) exercises the whole flow. Camera setup: [`docs/camera.md`](docs/camera.md). Unattended
runs: [`docs/lab_run.md`](docs/lab_run.md).

## Measurements

| What | Result | Conditions |
|---|---|---|
| End-to-end model throughput | 81 to 99 frames per second (chunks of 15 frames) | EthoLive repository, `scripts/bench_end_to_end.py`, Apple M5 laptop, recorded CalMS21 video |
| Run program on a camera source | 28 to 29.5 frames per second sustained for a 30 fps source | recorded demo video played as a camera, 2026-10-25 |
| Alert delay | a score reaches the monitor up to 15 frames (0.5 s) after its frame with a live camera, 5 frames with a recording | chunked scoring, `monitor_runner.LIVE_SCORER_CHUNK` |
| Attack alerts, CalMS21 test (EthoLive 0.4, rule v1) | precision 0.99, recall 0.67, 1.2 false alerts per hour | 19 test sessions, rule chosen on validation ([`docs/attack_rule_v1.md`](docs/attack_rule_v1.md)) |

## Limitations

- No validation on a real cage: the camera path was tested with a camera filming a screen and with recorded video.
- The mouse model expects a top-view black and white mouse pair like CalMS21; other strains, lighting or cameras need
  checking first. The fly models need training data from each new camera setup.
- Rule thresholds other than the attack rule v1 are placeholders, not tuned values.
- The tracking-quality step that fills short gaps uses the frame after a gap, so it is not strictly causal.
- Investigation results are associations, not causal claims, and work on saved validation runs only.
- The experiment agent was evaluated on six scripted conversations that were also used to fix it; it has not been
  tested with scientists.
- Phone messages are sent through ntfy; there is no mobile application.

## Team

| Person | Contributions |
|---|---|
| Ava Sajjadi | motion engine (tracking quality, causal filters, motion features), pose model and live camera, run program and scheduling, integration of the guided flow, the EthoLive model, experiment blocks and agent |
| Igor Ten | CalMS21 schema and loader, session split, basic pose features, Model A and Model B classifiers, evaluation metrics, leakage check, the attack rule v1 |
| Syed Taswar Mahbub | plain-language rules and the approval workflow, the first streaming monitor and event journal, replay, the investigation agent and Live Agent dashboard, dashboard design, Windows support |

Contributions are from the commit history of the hackathon repository; many modules were later revised by Ava
Sajjadi. How to contribute: [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Recognition

First place, UMass Boston PEAAII Hackathon, October 2026. Poster: [`assets/LiveTracker-Poster.pdf`](assets/LiveTracker-Poster.pdf).

## Data and attribution

- CalMS21: Sun et al., "The Multi-Agent Behavior Dataset: Mouse Dyadic Social Interactions", NeurIPS Datasets and
  Benchmarks 2021; Caltech DATA record s0vdx-0k302 (CC BY 4.0).
- MARS: Segalin et al., eLife 2021 (CC BY-NC 4.0). Fly vs. Fly: Eyjolfsdottir et al., ECCV 2014 (CC0).
- FreeClimber clips and DeepLabCut open field tracks (Sturman et al., 2020) were used for checks only.
- Ultralytics YOLO (AGPL-3.0) provides the pose network architecture.

## License

No license has been granted yet; all rights are reserved by the authors until the team agrees on one. Contact:
Ava Sajjadi, University of Massachusetts Boston.
