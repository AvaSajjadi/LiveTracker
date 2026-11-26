# Architecture

This page follows one frame from the camera to an alert, then describes the parts around that path. Module names
refer to `src/live_tracker/` unless they start with `etholive.` (the model package, a separate repository).

## The run path

```mermaid
sequenceDiagram
    participant S as Source (run_sources)
    participant P as Pose (pose_model -> etholive.model.Eyes)
    participant L as Scorer (etholive.live_scoring.LiveScorer)
    participant M as Monitor (monitor)
    participant J as Journal (event_log)
    participant N as Messages (notify)
    S->>P: newest picture (frames that arrive while busy are dropped)
    P->>L: keypoints of both animals, or none (lost tracking)
    Note over L: keeps the last 6 s, scores a chunk<br/>of 15 frames (camera) or 5 (recording)
    L->>M: one score row per frame: session, frame, time_s, behavior scores, tracking_ok
    M->>J: event fired / closed (append-only, written before it is returned)
    J->>N: alert or question to the researcher
```

1. **Video input** (`run_sources.py`, `camera_live.py`). A camera source reads the newest picture in a background
   thread and records at a fixed 30 fps. A filmed screen can be stretched to the training frame from four marked
   corners (`screen_map.py`, `corner_picker.py`). A recording source replays a video with its keypoints, paced at its
   frame rate. A lost camera becomes a gap in frame numbers, never a still animal. Sources refuse CalMS21 test sessions.
2. **Pose** (`pose_model.py`, backend `etholive`). The pose settings file names the model file
   (`models/pose/pose_model_mac.json` -> `models/etholive/mouse.pt`); `etholive.model.pose_factory` loads Section 1 and
   returns `find_mice(picture)`. Output: a table of animal, keypoint, x, y, confidence in the training frame.
3. **Behavior scores** (`monitor_runner.build_scorer`). For an EthoLive file it builds
   `LiveScorer(behavior, behavior.feature_columns, ...)`. The scorer recomputes the causal features of its 6 s buffer
   (quality flags, smoothing, motion, geometry) and runs Section 2 on the frames waiting to be scored. A fly model
   refuses a run whose frame rate differs from its training rate, and a live fly camera is measured first
   (`setup="auto"`). Without an EthoLive file, the scorer falls back to Model B (a scikit-learn pipeline), whose
   version is checked before loading.
4. **Monitor** (`monitor.py`). Deterministic and causal: a frame is evidence for a rule when tracking is ok and the score
   is at or above the rule's ask threshold; a bout is a run of evidence frames; it fires once when it has lasted the
   rule's minimum duration. The event is an alert, a question or a log entry depending on the rule's mode and the bout's
   mean score. Rows are validated before any state change; a failed write leaves the monitor unchanged so the same row
   can be retried.
5. **Journal** (`event_log.py`). Append-only JSON lines with a run header, fired and closed events and researcher
   answers; recovery after a crash; export to the event-log format of `INTERFACES.md` section 4.
6. **Messages and report** (`notify.py`, `summary.py`, `biologist_report.py`). Messages go to a log file and, if a topic
   is set, to a phone through ntfy. The report is computed from the journal; the optional language-model report may only
   restate facts from the run and falls back to the program's own report.

## The run program

`python -m live_tracker.monitor_runner --config outputs/runs/<run>/config.json` does the work; the dashboard only
starts it, stops it (a `STOP` file), passes answers (`answers.jsonl`) and reads `status.json`, `journal.jsonl` and the
report (`run_control.py`). It refuses an unapproved schedule or unapproved rules, only lets the monitor see frames inside
the schedule window, and starts a new run folder after a restart instead of resuming.

## Rules and approval

`agent.py` turns a sentence into a proposed rule with an offline parser (typos and everyday words are handled by
`flex_reader.py`) or asks a clarifying question. `claude_interpreter.py` and `claude_agent.py` are optional readers that
use a hosted language model for loose wording; their output passes through `rules.validate_rule`, every guess is shown
to the researcher as an assumption, and the offline parser stays the default. `rule_workflow.py` holds the
propose / confirm / reject states independently of the user interface. A rule starts as `proposed`; only Confirm makes
it `approved`, and the monitor refuses anything else.

## User interface

Streamlit (`app.py`, `pages/`). The guided flow is Upload (`0_Upload.py`), Rules (`1_Rules.py`), Replay (`2_Replay.py`)
and Real session (`4_Real_Session.py`, live charts, alerts, report). Other pages: Investigation, Live Agent, Run
(start, stop, watch, answer), Camera (setup check) and Motion tool (offline analysis of a positions file). Shared
styling is in `ui_style.py`; each page's logic lives in a module that is tested without a browser (`*_ui.py`,
`*_view.py`, `flow.py`).

## Investigation

`investigation_*.py` answer questions about saved validation runs. A language model chooses among four tools
(`query_events`, `get_window_features`, `check_tracking_quality`, `compare_windows`; `docs/investigate_tool_contracts.md`);
claims are checked against the evidence those tools return, wording is association-only, and a saved report is
re-verified before it is shown. Runs are budgeted and need explicit authorization. Design: `docs/findings_v2_design.md`.

## Experiment blocks and the experiment agent

`assay.py` holds learning-free measurements: `ClimbPlan` (flies above a line per vial, with camera steadying),
`ArenaPlan` (one animal, zones, entries, distance), `zone_sequence` and `alternation`, `still_periods`,
`choice_index`, `load_table`. `scout.py` looks at a video first and routes it by species and number of animals.
`assay_agent.py` is a chat agent that fills an experiment form (`plan_form.py`) and runs the blocks; code, not the
prompt, refuses a measurement before the form is complete and refuses numbers that neither a tool nor the scientist
produced. The language model is swappable: hosted (`ClaudeBrain`), local through Ollama (`OllamaBrain`), or scripted
for tests.

## Interface with EthoLive

LiveTracker uses EthoLive as an installed package and through its model files:

| LiveTracker needs | EthoLive provides |
|---|---|
| pictures to keypoints | `etholive.model.pose_factory(settings, root)`, `load_eyes(path, device)` |
| keypoints to per-frame scores | `etholive.scope_model.load_behavior(path)`, `etholive.live_scoring.LiveScorer` |
| data loading and quality flags for uploads and replay | `etholive.calms21`, `etholive.quality`, `etholive.skeleton`, `etholive.flyvsfly` |
| the species list (classes, frame rate) | `etholive.species` |
| model files | `models/etholive/{mouse,fly,fly_courtship}.pt`, `models/pose/*.pt`, fetched by `scripts/fetch_models.py` and checked against EthoLive's `models/CHECKSUMS.sha256` |

The score rows LiveTracker consumes follow `INTERFACES.md` section 2. A new EthoLive version is adopted by installing
the new package and fetching its model files; LiveTracker code does not change unless the score format does.

## Configuration

- Run config: `outputs/runs/<run>/config.json` (source, model, rules, schedule, frame rate), written by the dashboard.
- Pose settings: `models/pose/*.json` (backend, file, device, input size, confidence, hold).
- Secrets: `.env` (`ANTHROPIC_API_KEY`; `OPENROUTER_API_KEY` for the investigation agent); never committed.
- Environment: `LIVE_TRACKER_NTFY_TOPIC` and `LIVE_TRACKER_NTFY_SERVER` (phone messages, off by default),
  `LIVE_TRACKER_LOCAL_MODEL` (Ollama model for the experiment agent), `LIVE_TRACKER_RECORDINGS` (recordings folder).

## Errors

- Refusals are typed and explained: `RunRefusedError` (schedule, rules, source, model version or frame rate),
  `MonitorInputError` (bad row), `LiveScoringError` (pose rows or model that do not fit), `EventPersistenceError` and
  `JournalRecoveryRequired` (storage).
- A dropped camera reconnects; the frames in between are a gap that ends any bout and is listed in the report.
- A run that crashes leaves its journal recoverable; restarting creates a new run.
