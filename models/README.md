# Models

LiveTracker stores model settings here, not weights. The weights belong to
[EthoLive](https://github.com/AvaSajjadi/EthoLive) and are fetched and checked with:

    python scripts/fetch_models.py --from ../EthoLive/models

| File | Used for | Source |
|---|---|---|
| `etholive/mouse.pt` | live pose and behavior for mouse pairs (default) | EthoLive 0.4 |
| `etholive/fly.pt`, `etholive/fly_courtship.pt` | fly pairs: fights; courtship | EthoLive fly 0.10, courtship 0.2 |
| `pose/mouse_pose_best.pt` | the plain YOLO pose route (`pose/pose_model_mac_yolo.json`) | EthoLive |
| `pose/pose_model_mac.json` | pose settings: EthoLive file on Apple GPUs | in git |
| `pose/pose_model.json` | pose settings: OpenVINO export for Intel laptops (`pose/mouse_pose_best_openvino_model/`, export it with Ultralytics) | in git |
| `model_a.*`, `model_b.*` | hackathon logistic-regression classifiers; Model B is the fallback scorer when no EthoLive file is present | in git (6 KB each) |
| `mars/` | the original MARS networks for the offline route on recorded video; `python scripts/download_mars_models.py` | release `mars-models-v1` (CC BY-NC 4.0) |

Model B depends on the scikit-learn version it was trained with; the run program checks the version before loading
it and explains how to retrain (`python -m etholive.classify train --name model_b --features basic,motion`).
