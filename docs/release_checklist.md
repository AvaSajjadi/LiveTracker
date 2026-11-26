# Release checklist

Before tagging a release of LiveTracker:

- [ ] `pytest -q` passes in a fresh environment with the matching EthoLive version installed.
- [ ] `python scripts/fetch_models.py` succeeds against the matching EthoLive release.
- [ ] The guided flow runs with `example_pose_demo.csv` (no camera, no keys).
- [ ] A camera run reaches the Real session page and writes a report (`scripts/live_camera_acceptance.py`).
- [ ] README measurements and limitations still describe the release.
- [ ] Team table confirmed by every person named.
- [ ] No data, outputs, credentials, `.env` or personal paths tracked (`git ls-files` review).
- [ ] A license agreed by all authors and added.
