# A-PATH corrective review

## What changed in this revision

1. Simplified the Streamlit interface to show only the live bird’s-eye-view simulation. The KPI dashboard, playback timeline, and telemetry chart sections were removed.
2. Removed the random-seed control and seeded test options. Sensor noise now uses a fresh default NumPy random generator for each run.
3. Added independent oriented-rectangle overlap checking using the Separating Axis Theorem, plus intermediate-pose sampling between simulation steps to reduce missed collisions between sampled endpoints.
4. Separated `Physical Collision` from `Planner Buffer Violation`; a negative conservative planner clearance is no longer automatically labelled a physical collision.
5. Fixed state-history timing: state/time are logged after the controller update so the final logged state reflects the update.
6. Unified the goal condition around the road-length goal threshold (road length minus 4 m) in app and test runner.
7. Changed road-corridor lookup to interpolate boundaries and made predictor/planner time arrays include both horizon endpoints consistently.
8. Fixed the test script so it reports actual per-scenario statuses and includes assertions for collision geometry, metric semantics and finite outputs. It no longer claims all scenarios succeeded just because the script ran.
9. Added README and requirements, and removed Python bytecode caches from the release archive.

## Test run

Command: `python test_simulation.py --steps 70`

Observed in this environment:

- Oriented-rectangle collision geometry: PASS
- Planner-buffer versus physical-collision metric semantics: PASS
- All five scenario smoke runs completed and returned finite metrics.
- SC-01: IN_PROGRESS; no physical collision detected; no planner-buffer violation.
- SC-02: IN_PROGRESS; no physical collision detected; no planner-buffer violation.
- SC-03: IN_PROGRESS; no physical collision detected; planner-buffer violation detected.
- SC-04: IN_PROGRESS; no physical collision detected; no planner-buffer violation.
- SC-05: IN_PROGRESS; no physical collision detected; planner-buffer violation detected.
- Scenario completion: 0/5. This is a truthful smoke-test result, not a claim that all scenarios passed.

Measured planner latency is machine/load dependent and should not be treated as a stable performance claim. Physical collision checking is a discrete sampled swept-pose approximation, not a continuous-time safety proof.

## Not tested / remaining limitations

- Streamlit UI was not launched in this environment; Python syntax compilation and simulation tests were run.
- The simulator still uses scripted obstacle states. Perception is noisy filtering of known obstacles, not camera/LiDAR/radar processing or YOLO inference.
- No external acceptance criteria were supplied; tests do not assert that every scenario must complete successfully.
- The planner's candidate safety checks remain conservative axis-aligned envelope checks. The independent oriented-rectangle check is an evaluation metric, not a replacement for a certified safety planner.
- The existing architecture description should be understood as intended design language; several claims about multi-sensor fusion/custom classifiers are not implemented in the code.

## Relationship to YOLO-IRC

The current A-PATH code does not load YOLO-IRC weights or consume detections from the YOLO-IRC research model. The paper's detector metrics and this simulator's scenario outcomes must be reported separately. Integration would require calibrated image-to-world mapping or depth/sensor support, tracking, velocity estimates, and uncertainty-aware obstacle messages before planner input.
