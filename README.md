# A-PATH — Adaptive Path Planning and Collision Avoidance

A Python/NumPy prototype for visualising sampled trajectory planning and closed-loop control in five scripted road scenarios. The Streamlit interface contains only the live bird’s-eye-view simulation; this code is not a validated autonomous-driving safety system.

## Run

```bash
python -m pip install -r requirements.txt
python test_simulation.py --steps 60
streamlit run app.py
```

Use the sidebar controls to choose the scenario, target speed, sensor range, sensor uncertainty and optional sudden cattle hazard. Each run uses fresh sensor-noise samples. Planning latency varies with hardware/load.

## Metrics and limitations

- `Physical Collision` is computed by an independent oriented-rectangle overlap test on the simulated ground-truth vehicle/obstacle positions.
- `Planner Buffer Violation` reports overlap with the planner's conservative axis-aligned expanded safety envelope. It is not the same as a physical collision.
- `SUCCESS` means the simulated ego vehicle reached the scenario goal threshold; `SAFE_STOP` means it stopped before the goal; `IN_PROGRESS` means neither condition was met before the run ended; `COLLISION` means physical rectangles overlapped.
- The scenario obstacles are scripted. `SensorFusion` adds noise to known obstacle states; it does not run a camera, LiDAR, radar, or YOLO model.
- The included tests are smoke/regression checks, not evidence that every scenario is successfully navigated or that the planner is safe for real vehicles.

## Relationship to YOLO-IRC

A-PATH does not currently load YOLO-IRC weights or consume detector outputs. YOLO-IRC evaluates image-based object detection, while A-PATH evaluates a scripted simulation. Connecting them requires calibrated conversion from detections to world-coordinate obstacle tracks, including position, velocity and uncertainty, followed by end-to-end evaluation.


## Live simulation vehicle visuals

The live bird's-eye view now renders category-specific vector illustrations rather than generic rectangles:
- Passenger cars use a shaped body, cabin glazing, wheels, lights and bumpers.
- Two-wheelers show separate wheels, chassis, rider and helmet.
- Cattle use a body, head/muzzle, ears, horns, legs and tail.
- Auto-rickshaws, buses/trucks, pedestrians and pushcarts have their own silhouettes.
- The autonomous ego vehicle uses the same detailed car renderer.

These are schematic top-down illustrations for a 2D simulation, not photographic 3D models. The underlying scenario positions, dimensions, motion, collision geometry and planner logic are unchanged by this visual-only update.
