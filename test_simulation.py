"""Deterministic smoke tests for the A-PATH simulation.

Run from this directory with: python test_simulation.py
These tests verify execution, metric consistency and collision geometry; they do not
assert that every scenario is successfully navigated.
"""
import argparse
import numpy as np
from simulation import (
    ALL_SCENARIOS, SensorFusion, MotionPredictor, AdaptivePathPlanner,
    ClosedLoopController, MetricsEvaluator,
)
from simulation.collision import rectangle_corners, oriented_rectangles_overlap, swept_ego_obstacle_collision


def run_simulation(scenario_key="SC-01", max_steps=80, dt=0.1):
    sc = ALL_SCENARIOS[scenario_key]()
    sensor_fusion = SensorFusion(fov_distance=65.0, fov_angle_deg=85.0)
    predictor = MotionPredictor(horizon_time=2.5, dt=dt)
    planner = AdaptivePathPlanner(target_speed_kmh=sc.target_speed_kmh,
                                  horizon_time=2.5, dt=dt)
    controller = ClosedLoopController()
    state = sc.initial_state
    obstacles = sc.obstacles
    time_log, state_log, latency_log, clearance_log, physical_collision_log = [], [], [], [], []

    for step in range(max_steps):
        ego_prev = (state.x, state.y, state.yaw)
        obstacle_prev = {obs.id: (obs.x, obs.y, obs.heading, obs.length, obs.width) for obs in obstacles}
        for obs in obstacles:
            obs.x += obs.vx * dt
            obs.y += obs.vy * dt
        perceived = sensor_fusion.perceive(state.x, state.y, state.yaw, obstacles)
        predictions = predictor.predict_trajectories(perceived)
        best, _, latency = planner.plan(state.x, state.y, state.vx, state.vy,
                                        state.yaw, predictions, sc.road)
        latency_log.append(latency)
        clearance_log.append(best.min_clearance)
        controller.step(state, best, dt)
        time_log.append((step + 1) * dt)
        state_log.append(state.to_dict())
        ego_now = (state.x, state.y, state.yaw)
        physical_collision_log.append(any(
            swept_ego_obstacle_collision(ego_prev, ego_now, obstacle_prev[obs.id],
                                         (obs.x, obs.y, obs.heading, obs.length, obs.width))
            for obs in obstacles))
        if state.x >= sc.road_length - 4.0 or (step > 25 and state.speed < 0.2):
            break

    result = MetricsEvaluator.evaluate(
        sc.id_str, sc.name, time_log, state_log, latency_log, clearance_log,
        sc.road_length, physical_collision_log=physical_collision_log)
    return result


def test_collision_geometry():
    a = rectangle_corners(0, 0, 4, 2, 0)
    overlapping = rectangle_corners(1, 0, 2, 1, 0.3)
    separated = rectangle_corners(10, 0, 2, 1, 0)
    assert oriented_rectangles_overlap(a, overlapping)
    assert not oriented_rectangles_overlap(a, separated)
    # Swept check detects an overlap between separated endpoints.
    assert swept_ego_obstacle_collision((-5, 0, 0), (5, 0, 0),
                                        (0, 0, 0, 1, 1), (0, 0, 0, 1, 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=60)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    test_collision_geometry()
    # A planner buffer overlap must not be misreported as a physical collision.
    from simulation.metrics import MetricsEvaluator
    metric = MetricsEvaluator.evaluate(
        "TEST", "metric semantics", [0.1, 0.2],
        [{"x": 0.1, "y": 0.0, "speed_kmh": 20.0}, {"x": 0.2, "y": 0.0, "speed_kmh": 20.0}],
        [1.0, 1.0], [-0.2, -0.1], 100.0, physical_collision_log=[False, False])
    assert metric.planner_buffer_violation is True
    assert metric.physical_collision is False
    assert metric.is_collision_free is True
    print("PASS: oriented-rectangle collision geometry")
    print("PASS: planner-buffer overlap is distinct from physical collision")
    results = []
    for key in ALL_SCENARIOS:
        result = run_simulation(key, max_steps=args.steps)
        results.append(result)
        print(f"{key}: {result.status}; completed={result.completed_goal}; "
              f"physical_collision={result.physical_collision}; "
              f"planner_buffer_violation={result.planner_buffer_violation}; "
              f"distance={result.distance_traveled_m:.1f}m; "
              f"mean_plan_latency={result.avg_latency_ms:.2f}ms")
        assert result.status in {"SUCCESS", "SAFE_STOP", "COLLISION", "IN_PROGRESS"}
        assert np.isfinite(result.distance_traveled_m)
        assert np.isfinite(result.avg_latency_ms)
    counts = {status: sum(r.status == status for r in results)
              for status in ("SUCCESS", "SAFE_STOP", "COLLISION", "IN_PROGRESS")}
    print("Summary:", ", ".join(f"{k}={v}" for k, v in counts.items()))
    print("TESTS PASSED: simulation smoke checks completed. Scenario outcomes are reported above; this does not mean all scenarios succeeded.")

if __name__ == "__main__":
    main()
