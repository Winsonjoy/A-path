import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import time

from simulation import (
    ALL_SCENARIOS,
    SensorFusion,
    MotionPredictor,
    AdaptivePathPlanner,
    ClosedLoopController,
    Obstacle,
    VehicleState
)
from simulation.collision import swept_ego_obstacle_collision

# Page Configuration
st.set_page_config(
    page_title="A-PATH | Autonomous Navigation for Indian Roads",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1E3A8A;
        margin-bottom: 0px;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #475569;
        margin-bottom: 20px;
    }
    .badge {
        display: inline-block;
        padding: 4px 10px;
        font-size: 0.85rem;
        font-weight: 600;
        border-radius: 6px;
        background-color: #E0E7FF;
        color: #3730A3;
        margin-right: 8px;
    }
    .metric-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 14px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="main-title">A-PATH: Adaptive Path Planning & Collision Avoidance</div>', unsafe_allow_html=True)
st.markdown("""
<div class="sub-title">
    <span>Autonomous Navigation on Unstructured Indian Roads</span>
</div>
""", unsafe_allow_html=True)

# Sidebar Controls
st.sidebar.header("🕹️ Simulation Cockpit")
scenario_key = st.sidebar.selectbox(
    "Select Benchmark Scenario",
    options=list(ALL_SCENARIOS.keys()),
    format_func=lambda k: f"{k}: {ALL_SCENARIOS[k]().name}"
)

sc_factory = ALL_SCENARIOS[scenario_key]
sc_info = sc_factory()
st.sidebar.info(f"**Scenario Description:**\n{sc_info.description}")

st.sidebar.subheader("⚙️ System Parameters")
target_speed_input = st.sidebar.slider("Target Speed (km/h)", min_value=20, max_value=60, value=int(sc_info.target_speed_kmh))
fov_dist = st.sidebar.slider("Sensor FOV Range (m)", min_value=30, max_value=90, value=65)
noise_level = st.sidebar.slider("Sensor Uncertainty Noise (m)", min_value=0.0, max_value=0.3, value=0.05, step=0.05)
inject_obstacle = st.sidebar.checkbox("⚠️ Inject Sudden Stray Cattle Crossing (Dynamic Hazard)")

sim_steps = st.sidebar.slider("Simulation Steps", min_value=20, max_value=100, value=60, step=5)


def simulate_full_scenario(sc_key, target_spd, fov, noise, inject_hazard, max_steps):
    sc = ALL_SCENARIOS[sc_key]()
    sc.target_speed_kmh = float(target_spd)

    if inject_hazard:
        sc.obstacles.append(
            Obstacle(
                id=99, category="cattle", x=38.0, y=-2.8, vx=0.3, vy=1.5,
                length=2.2, width=1.1, heading=np.radians(75), color="#ff5722", icon="🐄", is_erratic=True
            )
        )

    sensor_fusion = SensorFusion(fov_distance=fov, fov_angle_deg=85.0)
    predictor = MotionPredictor(horizon_time=2.5, dt=0.1)
    planner = AdaptivePathPlanner(target_speed_kmh=sc.target_speed_kmh, horizon_time=2.5, dt=0.1)
    controller = ClosedLoopController()

    state = sc.initial_state
    obstacles = sc.obstacles

    history = {
        'time': [],
        'state': [],
        'latency': [],
        'clearance': [],
        'traj': [],
        'candidates': [],
        'obstacles': [],
        'predictions': [],
        'physical_collisions': []
    }

    for step in range(max_steps):
        t = step * 0.1
        ego_prev = (state.x, state.y, state.yaw)
        obstacle_prev = {obs.id: (obs.x, obs.y, obs.heading, obs.length, obs.width) for obs in obstacles}
        # Update dynamic obstacle ground truth
        obs_snapshots = []
        for obs in obstacles:
            obs.x += obs.vx * 0.1
            obs.y += obs.vy * 0.1
            obs_snapshots.append(Obstacle(
                id=obs.id, category=obs.category, x=obs.x, y=obs.y, vx=obs.vx, vy=obs.vy,
                length=obs.length, width=obs.width, heading=obs.heading, color=obs.color,
                icon=obs.icon, is_erratic=obs.is_erratic
            ))
        history['obstacles'].append(obs_snapshots)

        # Perception
        perceived = sensor_fusion.perceive(state.x, state.y, state.yaw, obstacles, noise_std=noise)

        # Prediction
        preds = predictor.predict_trajectories(perceived)
        history['predictions'].append(preds)

        # Adaptive Planning
        best_traj, cands, latency_ms = planner.plan(
            state.x, state.y, state.vx, state.vy, state.yaw,
            preds, sc.road
        )
        history['latency'].append(latency_ms)
        history['clearance'].append(best_traj.min_clearance)
        history['traj'].append(best_traj)
        history['candidates'].append(cands)

        # Control update, then log the resulting state (not the stale pre-step state).
        controller.step(state, best_traj, 0.1)
        history['time'].append((step + 1) * 0.1)
        history['state'].append(state.to_dict())
        ego_now = (state.x, state.y, state.yaw)
        history['physical_collisions'].append(any(
            swept_ego_obstacle_collision(ego_prev, ego_now, obstacle_prev[obs.id],
                                         (obs.x, obs.y, obs.heading, obs.length, obs.width))
            for obs in obstacles))

        if state.x >= sc.road_length - 4.0 or (step > 25 and state.speed < 0.2):
            break

    return sc, history



def _local_transform(ax, x, y, heading):
    """Transform a vehicle's local top-view coordinates into road coordinates."""
    from matplotlib.transforms import Affine2D
    return Affine2D().rotate(heading).translate(x, y) + ax.transData


def _add_local(ax, patch, x, y, heading, z=10):
    patch.set_transform(_local_transform(ax, x, y, heading))
    patch.set_zorder(z)
    ax.add_patch(patch)


def draw_car(ax, x, y, heading, color="#2563eb", length=4.2, width=1.8,
             label=None, z=10):
    """Detailed top-down passenger car: body, glass, roof, wheels, lamps."""
    from matplotlib.patches import FancyBboxPatch, Polygon, Ellipse, Circle
    # Soft ground shadow
    _add_local(ax, Ellipse((0, -0.10), length*1.02, width*1.05,
                           facecolor="#020617", edgecolor="none", alpha=.35), x, y, heading, z)
    # Four visible tyres
    for wx in (-length*.29, length*.29):
        for wy in (-width*.53, width*.53):
            _add_local(ax, FancyBboxPatch((wx-.43, wy-.16), .86, .32,
                         boxstyle="round,pad=0.02,rounding_size=0.10",
                         facecolor="#080d16", edgecolor="#64748b", linewidth=.6), x,y,heading,z+1)
    # Main rounded body
    _add_local(ax, FancyBboxPatch((-length/2, -width/2), length, width,
                 boxstyle="round,pad=0.02,rounding_size=0.42",
                 facecolor=color, edgecolor="#e2e8f0", linewidth=1.1), x,y,heading,z+2)
    # Hood and boot highlights
    _add_local(ax, FancyBboxPatch((length*.24, -width*.37), length*.19, width*.74,
                 boxstyle="round,pad=0.01,rounding_size=0.16",
                 facecolor="#ffffff", edgecolor="none", alpha=.12), x,y,heading,z+3)
    _add_local(ax, FancyBboxPatch((-length*.43, -width*.36), length*.15, width*.72,
                 boxstyle="round,pad=0.01,rounding_size=0.13",
                 facecolor="#0f172a", edgecolor="none", alpha=.18), x,y,heading,z+3)
    # Cabin / panoramic glass
    _add_local(ax, FancyBboxPatch((-length*.22, -width*.36), length*.48, width*.72,
                 boxstyle="round,pad=0.01,rounding_size=0.28",
                 facecolor="#172b3d", edgecolor="#bfdbfe", linewidth=.75), x,y,heading,z+4)
    # Windshield and rear glass separated by roof pillar
    _add_local(ax, Polygon([(length*.06,-width*.33),(length*.22,-width*.30),
                            (length*.22,width*.30),(length*.06,width*.33)],
                           closed=True, facecolor="#8ecae6", edgecolor="none", alpha=.72),x,y,heading,z+5)
    _add_local(ax, Polygon([(-length*.19,-width*.30),(-length*.04,-width*.33),
                            (-length*.04,width*.33),(-length*.19,width*.30)],
                           closed=True, facecolor="#7dd3fc", edgecolor="none", alpha=.58),x,y,heading,z+5)
    # Headlights, tail lamps and bumpers
    for sy in (-1,1):
        _add_local(ax, FancyBboxPatch((length*.43, sy*width*.29-.10), .16,.20,
                     boxstyle="round,pad=0.01,rounding_size=.05",
                     facecolor="#fff7cc",edgecolor="#fef3c7",linewidth=.4),x,y,heading,z+6)
        _add_local(ax, FancyBboxPatch((-length*.49, sy*width*.29-.10), .12,.20,
                     boxstyle="round,pad=0.01,rounding_size=.04",
                     facecolor="#ef4444",edgecolor="#fecaca",linewidth=.3),x,y,heading,z+6)
    if label:
        ax.text(x, y+width*.9, label, color="white", fontsize=8,
                ha="center", va="bottom", weight="bold", zorder=z+10)


def draw_two_wheeler(ax, x, y, heading, color="#06b6d4", length=1.95, width=.78, z=10):
    """Top-down motorcycle/scooter with two wheels, chassis, rider and handlebar."""
    from matplotlib.patches import Ellipse, FancyBboxPatch, Circle
    # Tyres lie along the vehicle's longitudinal axis.
    for wx in (-length*.37, length*.37):
        _add_local(ax, Ellipse((wx,0), .62, .38, facecolor="#080d16",
                    edgecolor="#94a3b8", linewidth=.7),x,y,heading,z)
        _add_local(ax, Ellipse((wx,0), .30, .19, facecolor="#64748b",
                    edgecolor="#cbd5e1", linewidth=.4),x,y,heading,z+1)
    _add_local(ax, FancyBboxPatch((-length*.27,-.22),length*.54,.44,
                 boxstyle="round,pad=.02,rounding_size=.16",
                 facecolor=color,edgecolor="#e2e8f0",linewidth=.8),x,y,heading,z+2)
    _add_local(ax, FancyBboxPatch((-.18,-.25),.65,.50,
                 boxstyle="round,pad=.01,rounding_size=.16",
                 facecolor="#111827",edgecolor="#94a3b8",linewidth=.5),x,y,heading,z+3)
    # Rider torso and helmet
    _add_local(ax, Ellipse((-.02,.02),.58,.48,facecolor="#f59e0b",
                 edgecolor="#78350f",linewidth=.5),x,y,heading,z+4)
    _add_local(ax, Circle((.36,.02),.19,facecolor="#f1c27d",
                 edgecolor="#78350f",linewidth=.5),x,y,heading,z+5)
    _add_local(ax, Circle((.40,.02),.17,facecolor="#1e293b",
                 edgecolor="#e2e8f0",linewidth=.7),x,y,heading,z+6)
    # Handlebar and front lamp
    _add_local(ax, Ellipse((length*.43,0),.36,.66,facecolor="none",
                 edgecolor="#cbd5e1",linewidth=1.1),x,y,heading,z+3)
    _add_local(ax, Circle((length*.48,0),.10,facecolor="#fef3c7",
                 edgecolor="#fff7cc",linewidth=.4),x,y,heading,z+4)


def draw_cattle(ax, x, y, heading, color="#b77945", length=2.35, width=1.15, z=10):
    """Recognisable top-view cow: torso, shoulders, head, muzzle, legs, horns and tail."""
    from matplotlib.patches import Ellipse, Circle
    # Tail extends behind the animal
    _add_local(ax, Ellipse((-length*.52, width*.17),.72,.12,angle=0,
                 facecolor="#6b4226",edgecolor="#f3e2c7",linewidth=.35),x,y,heading,z)
    # Four legs visible around the torso
    for lx in (-length*.28, length*.25):
        for ly in (-width*.48, width*.48):
            _add_local(ax, Ellipse((lx,ly),.52,.25,facecolor="#e8d2b5",
                         edgecolor="#5b4636",linewidth=.65),x,y,heading,z+1)
            _add_local(ax, Ellipse((lx+.12,ly),.18,.23,facecolor="#554238",
                         edgecolor="none"),x,y,heading,z+2)
    # Main body and shoulder hump
    _add_local(ax, Ellipse((-length*.03,0),length*.78,width*.92,
                 facecolor=color,edgecolor="#f5e6d3",linewidth=1.0),x,y,heading,z+3)
    _add_local(ax, Ellipse((length*.20,0),length*.36,width*.78,
                 facecolor="#d7ad7b",edgecolor="#7c4a2d",linewidth=.55),x,y,heading,z+4)
    # Head and muzzle at the forward end
    _add_local(ax, Ellipse((length*.48,0),.78,.66,
                 facecolor="#c58b5b",edgecolor="#5b3825",linewidth=.8),x,y,heading,z+5)
    _add_local(ax, Ellipse((length*.72,0),.34,.42,
                 facecolor="#8f5a43",edgecolor="#5b3825",linewidth=.55),x,y,heading,z+6)
    # Ears, horns and eyes
    for sy in (-1,1):
        _add_local(ax, Ellipse((length*.43,sy*.39),.48,.22,
                     facecolor="#9b6848",edgecolor="#5b3825",linewidth=.5),x,y,heading,z+6)
        _add_local(ax, Ellipse((length*.34,sy*.28),.28,.12,
                     facecolor="#f5e6d3",edgecolor="#5b3825",linewidth=.5),x,y,heading,z+7)
        _add_local(ax, Circle((length*.55,sy*.19),.055,facecolor="#171717",
                     edgecolor="white",linewidth=.25),x,y,heading,z+8)
        _add_local(ax, Ellipse((length*.38,sy*.32),.20,.10,
                     facecolor="#f4eadb",edgecolor="#6b4b35",linewidth=.45),x,y,heading,z+8)


def draw_auto_rickshaw(ax, x, y, heading, color="#eab308", z=10):
    from matplotlib.patches import FancyBboxPatch, Circle, Ellipse, Polygon
    L,W=2.65,1.35
    for wx,wy in [(-.82,-.69),(-.82,.69),(.82,0)]:
        _add_local(ax, Circle((wx,wy),.19,facecolor="#090d14",edgecolor="#94a3b8",linewidth=.6),x,y,heading,z)
    _add_local(ax,FancyBboxPatch((-.98,-.58),1.96,1.16,boxstyle="round,pad=.03,rounding_size=.28",
                facecolor=color,edgecolor="#fef3c7",linewidth=1),x,y,heading,z+1)
    _add_local(ax,FancyBboxPatch((.30,-.48),.55,.96,boxstyle="round,pad=.01,rounding_size=.12",
                facecolor="#1e293b",edgecolor="#dbeafe",linewidth=.7),x,y,heading,z+2)
    _add_local(ax,Polygon([(.34,-.42),(.78,-.35),(.78,.35),(.34,.42)],closed=True,
                facecolor="#7dd3fc",edgecolor="none",alpha=.75),x,y,heading,z+3)
    _add_local(ax,FancyBboxPatch((-.78,-.48),.82,.96,boxstyle="round,pad=.01,rounding_size=.15",
                facecolor="#334155",edgecolor="#fef3c7",linewidth=.6),x,y,heading,z+2)
    _add_local(ax,Ellipse((1.02,0),.16,.30,facecolor="#fff7cc",edgecolor="none"),x,y,heading,z+3)


def draw_bus_or_truck(ax,x,y,heading,color="#64748b",z=10):
    from matplotlib.patches import FancyBboxPatch, Rectangle
    L,W=6.5,2.35
    for wx in (-2.2,2.2):
        for wy in (-1.2,1.2):
            _add_local(ax,FancyBboxPatch((wx-.38,wy-.14),.76,.28,
                boxstyle="round,pad=.01,rounding_size=.08",facecolor="#090d14",
                edgecolor="#94a3b8",linewidth=.5),x,y,heading,z)
    _add_local(ax,FancyBboxPatch((-L/2,-W/2),L,W,boxstyle="round,pad=.02,rounding_size=.24",
                facecolor=color,edgecolor="#e2e8f0",linewidth=1),x,y,heading,z+1)
    for wx in (-1.45,-.45,.55,1.45):
        _add_local(ax,FancyBboxPatch((wx,-.93),.68,.12,boxstyle="round,pad=.01",
            facecolor="#9bdcf5",edgecolor="#e0f2fe",linewidth=.35),x,y,heading,z+2)
    _add_local(ax,FancyBboxPatch((2.15,-.92),.72,1.84,boxstyle="round,pad=.01,rounding_size=.1",
                facecolor="#172b3d",edgecolor="#e2e8f0",linewidth=.5),x,y,heading,z+2)


def draw_pedestrian(ax,x,y,heading,z=10):
    from matplotlib.patches import Circle, Ellipse
    _add_local(ax,Ellipse((0,0),.60,.42,facecolor="#f59e0b",edgecolor="#78350f",linewidth=.5),x,y,heading,z)
    _add_local(ax,Circle((.32,0),.22,facecolor="#d6a477",edgecolor="#5b4636",linewidth=.6),x,y,heading,z+1)


def draw_pushcart(ax,x,y,heading,z=10):
    from matplotlib.patches import Rectangle, Circle
    _add_local(ax,Rectangle((-.72,-.48),1.44,.96,facecolor="#9a6b43",edgecolor="#f5deb3",linewidth=.8),x,y,heading,z)
    for wx in (-.48,.48):
        for wy in (-.55,.55):
            _add_local(ax,Circle((wx,wy),.15,facecolor="#111827",edgecolor="#cbd5e1",linewidth=.5),x,y,heading,z+1)
    _add_local(ax,Rectangle((-.38,-.34),.76,.68,facecolor="#d6a15d",edgecolor="#6b4226",linewidth=.5),x,y,heading,z+2)


def draw_road_user(ax, obs):
    """Dispatch to a distinct top-view illustration for each road-user class."""
    common = dict(x=obs.x, y=obs.y, heading=obs.heading)
    cat = obs.category
    if cat == "cattle":
        draw_cattle(ax, **common, color=obs.color, length=obs.length, width=obs.width)
    elif cat == "two_wheeler":
        draw_two_wheeler(ax, **common, color=obs.color, length=obs.length, width=obs.width)
    elif cat == "auto_rickshaw":
        draw_auto_rickshaw(ax, **common, color=obs.color)
    elif cat in ("bus", "truck"):
        draw_bus_or_truck(ax, **common, color=obs.color)
    elif cat == "pedestrian":
        draw_pedestrian(ax, **common)
    elif cat == "pushcart":
        draw_pushcart(ax, **common)
    else:
        draw_car(ax, **common, color=obs.color, length=obs.length, width=obs.width)

run_btn = st.button("▶ Start Live Simulation", type="primary")

if run_btn:
    with st.spinner("Starting live perception, prediction, planning and vehicle control..."):
        sc, history = simulate_full_scenario(
            scenario_key, target_speed_input, fov_dist, noise_level, inject_obstacle, sim_steps
        )

    live_view = st.empty()
    for step_idx in range(len(history['time'])):
        curr_state = history['state'][step_idx]
        curr_traj = history['traj'][step_idx]
        curr_cands = history['candidates'][step_idx]
        curr_obs = history['obstacles'][step_idx]
        curr_preds = history['predictions'][step_idx]

        fig, ax = plt.subplots(figsize=(14, 6.0), dpi=120)
        fig.patch.set_facecolor('#0f172a')
        ax.set_facecolor('#1e293b')

        ax.plot(sc.road.center_x, sc.road.left_y, color='#94a3b8', linestyle='--', linewidth=2.5, label='Road Left Boundary')
        ax.plot(sc.road.center_x, sc.road.right_y, color='#94a3b8', linestyle='--', linewidth=2.5, label='Road Right Boundary')
        ax.fill_between(sc.road.center_x, sc.road.right_y, sc.road.left_y, color='#334155', alpha=0.45)

        for candidate in curr_cands[::2]:
            ax.plot(candidate.x, candidate.y, color='#38bdf8', alpha=0.18, linewidth=1.0)
        ax.plot(curr_traj.x, curr_traj.y, color='#22c55e', linewidth=3.2,
                label=f'Planned Path ({curr_traj.mode})', zorder=5)

        for obs in curr_obs:
            draw_road_user(ax, obs)
            ax.text(obs.x, obs.y + max(obs.width, 0.9) * 0.85 + 0.42,
                    f"{obs.category.replace('_', ' ').title()}",
                    color='#f8fafc', fontsize=7.5, fontweight='bold',
                    ha='center', va='bottom', zorder=25,
                    bbox=dict(boxstyle='round,pad=0.22', facecolor='#0f172a',
                              edgecolor=obs.color, alpha=0.88, linewidth=0.7))
            if obs.id in curr_preds:
                prediction = curr_preds[obs.id]
                ax.plot(prediction['x'], prediction['y'], color=obs.color,
                        linestyle=':', linewidth=2.0, alpha=0.8)
                circle = patches.Circle(
                    (prediction['x'][-1], prediction['y'][-1]),
                    prediction['uncertainty_radii'][-1], color=obs.color, alpha=0.15
                )
                ax.add_patch(circle)

        ego_x, ego_y = curr_state['x'], curr_state['y']
        ego_yaw = np.radians(curr_state['yaw_deg'])
        draw_car(ax, ego_x, ego_y, ego_yaw, color="#2563eb",
                 length=4.2, width=1.8, label="A-PATH EGO", z=18)
        fov_wedge = patches.Wedge(
            (ego_x, ego_y), fov_dist,
            np.degrees(ego_yaw - np.radians(42.5)),
            np.degrees(ego_yaw + np.radians(42.5)),
            color='#38bdf8', alpha=0.08, zorder=2
        )
        ax.add_patch(fov_wedge)
        ax.quiver(ego_x, ego_y, np.cos(ego_yaw)*4.0, np.sin(ego_yaw)*4.0,
                  color='#60a5fa', angles='xy', scale_units='xy', scale=1, width=0.006, zorder=9)

        ax.set_xlim(max(0.0, ego_x - 10.0), ego_x + 40.0)
        ax.set_ylim(-6.5, 6.5)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('Longitudinal Distance (meters)', color='#cbd5e1')
        ax.set_ylabel('Lateral Road Space (meters)', color='#cbd5e1')
        ax.tick_params(colors='#94a3b8')
        ax.grid(color='#475569', linestyle=':', alpha=0.4)
        ax.set_axisbelow(True)
        ax.legend(loc='upper right', facecolor='#1e293b', edgecolor='#475569',
                  labelcolor='#e2e8f0', fontsize=8.5)
        ax.set_title(
            f"LIVE SIMULATION  |  Time: {history['time'][step_idx]:.1f}s  |  "
            f"Speed: {curr_state['speed_kmh']:.1f} km/h  |  Mode: {curr_traj.mode}",
            color='white', pad=10
        )
        live_view.pyplot(fig)
        plt.close(fig)
        time.sleep(0.1)

    st.success("Live simulation completed.")
