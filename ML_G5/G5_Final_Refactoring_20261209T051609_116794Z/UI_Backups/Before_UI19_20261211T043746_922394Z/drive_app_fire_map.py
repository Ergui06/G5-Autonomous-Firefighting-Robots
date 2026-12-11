
import os
import sys
import json
import secrets

from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# ------------------------------------------------------------
# 1. Project initialization
# ------------------------------------------------------------

PROJECT = Path(
    os.environ.get(
        "G5_PROJECT_ROOT",
        str(Path(__file__).resolve().parent)
    )
)

sys.path.insert(0, str(PROJECT / "engine"))

import recovery

from simulation import (
    ComparisonSession,
    ALGORITHMS,
    PRESETS
)

st.set_page_config(
    page_title="Fire Response G5",
    page_icon="🔥",
    layout="wide"
)

# ------------------------------------------------------------
# 2. Interface styling
# ------------------------------------------------------------

st.markdown("""
<style>
.block-container {
    max-width: 1600px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background: #172431;
    border: 1px solid #304355;
    border-radius: 12px;
    padding: 16px;
}

[data-testid="stMetricValue"] {
    color: #ff9b54;
}

[data-testid="stSidebar"] {
    background: #131e2a;
}

.stButton > button {
    border-radius: 8px;
    font-weight: 600;
    width: 100%;
}

h1, h2, h3 {
    letter-spacing: 0.4px;
}

.g5-header {
    background: linear-gradient(
        110deg, #1b2938, #101720
    );
    border: 1px solid #34485a;
    border-left: 5px solid #ff9147;
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 22px;
}

.g5-title {
    color: #ff9b54;
    font-size: 32px;
    font-weight: 800;
    letter-spacing: 3px;
}

.g5-subtitle {
    color: #a7b8ca;
    margin-top: 6px;
}


/* G5_UI13_LAYOUT */

.block-container {
    max-width: 100% !important;
    padding: 2.6rem 1.2rem 0.8rem !important;
}

.g5-header {
    padding: 12px 18px !important;
    margin-bottom: 8px !important;
    border-radius: 9px !important;
}

.g5-title {
    font-size: 25px !important;
    letter-spacing: 2px !important;
}

.g5-subtitle {
    font-size: 11px !important;
    margin-top: 4px !important;
}

[data-testid="stMetric"] {
    padding: 8px 12px !important;
    border-radius: 8px !important;
}

[data-testid="stMetricValue"] {
    font-size: 25px !important;
}

[data-testid="stSidebar"] {
    min-width: 250px;
}

[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.65rem;
}

[data-testid="stSidebar"] p {
    font-size: 13px;
}

[data-testid="stTabs"] button {
    font-size: 14px;
    font-weight: 600;
}

iframe {
    border: none !important;
    width: 100% !important;
}



/* G5_UI15_LAYOUT */
.g5-status {
    display: flex; align-items: center; gap: 8px;
    padding: 8px 10px; margin-bottom: 8px;
    border-radius: 8px; background: #10261d; border: 1px solid #1f5a3c;
    color: #7fe3a6; font-size: 12px; letter-spacing: 0.6px; font-weight: 700;
}
.g5-dot {
    width: 9px; height: 9px; border-radius: 50%;
    background: #35d07f; box-shadow: 0 0 6px #35d07f;
}
.g5-chip {
    display: inline-block; padding: 3px 10px; margin: 0 6px 6px 0;
    border-radius: 999px; border: 1px solid #3a5167;
    background: #172431; color: #c6d4e3; font-size: 12px;
}
.g5-chip b { color: #ff9b54; font-weight: 700; }
.g5-step {
    background: #172431; border: 1px solid #304355; border-radius: 10px;
    padding: 14px 16px; min-height: 118px; font-size: 14px; line-height: 1.45;
}
.g5-step b { color: #ff9b54; }
[data-testid="stSidebar"] [data-testid="stForm"] { padding: 0; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { line-height: 1.25; }
[data-testid="stSidebarUserContent"] { padding-top: 0.4rem !important; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.35rem !important; }
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] { min-height: 0 !important; margin-bottom: 2px !important; }
[data-testid="stSidebar"] [data-baseweb="select"] > div { min-height: 34px !important; }
[data-testid="stSidebar"] [data-testid="stButton"] button,
[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button { width: 100% !important; min-height: 34px !important; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { font-size: 11px !important; }
[data-testid="stFormSubmitButton"] > button {
    width: 100%; border-radius: 8px; font-weight: 700;
}

</style>

<div class="g5-header">
    <div class="g5-title">
        🔥 FIRE RESPONSE G5
    </div>
    <div class="g5-subtitle">
        AUTONOMOUS FIREFIGHTING ROBOT SYSTEM
        &nbsp; | &nbsp;
        REINFORCEMENT LEARNING COMMAND CENTRE
    </div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# 3. Restore trained models once per server
# ------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_models():
    return recovery.restore_project(verbose=False)

with st.spinner("Initializing verified RL controllers..."):
    restored = load_models()

model_count = (
    len(restored["frozen_models"])
    + len(restored["experimental_models"])
)

if model_count != 16:
    st.error(
        f"Expected 16 restored models but found {model_count}. "
        "Please run Final Recovery and restart the launcher."
    )
    st.stop()

research = restored["evaluation_results"]

renderer_path = next((path for path in (
    Path(__file__).resolve().parent / "replay_with_fire_map.html",
    PROJECT / "replay_with_fire_map.html",
) if path.is_file()), None)
if renderer_path is None:
    st.error("Replay renderer not found. Run UI Organization 02.")
    st.stop()
template = renderer_path.read_text(encoding="utf-8")

# ------------------------------------------------------------
# 3b. UI helpers (presentation only)
# ------------------------------------------------------------

PRESET_NOTES = {
    "Before": "Enhanced 25D baseline model.",
    "After": "Behaviour-aware reward model (experimental).",
    "Before vs After": "Baseline and behaviour-aware model on the same room.",
    "Qualified": "Recommended model for each algorithm.",
    "Fine-tuning Control": "Matched fine-tuning control without the new reward.",
}


def preset_label(name):
    # Display name only. The internal key stays "Qualified".
    return "Recommended" if name == "Qualified" else name


def render_html(html, height):
    components.html(html, height=int(height), scrolling=True)


def build_replay(mission_data, mission_config):
    payload = json.dumps(
        mission_data,
        allow_nan=False
    ).replace("</", "<\\/")

    return template.replace(
        "__MISSION_DATA__",
        payload
    ).replace(
        "__ROOM_SEED__",
        str(mission_config["seed"])
    ).replace(
        "__MODE_LABEL__",
        "NO FALLING OBJECTS"
    )


def mission_artifacts(mission_data, mission_config):
    # Serialise once per mission instead of on every interaction.
    key = (
        mission_config["seed"],
        mission_config["preset"],
        tuple(mission_config["algorithms"]),
        mission_config.get("max_actions"),
    )

    if (st.session_state.get("g5_artifact_key") != key
            or "g5_replay_html" not in st.session_state
            or "g5_mission_json" not in st.session_state):
        st.session_state.g5_replay_html = build_replay(
            mission_data, mission_config
        )
        st.session_state.g5_mission_json = json.dumps(
            mission_data, indent=2
        )
        st.session_state.g5_artifact_key = key

    return (
        st.session_state.g5_replay_html,
        st.session_state.g5_mission_json,
    )


# ------------------------------------------------------------
# 4. Session state
# ------------------------------------------------------------


if not st.session_state.get("no_falling_objects_v1", False):

    st.session_state.mission_data = None
    st.session_state.mission_config = None
    st.session_state.no_falling_objects_v1 = True

if "mission_data" not in st.session_state:
    st.session_state.mission_data = None

if "room_seed" not in st.session_state:
    st.session_state.room_seed = 1300001

if "mission_config" not in st.session_state:
    st.session_state.mission_config = None

# ------------------------------------------------------------
# 5. Sidebar mission controls
# ------------------------------------------------------------

# G5_UI16_STANDARD
if "Qualified" not in PRESETS:
    st.error("Recommended model preset is unavailable.")
    st.stop()

# Do not display a previous experimental mission as a standard mission.
_previous = st.session_state.get("mission_config")
if _previous is not None and _previous.get("preset") != "Qualified":
    st.session_state.mission_data = None
    st.session_state.mission_config = None
    for _key in ("g5_artifact_key", "g5_replay_html", "g5_mission_json"):
        st.session_state.pop(_key, None)

with st.sidebar:

    st.markdown(
        f'<div class="g5-status"><span class="g5-dot"></span>'
        f'SYSTEM ONLINE &nbsp;·&nbsp; {model_count} models verified</div>',
        unsafe_allow_html=True
    )

    st.header("🎛️ Mission Control")

    # G5_ADJUSTABLE_ACTION_BUDGET

    demo_budget = 300

    st.markdown(
        '<span class="g5-chip">Advanced Office</span>'
        '<span class="g5-chip">No falling objects</span>'
        f'<span class="g5-chip">Max <b>{demo_budget}</b> actions</span>',
        unsafe_allow_html=True
    )

    st.caption("Models are selected automatically.")

    # G5_UI18_FAILURE_CASE
    historical_failure_cases = {1823000029: ('QR-DQN', 'PPO'), 1823000078: ('QR-DQN', 'PPO'), 1823000083: ('QR-DQN',)}
    historical_models = {'DQN': 'Frozen Baseline', 'QR-DQN': 'Frozen Baseline', 'PPO': 'Behaviour-aware Reward'}

    cases_available = (
        dict(restored.get("recommendations", {})) == historical_models
        and demo_budget == 300
        and bool(historical_failure_cases)
    )
    room_mode = st.radio(
        "Room Selection",
        ["Random Room", "Failure Case"] if cases_available else ["Random Room"],
        horizontal=True,
        key="g5_ui18_room_mode" if cases_available else "g5_ui18_random_only"
    )
    if not cases_available:
        st.caption("Failure cases unavailable: deployed recommendations do not match Step 106D.")

    def random_room():
        st.session_state.room_seed = secrets.randbelow(2000000000)

    if room_mode == "Random Room":
        st.button(
            "🎲 Generate Random Room",
            on_click=random_room,
            use_container_width=True
        )
        selected_failure_seed = None
    else:
        selected_failure_seed = st.selectbox(
            "Failure case seed",
            options=list(historical_failure_cases),
            format_func=lambda value: (
                f"{value} | " + ", ".join(historical_failure_cases[value])
            ),
            key="g5_ui18_failure_seed"
        )
        st.caption("Previously failed: " + ", ".join(historical_failure_cases[selected_failure_seed])
                   + " (Step 106D). Current results are computed again.")

    with st.form("g5_mission_form", border=False):
        algorithms = st.multiselect(
            "RL Algorithms",
            options=list(ALGORITHMS),
            default=list(ALGORITHMS) if room_mode == "Failure Case" else ["DQN"],
            key="g5_ui18_failure_algorithms" if room_mode == "Failure Case"
                else "g5_ui18_random_algorithms"
        )
        preset = "Qualified"
        if room_mode == "Random Room":
            seed = st.number_input(
                "Room Seed",
                min_value=0,
                max_value=2147483647,
                step=1,
                key="room_seed"
            )
        else:
            seed = int(selected_failure_seed)

        start = st.form_submit_button(
            "▶ RUN MISSION",
            type="primary",
            use_container_width=True
        )

    reset = st.button("↺ Clear Mission", use_container_width=True)


# ------------------------------------------------------------
# 6. Actual RL inference
# ------------------------------------------------------------


if st.session_state.get("g5_last_budget") != demo_budget:

    st.session_state.mission_data = None
    st.session_state.mission_config = None
    st.session_state.g5_last_budget = demo_budget

if reset:
    st.session_state.mission_data = None
    st.session_state.mission_config = None
    for key in ("g5_artifact_key", "g5_replay_html", "g5_mission_json"):
        st.session_state.pop(key, None)

if start:

    if not algorithms:
        st.warning("Select at least one algorithm.")

    else:

        # G5_NO_FALLING_OBJECTS
        from types import SimpleNamespace

        original_factory = restored["advanced"].make_advanced_env

        def create_demo_env(**kwargs):
            kwargs["falling_objects"] = False
            kwargs["max_actions"] = int(demo_budget)

            env = original_factory(**kwargs)

            assert env.unwrapped.max_steps == demo_budget

            return env

        demo_restored = dict(restored)

        demo_restored["advanced"] = SimpleNamespace(
            make_advanced_env=create_demo_env
        )

        session = ComparisonSession(demo_restored)

        try:

            with st.spinner(
                "Running actual reinforcement learning inference..."
            ):

                session.reset(
                    seed=int(seed),
                    preset=preset,
                    algorithms=algorithms
                )

                data = session.run()

                for episode in data.values():

                    for frame in episode["frames"]:

                        assert not frame["dynamic_obstacles"]
                        assert not frame["fan"]["collapsed"]

                    assert episode["result"]["max_steps"] == demo_budget

                    assert episode["initial_state"]["max_steps"] == demo_budget

                    assert episode["result"]["steps"] <= demo_budget

                    episode["case"]["max_actions"] = int(demo_budget)

                    episode["result"]["mode"] = "No falling objects"
                    episode["case"]["falling_objects"] = False


            st.session_state.pop("g5_artifact_key", None)
            st.session_state.pop("g5_replay_html", None)
            st.session_state.pop("g5_mission_json", None)
            st.session_state.mission_data = data

            st.session_state.mission_config = {
                "seed": int(seed),
                "max_actions": int(demo_budget),
                "preset": preset,
                "algorithms": list(algorithms),
                "room_mode": room_mode,
                "historically_failed": list(historical_failure_cases.get(int(seed), ()))
                    if room_mode == "Failure Case" else []
            }

        finally:

            session.close()

# ------------------------------------------------------------
# 7. System overview
# ------------------------------------------------------------

c1, c2, c3, c4 = st.columns(4)

c1.metric("Restored Models", model_count)
c2.metric("RL Algorithms", len(ALGORITHMS))
c3.metric("Room Size", "10 × 30")
c4.metric(
    "Step 105D Evaluation Episodes",
    research["evaluation_episodes"]
)

st.write("")

# G5_UI15_LAYOUT: presentation controls
ctl_a, ctl_b, _ctl_c = st.columns([1.3, 2.4, 3])

presentation = ctl_a.checkbox(
    "Presentation mode",
    value=False,
    help="Hide the sidebar and enlarge the 3D viewer."
)

viewer_height = ctl_b.slider(
    "3D viewer height (px)",
    min_value=600,
    max_value=1200,
    value=900,
    step=20
)

if presentation:
    viewer_height = max(viewer_height, 1040)
    st.markdown("""
    <style>
    [data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"] { display: none !important; }
    .block-container { padding-top: 1rem !important; }
    </style>
    """, unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs([
    "🎮 Mission Control",
    "📊 Model Comparison",
    "🔬 Research Lab"
])

data = st.session_state.mission_data
config = st.session_state.mission_config

# ------------------------------------------------------------
# 8. Interactive 3D mission
# ------------------------------------------------------------

with tab1:

    st.subheader("3D Fire Response Simulation")

    if data is None:

        s1, s2, s3 = st.columns(3)

        s1.markdown(
            '<div class="g5-step"><b>1 · Choose controllers</b><br>'
            'Select one or more RL algorithms in Mission Control. '
            'The system selects the recommended models automatically.</div>',
            unsafe_allow_html=True
        )
        s2.markdown(
            '<div class="g5-step"><b>2 · Pick a room</b><br>'
            'Generate a random room or select a previously recorded failure case. '
            'The same seed recreates the room.</div>',
            unsafe_allow_html=True
        )
        s3.markdown(
            '<div class="g5-step"><b>3 · Run mission</b><br>'
            'The selected trained policies run in the simulated environment; '
            'the 3D view replays the recorded trajectory.</div>',
            unsafe_allow_html=True
        )

        st.caption(
            "Autonomous navigation · fire propagation · "
            "obstacle avoidance · extinguishing · "
            "movement diagnostics"
        )

    else:

        st.markdown(
            f'<span class="g5-chip">Room seed <b>{config["seed"]}</b></span>'
            '<span class="g5-chip">Automatic model selection</span>'
            f'<span class="g5-chip">Controllers <b>{len(data)}</b></span>'
            f'<span class="g5-chip">Max actions '
            f'<b>{config.get("max_actions", "-")}</b></span>'
            '<span class="g5-chip">No falling objects</span>'
            '<span class="g5-chip">Policy run in simulated environment, '
            'then replayed</span>',
            unsafe_allow_html=True
        )

        if config.get("room_mode") == "Failure Case":
            historical = set(config.get("historically_failed", []))
            selected = set(config["algorithms"])
            actual = {str(ep["result"]["controller"]).split(" | ")[0]
                      for ep in data.values() if not ep["result"]["success"]}
            st.caption("Selected historical failure case · Step 106D · demonstration only.")
            if actual != (historical & selected):
                st.warning("Current failure outcomes differ from the historical record. "
                           "The replay and results show the actual current run.")
            elif not (selected & historical):
                st.info("None of the selected controllers failed historically for this seed.")
            else:
                st.caption("Current success/failure outcomes match the historical record.")

        replay, mission_json = mission_artifacts(data, config)

        render_html(replay, viewer_height)

        dl1, dl2, _dl3 = st.columns([1, 1, 2])

        dl1.download_button(
            "Download Interactive 3D Mission",
            data=replay,
            file_name=f"G5_Mission_{config['seed']}.html",
            mime="text/html"
        )

        dl2.download_button(
            "Download Actual Mission Data",
            data=mission_json,
            file_name=f"G5_Mission_{config['seed']}.json",
            mime="application/json"
        )

# ------------------------------------------------------------
# 9. Actual mission comparison
# ------------------------------------------------------------

# G5_UI17_ADAPTIVE_COMPARISON
with tab2:
    if not data:
        st.subheader("Mission Performance")
        st.info("Run a mission in Mission Control. Select two or more algorithms to compare controllers in the same room.")
    else:
        records = [episode["result"] for episode in data.values()]
        df = pd.DataFrame(records)
        ordered = df.sort_values(["success", "steps", "controller"], ascending=[False, True, True]).reset_index(drop=True)
        successful = ordered[ordered["success"].astype(bool)]
        single = len(ordered) == 1

        def display_controller(name):
            return str(name).replace("Qualified 25D", "Recommended 25D")

        diagnostics = {
            "blocked_moves": "Blocked Moves",
            "immediate_reversals": "Immediate Reversals",
            "movement_loops": "Movement Loops",
            "repeated_blockages": "Repeated Blockages",
        }

        st.subheader("Mission Performance Summary" if single else "Controller Performance Comparison")
        st.caption(
            f"Recorded room seed: {config['seed']} | "
            f"Action budget: {config['max_actions']} per controller | No falling objects"
        )
        st.info("These results represent one room only, not the independent benchmark. They do not establish overall algorithm superiority.")

        if single:
            result = ordered.iloc[0]
            st.markdown(f"**{display_controller(result['controller'])}**")
            if bool(result["success"]):
                st.success("MISSION SUCCESSFUL")
            else:
                st.error("MISSION FAILED")
            a, b, c = st.columns(3)
            a.metric("Actions Used", int(result["steps"]))
            b.metric("Total Return", f"{result['return']:.4f}")
            c.metric("Fires Extinguished", int(result["fires_extinguished"]))
            st.markdown("### Robot Behaviour Diagnostics")
            cols = st.columns(2)
            for i, (field, label) in enumerate(diagnostics.items()):
                value = int(result[field])
                cols[i % 2].metric(label, value)
            zero = [label for field, label in diagnostics.items() if int(result[field]) == 0]
            if zero:
                st.success("None recorded: " + ", ".join(zero) + ".")
        else:
            a, b, c = st.columns(3)
            a.metric("Successful Controllers", f"{len(successful)}/{len(ordered)}")
            if successful.empty:
                b.metric("Fewest Actions (Successful)", "—")
                st.caption("No controller completed the mission successfully.")
            else:
                best_steps = successful["steps"].min()
                fastest = successful[successful["steps"].eq(best_steps)]
                b.metric("Fewest Actions (Successful)", int(best_steps))
                b.caption(", ".join(fastest["controller"].map(display_controller)))
            best_return = ordered["return"].max()
            best = ordered[ordered["return"].eq(best_return)]
            c.metric("Highest Return", f"{best_return:.4f}")
            c.caption(", ".join(best["controller"].map(display_controller)))
            st.markdown("### Mission Results")
            view = ordered[["controller", "success", "steps", "return", "fires_extinguished"]].copy()
            view["controller"] = view["controller"].map(display_controller)
            view["success"] = view["success"].map(lambda ok: "✅ Success" if bool(ok) else "❌ Failed")
            view["return"] = view["return"].round(4)
            st.dataframe(view.rename(columns={"controller": "Controller", "success": "Status", "steps": "Actions Used", "return": "Total Return", "fires_extinguished": "Fires Extinguished"}), hide_index=True)
            chart = ordered[["controller", "steps", "return"]].copy()
            chart["controller"] = chart["controller"].map(display_controller)
            left, right = st.columns(2)
            with left:
                st.markdown("#### Actions Used")
                st.bar_chart(chart.set_index("controller")["steps"], height=240)
            with right:
                st.markdown("#### Total Return")
                st.bar_chart(chart.set_index("controller")["return"], height=240)
            st.markdown("### Robot Behaviour Diagnostics")
            behaviour = ordered[["controller", *diagnostics]].copy()
            behaviour["controller"] = behaviour["controller"].map(display_controller)
            st.dataframe(behaviour.rename(columns={"controller": "Controller", **diagnostics}), hide_index=True)
            zero = [label for field, label in diagnostics.items() if ordered[field].eq(0).all()]
            if zero:
                st.success("None recorded across controllers: " + ", ".join(zero) + ".")

        st.caption("Blocked moves, immediate reversals, movement loops and repeated blockages are separate recorded behaviour metrics.")
        st.markdown("### Action Distribution")
        action_rows = []
        for episode in data.values():
            result = episode["result"]
            counts = result["action_counts"]
            total = sum(counts.values())
            for action, count in counts.items():
                action_rows.append({"Controller": display_controller(result["controller"]), "Action": str(action), "Count": int(count), "Share (%)": round(100 * count / total, 2) if total else None})
            if total != result["steps"]:
                st.warning(f"{display_controller(result['controller'])}: recorded action count total differs from Actions Used. Shares use the recorded counts.")
        st.dataframe(pd.DataFrame(action_rows), hide_index=True)
        st.caption("Action shares use actual recorded action counts; a high share of one action alone does not establish a movement loop.")
        st.download_button("Export Mission Comparison CSV", data=df.to_csv(index=False), file_name="G5_Mission_Comparison.csv", mime="text/csv")

# ------------------------------------------------------------
# 10. Research analytics
# ------------------------------------------------------------

with tab3:

    st.subheader("Advanced-environment evaluation (Step 105D, exploratory)")
    st.caption(
        "Advanced environment with falling-object hazards. "
        "The primary frozen benchmark is Step 101B."
    )

    st.markdown("### Primary benchmark (Step 101B)")
    benchmark_root = Path(os.environ.get(
        "G5_BENCHMARK_ROOT",
        "/content/drive/MyDrive/ML_G5/v2_5x5_20261204T084101_693090Z"
    ))
    primary_path = Path(os.environ.get(
        "G5_PRIMARY_BENCHMARK_CSV",
        str(benchmark_root / "step101D_difficulty_bootstrap_v1" /
            "bootstrap_confidence_intervals.csv")
    ))
    summary_path = benchmark_root / "step101B_large_scale_v1" / "summary.csv"
    ci_columns = ["Controller", "Rooms", "Success (%)",
                  "Wilson CI low (%)", "Wilson CI high (%)"]
    try:
        if primary_path.is_file():
            primary = pd.read_csv(primary_path)
            if not set(ci_columns).issubset(primary.columns):
                raise ValueError("Expected Step 101D confidence interval columns missing.")
            if len(primary) != 11 or primary["Controller"].nunique() != 11 or not primary["Rooms"].eq(300).all():
                raise ValueError("Expected 11 controllers and 300 rooms per controller.")
            st.dataframe(primary[ci_columns].round(3), hide_index=True)
            st.caption("Step 101B results; Wilson 95% confidence intervals from Step 101D.")
        elif summary_path.is_file():
            st.dataframe(pd.read_csv(summary_path), hide_index=True)
            st.caption("Step 101B summary. Saved Step 101D confidence intervals unavailable.")
        else:
            st.warning("Saved Step 101B / 101D files not found. No benchmark values fabricated.")
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        st.warning(f"Primary benchmark unavailable: {exc}")
    st.markdown("### Step 105D advanced-environment results")

    a, b, c = st.columns(3)

    a.metric(
        "Rooms Per Model",
        research["rooms_per_model"]
    )

    b.metric(
        "Evaluation Episodes",
        research["evaluation_episodes"]
    )

    c.metric(
        "Models Evaluated",
        research["models_evaluated"]
    )

    summary = pd.DataFrame(
        research["summary"]
    )

    st.markdown("### Independent Success Rate (%)")

    st.bar_chart(
        summary.pivot(
            index="Algorithm",
            columns="Group",
            values="Success_Rate"
        )
    )

    left, right = st.columns(2)

    with left:

        st.markdown("#### Mean Actions")

        st.bar_chart(
            summary.pivot(
                index="Algorithm",
                columns="Group",
                values="Mean_Actions"
            )
        )

    with right:

        st.markdown("#### Mean Return")

        st.bar_chart(
            summary.pivot(
                index="Algorithm",
                columns="Group",
                values="Mean_Return"
            )
        )

    st.markdown("### Behaviour Analysis")

    st.dataframe(
        summary[[
            "Algorithm",
            "Group",
            "Success_Rate",
            "Mean_Reversals",
            "Mean_Total_Loops",
            "Mean_Repeated_Blocks",
            "Mean_Return"
        ]].round(3),
        hide_index=True
    )

    st.markdown("### Recommended Models")
    st.caption("Step 105D: 100 independent rooms per configuration, single training seed; success-rate improvements were not significant after Holm correction. Recommended does not mean every candidate passed qualification.")

    for algorithm, model in restored[
        "recommendations"
    ].items():

        st.info(f"{algorithm}: {model}")

    with st.expander("Model Qualification Evidence"):

        st.dataframe(
            pd.DataFrame(research["qualification"]),
            hide_index=True
        )

    with st.expander("Statistical Comparison"):

        st.dataframe(
            pd.DataFrame(
                research["paired_comparison"]
            ),
            hide_index=True
        )

    st.download_button(
        "Export Independent Evaluation Results",
        data=summary.to_csv(index=False),
        file_name="G5_Independent_Evaluation.csv",
        mime="text/csv"
    )

    st.caption(
        "Source: Step 105D independent evaluation. "
        "Experimental reward models are not automatically "
        "considered qualified models."
    )

st.divider()

st.caption(
    "GROUP 5 | MACHINE LEARNING | "
    "AUTONOMOUS FIREFIGHTING ROBOTS | "
    "SIMULATION RESEARCH PROTOTYPE"
)
