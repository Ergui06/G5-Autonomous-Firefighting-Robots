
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

# G5_FINAL_DEPLOYMENT_DATA — read-only deployment evaluation
import math
import numpy as np

DEPLOY_ROOT = Path(os.environ.get("G5_BENCHMARK_ROOT", "/content/drive/MyDrive/ML_G5/v2_5x5_20261204T084101_693090Z"))
DEPLOY_DIRS = {
    "106D": "step106D_final_deployment_validation_20261210_181612_991014",
    "106E": "step106E_large_scale_deployment_20261211_050856_927764",
    "106F": "step106F_large_scale_deployment_20261211_051510_235229",
    "106G": "step106G_supplementary_recovered_20261211_055422_330350",
}
DEPLOY_EXPECTED = {"106D": 100, "106E": 1000, "106F": 10000, "106G": 6000}
DEPLOY_ALGS = ["DQN", "QR-DQN", "PPO"]
DEPLOY_MODELS = {"DQN": "Frozen Baseline", "QR-DQN": "Frozen Baseline", "PPO": "Behaviour-aware Reward"}


def deploy_bool(series):
    out = series.astype(str).str.strip().str.lower().map({"true": True, "false": False, "1": True, "0": False})
    if out.isna().any():
        raise ValueError("Invalid boolean in saved evaluation")
    return out.astype(bool)


def deploy_wilson(k, n):
    z = 1.959963984540054
    p = k / n
    d = 1 + z*z/n
    c = (p + z*z/(2*n))/d
    h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return 100*max(0,c-h), 100*min(1,c+h)


def deploy_summary(frame):
    rows = []
    for a in DEPLOY_ALGS:
        f = frame.loc[frame.Algorithm.eq(a)]
        n, k = len(f), int(f.Success.sum())
        lo, hi = deploy_wilson(k, n)
        rows.append({"Algorithm": a, "Rooms": n, "Successful": k, "Failed": n-k,
                     "Success (%)": 100*k/n, "Timeout (%)": 100*f.Timeout.mean(),
                     "CI low (%)": lo, "CI high (%)": hi,
                     "Mean actions": f.Actions.mean(), "Mean successful actions": f.loc[f.Success, "Actions"].mean(),
                     "Mean return": f.Return.mean()})
    return pd.DataFrame(rows)


def read_deployment(root):
    frames, room_tables, scale, overall = [], {}, [], []
    seen = set()
    for step, directory in DEPLOY_DIRS.items():
        f = pd.read_csv(root / directory / "episode_results.csv")
        f = f.loc[pd.to_numeric(f.Action_Budget, errors="raise").eq(300)].copy()
        for col in ("Seed", "Actions", "Return"):
            f[col] = pd.to_numeric(f[col], errors="raise")
            if not np.isfinite(f[col]).all():
                raise ValueError(f"Non-finite {col} in {step}")
        if not f.Seed.eq(f.Seed.astype('int64')).all() or not f.Actions.between(1,300).all():
            raise ValueError(f"Invalid seeds/actions in {step}")
        f.Seed = f.Seed.astype('int64')
        for col in ("Success", "Timeout"):
            f[col] = deploy_bool(f[col])
        if (f.Success & f.Timeout).any() or f.duplicated(["Seed","Algorithm"]).any():
            raise ValueError(f"Invalid or duplicate episodes in {step}")
        if set(f.Algorithm) != set(DEPLOY_ALGS) or not f.Model.eq(f.Algorithm.map(DEPLOY_MODELS)).all():
            raise ValueError(f"Controller mapping mismatch in {step}")
        r = f.pivot(index="Seed", columns="Algorithm", values="Success").reindex(columns=DEPLOY_ALGS)
        n = DEPLOY_EXPECTED[step]
        if len(r) != n or len(f) != 3*n or r.isna().any().any() or seen.intersection(r.index):
            raise ValueError(f"Incomplete matched rooms or overlapping seeds in {step}")
        seen.update(r.index)
        room_tables[step] = r.astype(bool)
        s = deploy_summary(f)
        s.insert(0, "Evaluation", f"{step} ({n:,})")
        scale.append(s)
        overall.append({"Step": step, "Rooms": n, "Episodes": len(f), "Success (%)": 100*f.Success.mean()})
        f["Evaluation"] = step
        frames.append(f)
    combined = pd.concat(frames, ignore_index=True)
    rooms = pd.concat(list(room_tables.values()))
    counts = (~rooms).sum(axis=1).value_counts().reindex(range(4), fill_value=0)
    # One representative seed per observed failure pattern, prioritising Step 106F.
    # Retain the familiar 106D case if present; no synthetic failures.
    cases, case_steps, patterns = {}, {}, set()
    def add_case(seed, row, step):
        pattern = tuple(a for a in DEPLOY_ALGS if not bool(row[a]))
        if pattern and pattern not in patterns:
            cases[int(seed)] = pattern
            case_steps[int(seed)] = step
            patterns.add(pattern)
    if 1823000029 in room_tables["106D"].index:
        add_case(1823000029, room_tables["106D"].loc[1823000029], "106D")
    for step in ("106F", "106G", "106E", "106D"):
        r = room_tables[step]
        for seed, row in r.loc[~r.all(axis=1)].sort_index().iterrows():
            add_case(seed, row, step)
    paired = pd.read_csv(root / DEPLOY_DIRS["106F"] / "paired_comparison.csv")
    if len(paired) != 3 or not paired.Matched_Rooms.eq(10000).all():
        raise ValueError("Step 106F paired comparison invalid")
    # Cross-check paired counts against the saved matched episodes.
    r = room_tables["106F"]
    for p in paired.itertuples():
        a, b = r[p.Algorithm_A], r[p.Algorithm_B]
        expected = [int((a&b).sum()), int((a&~b).sum()), int((~a&b).sum()), int((~a&~b).sum())]
        if expected != [p.Both_Success, p.A_Only_Success, p.B_Only_Success, p.Both_Failed]:
            raise ValueError("Step 106F paired counts disagree with episodes")
    return {"summary": deploy_summary(combined), "scale": pd.concat(scale, ignore_index=True),
            "overall": pd.DataFrame(overall), "rooms": len(rooms), "episodes": len(combined),
            "success": int(combined.Success.sum()), "counts": counts.to_dict(),
            "cases": cases, "case_steps": case_steps, "paired": paired}

@st.cache_data(show_spinner=False)
def cached_deployment(root):
    return read_deployment(Path(root))
try:
    deployment = cached_deployment(str(DEPLOY_ROOT))
    deployment_error = ""
except Exception as exc:
    deployment = None
    deployment_error = str(exc)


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
        f'ONLINE · {model_count} models</div>',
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
    historical_failure_cases = deployment["cases"] if deployment is not None else {}
    historical_case_steps = deployment["case_steps"] if deployment is not None else {}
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
        st.caption("Failure cases unavailable: saved deployment evidence or model mapping unavailable.")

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
            "Select failure case",
            options=list(historical_failure_cases),
            format_func=lambda value: (
                f"Case {list(historical_failure_cases).index(value)+1:02d} — " + ", ".join(historical_failure_cases[value]) + " failed"
            ),
            key="g5_ui18_failure_seed"
        )
        st.caption("Previously failed: " + ", ".join(historical_failure_cases[selected_failure_seed])
                   + f" (Step {historical_case_steps[selected_failure_seed]}). Seed: {selected_failure_seed}. Current results are computed again.")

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
c3.metric("Deployment Test Rooms", f"{deployment['rooms']:,}" if deployment else "Unavailable")
c4.metric("Deployment Episodes", f"{deployment['episodes']:,}" if deployment else "Unavailable")
st.caption("10 × 30 room · 25D · 300 actions · no falling objects | Steps 106D–106G")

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
            st.caption("Selected historical failure case · recorded deployment evaluation · demonstration only.")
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
# G5_UI19_COMPARISON_DASHBOARD
# G5_UI19_V2_READABILITY
with tab2:
    if not data:
        st.subheader("Mission Performance")
        st.info("Run a mission in Mission Control. Select multiple algorithms to compare the same room.")
    else:
        import math

        records = [episode["result"] for episode in data.values()]
        df = pd.DataFrame(records)
        ordered = df.sort_values(["success", "steps", "controller"], ascending=[False, True, True]).reset_index(drop=True)
        successful = ordered[ordered["success"].astype(bool)]
        single = len(ordered) == 1
        names = ordered["algorithm"].astype(str) if "algorithm" in ordered else ordered["controller"].astype(str).str.split(" | ", regex=False).str[0]
        if names.duplicated().any():
            names = ordered["controller"].astype(str).str.replace("Qualified 25D", "Recommended 25D", regex=False)
        ordered["Display"] = names
        successful = ordered[ordered["success"].astype(bool)]
        order = ordered["Display"].tolist()
        diagnostics = {"blocked_moves": "Blocked Moves", "immediate_reversals": "Immediate Reversals", "movement_loops": "Movement Loops", "repeated_blockages": "Repeated Blockages"}
        from html import escape

        def status19(row):
            return "Success" if bool(row["success"]) else ("Timeout" if bool(row.get("timeout", False)) else "Failed")

        def status_color19(row):
            return "#42c58b" if bool(row["success"]) else "#ef6868"

        # HTML rows use explicit height and independent layout, avoiding Vega autosizing.
        def row19(name, bar, value):
            return (f'<div style="display:grid;grid-template-columns:64px minmax(0,1fr) 64px;'
                    f'align-items:center;gap:8px;min-height:40px;font-size:13px;">'
                    f'<span style="overflow-wrap:anywhere">{escape(str(name))}</span>{bar}'
                    f'<span style="text-align:right;font-variant-numeric:tabular-nums">{escape(str(value))}</span></div>')

        def horizontal19(field, title, fmt):
            vals = [float(v) for v in ordered[field]]
            lo = min(0., min(vals))
            hi = max(0., max(vals))
            if field == "steps":
                hi = max(hi, float(config["max_actions"]))
            if hi == lo:
                hi = lo + 1
            zero = 100 * (-lo) / (hi - lo)
            lines = []
            for (_, row), v in zip(ordered.iterrows(), vals):
                width = 100 * abs(v) / (hi - lo)
                start = 100 * (min(v, 0) - lo) / (hi - lo)
                tip = escape(f"{row['Display']} | {status19(row)} | {title}: {format(v, fmt)}", quote=True)
                bar = (f'<div title="{tip}" style="position:relative;height:24px;background:#263745;border-radius:4px;overflow:hidden;">'
                       f'<div style="position:absolute;left:{start:.6f}%;width:{width:.6f}%;height:100%;background:{status_color19(row)};border-radius:3px;"></div>'
                       f'<div style="position:absolute;left:{min(zero,99.8):.6f}%;top:0;bottom:0;border-left:1px solid #a8bac9;"></div></div>')
                lines.append(row19(row["Display"], bar, format(v, fmt)))
            scale = f'<div style="font-size:11px;color:#a8bac9;text-align:center">Scale: {format(lo,fmt)} to {format(hi,fmt)} · zero baseline</div>'
            st.markdown("".join(lines) + scale, unsafe_allow_html=True)

        st.subheader("Mission Performance Summary" if single else "Controller Performance Comparison")
        st.caption(f"Room seed: {config['seed']} | {config['max_actions']} action budget per controller | No falling objects" + (" | Historical failure case (demonstration)" if config.get("room_mode") == "Failure Case" else ""))
        st.caption("One room only. These results describe the recorded mission, not overall algorithm performance.")
        if single:
            result = ordered.iloc[0]
            st.markdown(f"**{result['Display']}**")
            if bool(result["success"]):
                st.success("MISSION SUCCESSFUL")
            else:
                st.error("MISSION FAILED" + (" — action budget reached" if bool(result.get("timeout", False)) else ""))
            cols = st.columns(4)
            for col, label, value in zip(cols, ["Actions Used", "Total Return", "Fires Extinguished", "Fires Remaining"], [int(result["steps"]), f"{result['return']:.4f}", int(result["fires_extinguished"]), int(result["fires_remaining"]) if "fires_remaining" in result else "—"]):
                col.metric(label, value)
        else:
            a, b, c = st.columns(3)
            a.metric("Successful Controllers", f"{len(successful)}/{len(ordered)}")
            if successful.empty:
                b.metric("Fewest Actions (Successful)", "—")
            else:
                b.metric("Fewest Actions (Successful)", int(successful["steps"].min()))
            best_return = float(ordered["return"].max())
            c.metric("Highest Return", f"{best_return:.4f}")
            st.markdown("### Mission Results")
            fields = ["Display", "success", "steps", "return", "fires_extinguished"]
            if "fires_remaining" in ordered:
                fields.append("fires_remaining")
            view = ordered[fields].copy()
            view["success"] = ["✅ Success" if bool(row["success"]) else ("❌ Timeout" if bool(row.get("timeout", False)) else "❌ Failed") for _, row in ordered.iterrows()]
            view["return"] = view["return"].round(4)
            st.dataframe(view.rename(columns={"Display": "Controller", "success": "Status", "steps": "Actions Used", "return": "Total Return", "fires_extinguished": "Fires Extinguished", "fires_remaining": "Fires Remaining"}), hide_index=True, use_container_width=True)
            st.markdown("### Efficiency & Reward")
            left, right = st.columns(2)
            with left:
                st.markdown("#### Actions Used")
                st.caption("Fewer actions are better among successful missions. Green = success; red = failed or timeout.")
                horizontal19("steps", "Actions", ".0f")
            with right:
                st.markdown("#### Total Return")
                st.caption("Accumulated reward under the demo environment’s reward function.")
                horizontal19("return", "Return", ".4f")
        st.markdown("### Controller Diagnostics")
        cards = st.columns(len(ordered))
        for col, (_, row) in zip(cards, ordered.iterrows()):
            steps = int(row["steps"])
            blocked = int(row["blocked_moves"])
            loops = int(row["movement_loops"])
            stuck = (not bool(row["success"]) and steps > 0 and blocked / steps > 0.5 and loops == 0)
            status = status19(row)
            color = status_color19(row)
            remaining = int(row["fires_remaining"]) if pd.notna(row.get("fires_remaining")) else "—"
            pct = f" ({100 * blocked / steps:.1f}%)" if steps else ""
            # G5_UI19_V3_CARD_ALIGNMENT
            if stuck:
                diagnostic_text, diagnostic_color = "Likely stuck against obstacle", "#ff8c8c"
            elif blocked == 0:
                diagnostic_text, diagnostic_color = "No blocked moves", "#75d5a4"
            else:
                diagnostic_text, diagnostic_color = "Blocked moves recorded", "#a8bac9"
            label = (f'<div style="margin-top:auto;padding-top:8px;min-height:42px;'
                     f'color:{diagnostic_color};font-size:12px;font-weight:600;line-height:1.3;'
                     f'display:flex;align-items:flex-end">{diagnostic_text}</div>')
            card = (f'<div style="background:#192936;border:1px solid #304352;border-radius:8px;'
                    f'padding:12px;min-height:244px;box-sizing:border-box;display:flex;flex-direction:column;">'
                    f'<div style="font-size:16px;font-weight:700">{escape(str(row["Display"]))}</div>'
                    f'<div style="color:{color};font-weight:700;margin:4px 0 10px">{status}</div>'
                    f'<div>Actions used: <b>{steps}</b></div>'
                    f'<div>Fires remaining: <b>{remaining}</b></div>'
                    f'<div>Blocked moves: <b>{blocked}{pct}</b></div>{label}</div>')
            col.markdown(card, unsafe_allow_html=True)
        with st.expander("Behaviour details & interpretation"):
            behaviour = ordered[["Display", *diagnostics]].rename(columns={"Display": "Controller", **diagnostics})
            st.dataframe(behaviour, hide_index=True, use_container_width=True)
            st.caption("Counts may overlap. The obstacle label is a heuristic: unsuccessful mission, more than 50% blocked actions and zero recorded movement loops. It is not proof of the cause. Zero loops does not rule out other repetitive behaviour.")
            if not single:
                if successful.empty:
                    st.caption("No controller completed the room successfully.")
                else:
                    fewest = int(successful["steps"].min())
                    fastest = successful.loc[successful["steps"].eq(fewest), "Display"].tolist()
                    st.caption(f"Fewest actions among successful controllers: {', '.join(fastest)} ({fewest}).")
                best_return = float(ordered["return"].max())
                highest = ordered.loc[ordered["return"].eq(best_return), "Display"].tolist()
                st.caption(f"Highest recorded return: {', '.join(highest)} ({best_return:.4f}).")

        st.markdown("### Action Strategy")
        st.caption("Action mix (% of recorded actions). Hover for exact counts; not a performance ranking.")
        action_order = ["Forward", "Backward", "Turn left", "Turn right", "Extinguish", "Stop"]
        action_rows = []
        for _, row in ordered.iterrows():
            counts = row["action_counts"]
            total = sum(int(v) for v in counts.values())
            extras = [str(k) for k in counts if k not in action_order]
            for action in action_order + extras:
                n = int(counts.get(action, 0))
                action_rows.append({"Controller": row["Display"], "Action": action, "Count": n, "Share (%)": 100 * n / total if total else None})
            if total != int(row["steps"]):
                st.warning(f"{row['Display']}: action count total ({total}) differs from Actions Used ({int(row['steps'])}). Percentages use recorded counts.")
        shares = pd.DataFrame(action_rows)
        action_domain = action_order + sorted(set(shares["Action"]) - set(action_order))
        action_colors = ["#78bce8", "#e9a063", "#b0a1e2", "#56b8b4", "#d87878", "#8798ab"] + ["#b5b85f"] * (len(action_domain) - 6)
        color_map = dict(zip(action_domain, action_colors))
        lines = []
        for name in order:
            subset = shares[shares["Controller"].eq(name)]
            total = int(subset["Count"].sum())
            segments = []
            for action in action_domain:
                selected = subset[subset["Action"].eq(action)]
                if selected.empty or not total:
                    continue
                n = int(selected.iloc[0]["Count"])
                if not n:
                    continue
                share = 100 * n / total
                tip = escape(f"{action}: {n} of {total} actions ({share:.1f}%)", quote=True)
                # Each segment clips its own label; narrow segments have hover-only labels.
                label = f"{share:.1f}%" if share >= 12 else ""
                segments.append(f'<div title="{tip}" style="flex:0 0 {share:.9f}%;height:100%;background:{color_map[action]};display:flex;align-items:center;justify-content:center;overflow:hidden;color:#13212b;font-weight:600;font-size:11px;white-space:nowrap">{label}</div>')
            bar = '<div style="display:flex;overflow:hidden;min-width:0;height:26px;border-radius:4px;background:#263745">' + ''.join(segments) + '</div>'
            lines.append(row19(name, bar, f"{total} acts" if total else "No data"))
        legend = '<div style="display:flex;flex-wrap:wrap;gap:12px;margin-top:8px;font-size:12px">' + ''.join(f'<span><span style="display:inline-block;width:10px;height:10px;background:{color_map[a]};border-radius:2px;margin-right:4px"></span>{escape(a)}</span>' for a in action_domain) + '</div>'
        st.markdown("".join(lines) + legend, unsafe_allow_html=True)
        with st.expander("Exact action counts and percentages"):
            for name in order:
                subset = shares[shares["Controller"].eq(name)]
                total = int(subset["Count"].sum())
                if total:
                    for _, top in subset[subset["Count"].eq(subset["Count"].max())].iterrows():
                        st.caption(f"{name}: {top['Action']} — {top['Share (%)']:.1f}% of {total} actions.")
            st.dataframe(shares.round({"Share (%)": 2}), hide_index=True, use_container_width=True)
        # G5_UI19_V4_FAILURE_ANALYSIS — final compact evidence and future work
        failed19 = ordered.loc[~ordered["success"].astype(bool)]
        if not failed19.empty:
            st.markdown("### Failure Analysis & Future Improvement")
            st.caption("Current mission only. Forward and blocked shares may overlap; the diagnostics suggest possible causes, not proven causes.")
            recommendations19 = {}
            for _, failure19 in failed19.iterrows():
                steps19 = int(failure19["steps"])
                blocked19 = int(failure19["blocked_moves"])
                loops19 = int(failure19["movement_loops"])
                repeat19 = int(failure19["repeated_blockages"])
                counts19 = failure19["action_counts"]
                total19 = sum(int(v) for v in counts19.values())
                forward19 = sum(int(v) for k,v in counts19.items() if str(k).strip().lower()=="forward")
                blocked_share19 = blocked19/steps19 if steps19 else None
                forward_share19 = forward19/total19 if total19 else None
                stuck19 = blocked_share19 is not None and blocked_share19 > .5 and loops19 == 0
                st.markdown(f"**{failure19['Display']} — {status19(failure19)}**")
                lines19=[]
                for label19, ratio19, color19 in [("Forward",forward_share19,"#78bce8"),("Blocked",blocked_share19,"#ef6868")]:
                    if ratio19 is not None:
                        bar19=f'<div style="height:19px;background:#293b49;border-radius:4px;overflow:hidden"><div style="height:100%;width:{max(0,min(100,100*ratio19)):.6f}%;background:{color19}"></div></div>'
                        lines19.append(row19(label19,bar19,f"{ratio19:.1%}"))
                st.markdown(''.join(lines19),unsafe_allow_html=True)
                st.caption(f"Blocked: {blocked19}/{steps19} · Forward: {forward19}/{total19} · Repeated blockages: {repeat19} · Movement loops: {loops19}")
                if stuck19:
                    st.markdown('<span style="color:#ff8c8c;font-weight:700">Likely stuck against obstacle</span>',unsafe_allow_html=True)
                    recommendations19["Blocked movement penalty"]="Test a progressive penalty for consecutive blocked moves."
                    recommendations19["Obstacle-aware recovery"]="Test turning or reversing toward free directions after repeated blockage."
                elif loops19 > 0:
                    recommendations19["Loop recovery"]="Inspect the replay and test visit-aware exploration or loop-breaking behaviour."
                elif blocked19 > 0:
                    recommendations19["Obstacle avoidance"]="Inspect the trajectory; test obstacle-aware navigation if the replay supports it."
                else:
                    recommendations19["Trajectory review"]="Inspect unfinished fire suppression and routing before proposing a targeted change."
            recommendations19["Generalisation testing"]="Test proposed changes on diverse fresh held-out rooms under matched conditions."
            st.markdown("#### Proposed improvements")
            for title19, detail19 in recommendations19.items():
                st.markdown(f'<div style="padding:10px 12px;border-left:3px solid #ff9955;background:#192936;border-radius:5px;margin:6px 0"><b style="color:#ffb47c">{escape(title19)}</b><div style="font-size:13px;margin-top:4px">{escape(detail19)}</div></div>',unsafe_allow_html=True)
            st.caption("Future work only — not implemented or evaluated.")

        dl1, dl2 = st.columns(2)
        dl1.download_button("Export Mission Comparison CSV", data=df.to_csv(index=False), file_name="G5_Mission_Comparison.csv", mime="text/csv")
        dl2.download_button("Export Action Distribution CSV", data=shares.to_csv(index=False), file_name="G5_Action_Distribution.csv", mime="text/csv")

# ------------------------------------------------------------
# 10. Research analytics
# ------------------------------------------------------------

with tab3:
    # G5_FINAL_V2_RESEARCH
    import altair as alt

    st.header("Research Lab")
    st.caption("Research findings · fixed trained controllers · simulation evaluation only")
    alg_order = DEPLOY_ALGS
    alg_palette = ["#78bce8", "#b0a1e2", "#ff9955"]
    alg_color = alt.Color("Algorithm:N", scale=alt.Scale(domain=alg_order, range=alg_palette), legend=None)
    y_alg = alt.Y("Algorithm:N", sort=alg_order, title=None, axis=alt.Axis(labelLimit=120))
    bench_root = DEPLOY_ROOT
    primary_path = Path(os.environ.get("G5_PRIMARY_BENCHMARK_CSV", str(bench_root / "step101D_difficulty_bootstrap_v1" / "bootstrap_confidence_intervals.csv")))
    primary = None
    ablation = None
    difficulty = None

    def read_research_csv(paths, required=()):
        for path in paths:
            if path.is_file():
                try:
                    table = pd.read_csv(path)
                    if set(required).issubset(table.columns):
                        return table
                except (OSError, ValueError, pd.errors.ParserError):
                    continue
        return None

    primary = read_research_csv([primary_path, bench_root / "step101B_large_scale_v1" / "summary.csv"], ["Controller", "Success (%)"])
    ablation = read_research_csv([bench_root / "step101C3_feature_ablation_v1" / "summary.csv"], ["Controller", "Condition", "Success (%)"])
    difficulty = read_research_csv([bench_root / "step101D_difficulty_bootstrap_v1" / "difficulty_success_table.csv"])

    def display_research_table(table):
        if table is None:
            st.caption("Saved evidence unavailable.")
        else:
            view = table.rename(columns=lambda c: str(c).replace("_", " "))
            st.dataframe(view.round(3), hide_index=True, use_container_width=True)

    st.subheader("01 · Key findings")
    if deployment is None:
        st.warning("Deployment evidence unavailable: " + deployment_error)
    else:
        ds = deployment["summary"].set_index("Algorithm").loc[alg_order].reset_index()
        n, episodes = deployment["rooms"], deployment["episodes"]
        st.caption(f"{n:,} matched room seeds per controller · {episodes:,} evaluation episodes · 300 actions · 25D · progressive fire · no falling objects")
        best = ds.loc[ds["Success (%)"].idxmax(), "Algorithm"]
        fastest = ds.loc[ds["Mean successful actions"].idxmin(), "Algorithm"]
        cards = []
        for i, r in ds.iterrows():
            name = r["Algorithm"]
            label = "Highest observed reliability" if name == best else ("Fewest successful-mission actions" if name == fastest else "Deployment performance")
            cards.append(f'<div style="background:#192936;border:1px solid #304352;border-radius:10px;padding:16px;min-width:0;display:flex;flex-direction:column;gap:8px"><b style="font-size:19px;color:{alg_palette[i]}">{name}</b><strong style="font-size:30px;line-height:1.15">{r["Success (%)"]:.2f}%</strong><span style="font-size:13px;color:#b3c4d1">95% CI: {r["CI low (%)"]:.2f}–{r["CI high (%)"]:.2f}%</span><b style="font-size:13px;color:{alg_palette[i]}">{label}</b><span style="font-size:13px">Mean successful actions: <b>{r["Mean successful actions"]:.2f}</b></span><span style="margin-top:auto;padding-top:8px;border-top:1px solid #304352;font-size:12px;color:#b3c4d1">Selected: {DEPLOY_MODELS[name]}</span></div>')
        st.markdown('<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;align-items:stretch">'+''.join(cards)+'</div>', unsafe_allow_html=True)
        st.caption("Selected checkpoints follow the earlier qualification rules; selection was not based solely on the highest observed success rate. Confidence intervals are pooled descriptive Wilson intervals.")

    # G5_FINAL_V3_SECTION02_CHARTS
    def research_grouped_bars(frame, series, colors, ylabel, percent=False):
        # Use Matplotlib directly to avoid blank browser-side Vega marks.
        import numpy as np
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator

        values = frame.loc[alg_order, series].apply(pd.to_numeric, errors="raise")
        data = values.to_numpy(dtype=float)
        if not np.isfinite(data).all():
            raise ValueError("Saved research values contain missing or non-finite numbers.")
        if percent and ((data < 0).any() or (data > 100).any()):
            raise ValueError("Success rate outside 0–100 percent.")
        if not percent and (np.abs(data) > 100).any():
            raise ValueError("Success-rate difference outside valid bounds.")
        x = np.arange(len(alg_order))
        width = .23
        with plt.rc_context({"font.size": 11, "text.color": "#e5edf5", "axes.labelcolor": "#b7c7d5", "xtick.color": "#e5edf5", "ytick.color": "#b7c7d5"}):
            fig, ax = plt.subplots(figsize=(11, 3.05), dpi=150)
            try:
                fig.patch.set_facecolor("#111923")
                ax.set_facecolor("#111923")
                ax.set_axisbelow(True)
                ax.grid(axis="y", color="#344553", alpha=.55, linewidth=.65)
                for spine in ax.spines.values():
                    spine.set_visible(False)
                ax.axhline(0, color="#8293a1", linewidth=.8)
                for i, label in enumerate(series):
                    bars = ax.bar(x + (i-(len(series)-1)/2)*width, data[:, i], width=width*.91, color=colors[i], label=label, zorder=3)
                    labels = [f"{v:.2f}%" if percent else f"{v:+.1f}" if v != 0 else "0" for v in data[:,i]]
                    ax.bar_label(bars, labels=labels, padding=3, fontsize=10, color="#e5edf5")
                ax.set_xticks(x, alg_order, fontweight="medium")
                ax.set_ylabel(ylabel, labelpad=10)
                ax.tick_params(axis="both", length=0)
                ax.set_xlim(-.6, len(x)-.4)
                if percent:
                    ax.set_ylim(0, 115)
                    ax.set_yticks([0,20,40,60,80,100])
                else:
                    lo, hi = min(0., float(data.min())), max(0., float(data.max()))
                    pad = max(3., (hi-lo)*.17)
                    ax.set_ylim(lo-pad if lo<0 else -pad*.35, hi+pad)
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
                ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=len(series), frameon=False, labelcolor="#d5e0e9", fontsize=10)
                fig.tight_layout(pad=1.0)
                st.pyplot(fig, use_container_width=True)
            finally:
                plt.close(fig)

    st.subheader("02 · Model development & feature impact")
    stages = ["Original", "Trained 7D", "Enhanced 25D"]
    if primary is not None:
        lookup = primary.set_index("Controller")["Success (%)"]
        labels = [f"{a} | {stage}" for a in alg_order for stage in stages]
        if lookup.index.is_unique and set(labels).issubset(lookup.index):
            compact = pd.DataFrame({stage:[float(lookup[f"{a} | {stage}"]) for a in alg_order] for stage in stages}, index=alg_order)
            compact.index.name = "Algorithm"
            st.markdown("**Model development — success rate by observation version**")
            try:
                research_grouped_bars(compact, stages, ["#8396aa", "#78bce8", "#42b68a"], "Success rate (%)", percent=True)
            except (ValueError, TypeError) as exc:
                st.warning(f"Benchmark chart unavailable: {exc}")
                display_research_table(compact.reset_index())
            st.caption("Primary benchmark (Step 101B): 300 rooms per controller, 600-action limit. Different protocol from the 300-action deployment evaluation; percentages are not directly interchangeable.")
            gains = compact["Enhanced 25D"] - compact["Original"]
            st.markdown(f"**Original → Enhanced 25D:** DQN {gains.loc['DQN']:+.2f} pp · QR-DQN {gains.loc['QR-DQN']:+.2f} pp · PPO {gains.loc['PPO']:+.2f} pp.")
        else:
            st.caption("Benchmark unavailable: expected controller labels not found.")
    else:
        st.caption("Saved primary benchmark unavailable.")
    if ablation is not None:
        masked = ablation.copy()
        masked["Algorithm"] = masked["Controller"].str.split(" | ", regex=False).str[0]
        masked = masked[masked["Controller"].isin([f"{a} | Enhanced 25D" for a in alg_order])]
        required_conditions = ["Full 25D", "Without Thermal", "Without Time", "Without Memory"]
        if not masked.duplicated(["Algorithm", "Condition"]).any():
            wide = masked.pivot(index="Algorithm", columns="Condition", values="Success (%)").reindex(alg_order)
            if set(required_conditions).issubset(wide.columns) and wide[required_conditions].notna().all().all():
                wide = wide[required_conditions].apply(pd.to_numeric, errors="coerce")
                if wide.notna().all().all() and ((wide >= 0) & (wide <= 100)).all().all():
                    feature_order = ["Without Memory", "Without Thermal", "Without Time"]
                    loss = pd.DataFrame({feature: wide["Full 25D"] - wide[feature] for feature in feature_order}, index=alg_order)
                    st.markdown("**Feature masking — success-rate loss (pp)**")
                    try:
                        research_grouped_bars(loss, feature_order, ["#78bce8", "#ff9955", "#b0a1e2"], "Success loss (pp)")
                    except (ValueError, TypeError) as exc:
                        st.warning(f"Feature masking chart unavailable: {exc}")
                        display_research_table(loss.rename_axis("Algorithm").reset_index())
                    st.caption("Step 101C-3 · 100 matched rooms per condition · positive = lower success after masking; negative = higher success. Feature sensitivity, not retraining.")
                    st.markdown(f"**Memory removal:** DQN {loss.loc['DQN','Without Memory']:.0f} pp loss; QR-DQN {loss.loc['QR-DQN','Without Memory']:.0f} pp loss. **PPO thermal removal:** {loss.loc['PPO','Without Thermal']:.0f} pp loss.")
                else:
                    st.warning("Feature masking unavailable: invalid saved success rates.")
            else:
                st.caption("Feature masking chart unavailable: incomplete saved conditions.")
        else:
            st.caption("Feature masking chart unavailable: duplicate saved conditions.")
    else:
        st.caption("Saved feature ablation evidence unavailable.")

    if deployment is not None:
        st.subheader("03 · Deployment reliability & efficiency")
        left, right = st.columns(2)
        with left:
            st.markdown("**Success rate & 95% Wilson CI**")
            domain = [max(0,float(ds["CI low (%)"].min())-.35), min(100,float(ds["CI high (%)"].max())+.35)]
            xs = alt.Scale(domain=domain, zero=False, nice=False)
            base = alt.Chart(ds).encode(y=y_alg, color=alg_color)
            interval = base.mark_rule(strokeWidth=3).encode(x=alt.X("CI low (%):Q",scale=xs,title="Success rate (%)"),x2="CI high (%):Q")
            point = base.mark_point(filled=True,size=90).encode(x=alt.X("Success (%):Q",scale=xs,title="Success rate (%)"),tooltip=["Algorithm",alt.Tooltip("Success (%):Q",format=".3f"),alt.Tooltip("CI low (%):Q",format=".3f"),alt.Tooltip("CI high (%):Q",format=".3f")])
            st.altair_chart((interval+point).properties(height=alt.Step(42)),use_container_width=True)
            st.caption("Zoomed axis; pooled descriptive confidence intervals.")
        with right:
            st.markdown("**Successful mission efficiency**")
            eff = alt.Chart(ds).encode(y=y_alg, x=alt.X("Mean successful actions:Q",title="Mean actions",scale=alt.Scale(domain=[0,float(ds["Mean successful actions"].max())*1.18])),color=alg_color)
            bar = eff.mark_bar(size=19).encode(tooltip=["Algorithm",alt.Tooltip("Mean successful actions:Q",format=".2f")])
            txt = eff.mark_text(align="left",dx=5,fontSize=12).encode(text=alt.Text("Mean successful actions:Q",format=".2f"))
            st.altair_chart((bar+txt).properties(height=alt.Step(42)),use_container_width=True)
            st.caption("Lower is better; successful subsets may differ between controllers.")
        st.markdown(f"**{best}** has the highest observed success rate; **{fastest}** uses the fewest mean actions among successful missions.")

        st.subheader("04 · Failure & limitations")
        outcomes = pd.DataFrame({"Controllers failed":[0,1,2,3],"Rooms":[int(deployment["counts"][i]) for i in range(4)],"Outcome":["All succeeded","One failed","Two failed","All failed"]})
        outcomes["Share (%)"] = 100*outcomes.Rooms/n
        palette = ["#42b68a", "#e5ad61", "#ed9563", "#ef6868"]
        a,b = st.columns([1,2])
        with a:
            donut = alt.Chart(outcomes).mark_arc(innerRadius=55,outerRadius=85).encode(theta=alt.Theta("Rooms:Q"), color=alt.Color("Outcome:N", scale=alt.Scale(domain=outcomes.Outcome.tolist(),range=palette),legend=None),order=alt.Order("Controllers failed:Q"),tooltip=["Outcome","Rooms",alt.Tooltip("Share (%):Q",format=".2f")])
            st.altair_chart(donut.properties(height=185), use_container_width=True)
        with b:
            for i,r in outcomes.iterrows():
                st.markdown(f'<div style="display:grid;grid-template-columns:12px 1fr auto;gap:10px;align-items:center;padding:6px 0"><span style="background:{palette[i]};width:10px;height:10px;border-radius:3px"></span><span>{r.Outcome}</span><b>{r.Rooms:,} · {r["Share (%)"]:.2f}%</b></div>', unsafe_allow_html=True)
            st.caption(f"{int(n-outcomes.Rooms.iloc[0]):,} room seeds had at least one unsuccessful controller.")
        st.markdown(f"**Limitation:** All three controllers failed on {int(outcomes.Rooms.iloc[3]):,} room seeds. Selected mission replays show persistent blocked movements; further navigation and recovery work is warranted. These simulated results do not establish real-world reliability.")
        st.caption("See Model Comparison for failure-specific evidence and proposed improvements.")

    if not presentation:
        st.divider()
        st.subheader("Technical appendix")
        st.caption("Detailed results are retained here; hidden in Presentation mode.")
        if deployment is not None:
            with st.expander("Detailed deployment results"):
                display_research_table(ds)
                st.caption("All controllers evaluated on the same room seeds. Pooled counts and intervals are descriptive.")
            with st.expander("Performance stability across test batches"):
                scale = deployment["scale"].copy()
                batches = list(scale.Evaluation.unique())
                scale["Test batch"] = scale.Evaluation.map({v:f"Batch {i+1} ({int(scale.loc[scale.Evaluation.eq(v),'Rooms'].iloc[0]):,})" for i,v in enumerate(batches)})
                order = list(scale["Test batch"].unique())
                chart_domain = [max(0,float(scale["CI low (%)"].min())-1),100]
                base = alt.Chart(scale).encode(x=alt.X("Test batch:N",sort=order,title="Test batch (rooms)",axis=alt.Axis(labelAngle=0)),color=alt.Color("Algorithm:N",scale=alt.Scale(domain=alg_order,range=alg_palette),legend=alt.Legend(orient="bottom",title=None)))
                interval = base.mark_rule(opacity=.65).encode(y=alt.Y("CI low (%):Q",scale=alt.Scale(domain=chart_domain,zero=False),title="Success rate (%)"),y2="CI high (%):Q")
                line = base.mark_line(point=True).encode(y=alt.Y("Success (%):Q",scale=alt.Scale(domain=chart_domain,zero=False),title="Success rate (%)"),tooltip=["Test batch","Algorithm",alt.Tooltip("Success (%):Q",format=".2f"),"CI low (%)","CI high (%)"])
                st.altair_chart((interval+line).properties(height=240),use_container_width=True)
                matrix = scale.pivot(index="Algorithm",columns="Test batch",values="Success (%)").reindex(index=alg_order,columns=order)
                st.table(matrix.apply(lambda col: col.map(lambda v:f"{v:.2f}%")).reset_index())
                st.caption("Batches 1–4 correspond to Steps 106D–106G. Separate disjoint recorded seeds; not a training curve. Zoomed axis, Wilson 95% intervals.")
            with st.expander("Statistical validation — 10,000 matched rooms"):
                p = deployment["paired"].copy()
                for field in ("McNemar_Exact_p","Holm_Adjusted_p"):
                    p[field] = p[field].map(lambda v:f"{float(v):.3g}")
                display_research_table(p)
                st.caption("Step 106F only: exact paired McNemar tests with Holm correction; statistical significance does not imply a large practical difference.")
        with st.expander("Full primary benchmark — Step 101B"):
            display_research_table(primary)
        with st.expander("Full feature ablation — Step 101C-3"):
            display_research_table(ablation)
        with st.expander("Room difficulty — Step 101D"):
            display_research_table(difficulty)
        with st.expander("Exploratory research — falling objects (Step 105D)"):
            st.caption("100 rooms per configuration · 900 episodes · single training seed · falling objects enabled. Separate evaluation protocol. Success-rate improvements were not significant after Holm correction; selection also used predefined qualification criteria.")
            historical = pd.DataFrame(research["summary"])
            display_research_table(historical)
            st.markdown("**Qualification evidence**")
            display_research_table(pd.DataFrame(research["qualification"]))
            st.markdown("**Paired statistical evidence**")
            display_research_table(pd.DataFrame(research["paired_comparison"]))
        with st.expander("Export research results"):
            if deployment is not None:
                aa,bb = st.columns(2)
                aa.download_button("Final deployment CSV",ds.to_csv(index=False),"G5_Final_Deployment_Summary.csv","text/csv")
                bb.download_button("Cross-evaluation CSV",deployment["scale"].to_csv(index=False),"G5_Cross_Evaluation.csv","text/csv")
            st.download_button("Exploratory evaluation CSV",pd.DataFrame(research["summary"]).to_csv(index=False),"G5_Independent_Evaluation.csv","text/csv")


st.divider()

st.caption(
    "GROUP 5 | MACHINE LEARNING | "
    "AUTONOMOUS FIREFIGHTING ROBOTS | "
    "SIMULATION RESEARCH PROTOTYPE"
)
