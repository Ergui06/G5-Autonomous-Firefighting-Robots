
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


# G5_UI14_MISSION_CONTROL
st.markdown('\n<style id="G5_UI14_MISSION_CONTROL">\n\n/* Sidebar background and border */\n\nsection[data-testid="stSidebar"] {\n    background: linear-gradient(\n        180deg,\n        #101c28 0%,\n        #0b1520 100%\n    );\n    border-right: 1px solid #263746;\n}\n\n/* Reduce unnecessary padding */\n\nsection[data-testid="stSidebar"]\n[data-testid="stSidebarContent"] {\n    padding-top: 0.5rem !important;\n}\n\nsection[data-testid="stSidebar"]\n[data-testid="stVerticalBlock"] {\n    gap: 0.55rem !important;\n}\n\n/* Mission Control headings */\n\nsection[data-testid="stSidebar"] h1,\nsection[data-testid="stSidebar"] h2,\nsection[data-testid="stSidebar"] h3 {\n    color: #ff9a56 !important;\n    font-weight: 700 !important;\n    letter-spacing: 0.4px;\n    margin-top: 0.35rem !important;\n    margin-bottom: 0.25rem !important;\n}\n\n/* Widget labels */\n\nsection[data-testid="stSidebar"]\n[data-testid="stWidgetLabel"] p {\n    color: #c7d4df !important;\n    font-size: 0.82rem !important;\n    font-weight: 600 !important;\n}\n\n/* Model and scenario selection */\n\nsection[data-testid="stSidebar"]\n[data-baseweb="select"] > div {\n    background-color: #192936 !important;\n    border: 1px solid #354858 !important;\n    border-radius: 7px !important;\n    color: #e5edf5 !important;\n}\n\n/* Number and text inputs */\n\nsection[data-testid="stSidebar"]\n[data-baseweb="input"] {\n    background-color: #192936 !important;\n    border-radius: 7px !important;\n}\n\n/* Compact separator */\n\nsection[data-testid="stSidebar"] hr {\n    border-color: #293b49 !important;\n    margin-top: 0.5rem !important;\n    margin-bottom: 0.5rem !important;\n}\n\n/* Sidebar buttons */\n\nsection[data-testid="stSidebar"]\n.stButton > button {\n    min-height: 38px !important;\n    width: 100% !important;\n    border-radius: 7px !important;\n    font-weight: 700 !important;\n    letter-spacing: 0.4px;\n}\n\n/* Primary mission button */\n\nsection[data-testid="stSidebar"]\nbutton[kind="primary"],\nsection[data-testid="stSidebar"]\nbutton[data-testid="stBaseButton-primary"] {\n    background: linear-gradient(\n        135deg,\n        #ffad62,\n        #ff7835\n    ) !important;\n    border: 1px solid #ffad62 !important;\n    color: #101820 !important;\n}\n\nsection[data-testid="stSidebar"]\nbutton[kind="primary"] p,\nsection[data-testid="stSidebar"]\nbutton[data-testid="stBaseButton-primary"] p {\n    color: #101820 !important;\n    font-weight: 800 !important;\n}\n\n/* Primary button hover */\n\nsection[data-testid="stSidebar"]\nbutton[kind="primary"]:hover,\nsection[data-testid="stSidebar"]\nbutton[data-testid="stBaseButton-primary"]:hover {\n    background: #ffb878 !important;\n    box-shadow: 0 0 12px rgba(\n        255, 145, 77, 0.25\n    );\n}\n\n/* Expanders */\n\nsection[data-testid="stSidebar"]\n[data-testid="stExpander"] {\n    border: 1px solid #304352 !important;\n    border-radius: 7px !important;\n}\n\n/* Help text */\n\nsection[data-testid="stSidebar"]\n[data-testid="stCaptionContainer"] {\n    color: #91a5b5 !important;\n    font-size: 0.75rem !important;\n}\n\n</style>\n', unsafe_allow_html=True)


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

assert model_count == 16

research = restored["evaluation_results"]

template = (
    Path('/content/G5_UI_Development/replay_with_fire_map.html')
).read_text(encoding="utf-8")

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

with st.sidebar:

    st.header("🎛️ Mission Control")

    # G5_ADJUSTABLE_ACTION_BUDGET

    demo_budget = 300

    st.metric("Maximum Actions", demo_budget)

    st.caption(
        "Selected through independent action budget evaluation."
    )

    st.caption(
        "Historical research results remain unchanged."
    )


    st.success("SYSTEM ONLINE")

    st.caption("ENVIRONMENT")
    st.info("Advanced Office - No Falling Objects")

    algorithms = st.multiselect(
        "RL Algorithms",
        options=list(ALGORITHMS),
        default=["DQN"]
    )

    preset = st.selectbox(
        "Model Configuration",
        options=list(PRESETS),
        index=list(PRESETS).index("Qualified")
    )

    st.caption(
        "Before: Enhanced 25D baseline\n\n"
        "After: Behaviour-aware reward model\n\n"
        "Qualified: Official model recommendation"
    )

    def random_room():
        st.session_state.room_seed = (
            secrets.randbelow(2000000000)
        )

    st.button(
        "🎲 Generate Random Room",
        on_click=random_room
    )

    seed = st.number_input(
        "Room Seed",
        min_value=0,
        max_value=2147483647,
        step=1,
        key="room_seed"
    )

    start = st.button(
        "▶ RUN MISSION",
        type="primary"
    )

    reset = st.button("↺ Clear Mission")

    st.divider()

    st.caption("SYSTEM INFORMATION")

    st.write("Trained models: 16")
    st.write("Algorithms: 3")
    st.write("Training required: No")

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


            st.session_state.mission_data = data

            st.session_state.mission_config = {
                "seed": int(seed),
                "max_actions": int(demo_budget),
                "preset": preset,
                "algorithms": list(algorithms)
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
    "Independent Test Episodes",
    research["evaluation_episodes"]
)

st.write("")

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

        st.info(
            "Select the algorithms, model configuration "
            "and room seed from Mission Control."
        )

        st.markdown("""
        ### Mission capabilities

        - Autonomous robot navigation
        - Dynamic fire propagation
        - Furniture and obstacle avoidance
        
        - Fire extinguishing
        - Behaviour and movement diagnostics
        """)

        st.caption(
            "Press RUN MISSION to generate a new trajectory "
            "using the selected trained RL policies."
        )

    else:

        st.caption(
            f"Room seed: {config['seed']} | "
            f"Configuration: {config['preset']} | "
            f"Controllers: {len(data)}"
        )

        payload = json.dumps(
            data,
            allow_nan=False
        ).replace("</", "<\\/")

        replay = template.replace(
            "__MISSION_DATA__",
            payload
        ).replace(
            "__ROOM_SEED__",
            str(config["seed"])
        ).replace(
            "__MODE_LABEL__",
            "NO FALLING OBJECTS"
        )

        components.html(
            replay,
            height=960,
            scrolling=True
        )

        st.download_button(
            "Download Interactive 3D Mission",
            data=replay,
            file_name=(
                f"G5_Mission_{config['seed']}.html"
            ),
            mime="text/html"
        )

        st.download_button(
            "Download Actual Mission Data",
            data=json.dumps(data, indent=2),
            file_name=(
                f"G5_Mission_{config['seed']}.json"
            ),
            mime="application/json"
        )

# ------------------------------------------------------------
# 9. Actual mission comparison
# ------------------------------------------------------------

with tab2:

    st.subheader("Controller Performance Comparison")

    if data is None:

        st.info(
            "Run a mission to compare the selected controllers."
        )

    else:

        records = [
            episode["result"]
            for episode in data.values()
        ]

        df = pd.DataFrame(records)

        completed = int(df["success"].sum())

        a, b, c = st.columns(3)

        a.metric(
            "Successful Controllers",
            f"{completed}/{len(df)}"
        )

        b.metric(
            "Mean Actions",
            f"{df['steps'].mean():.1f}"
        )

        c.metric(
            "Mean Return",
            f"{df['return'].mean():.3f}"
        )

        st.markdown("### Mission results")

        st.dataframe(
            df[[
                "controller",
                "success",
                "steps",
                "return",
                "fires_extinguished",
                "blocked_moves",
                "immediate_reversals",
                "movement_loops",
                "repeated_blockages",

            ]],
            hide_index=True
        )

        left, right = st.columns(2)

        with left:

            st.markdown("#### Actions Used")

            st.bar_chart(
                df.set_index("controller")["steps"]
            )

            st.markdown("#### Cumulative Return")

            st.bar_chart(
                df.set_index("controller")["return"]
            )

        with right:

            st.markdown("#### Movement Loops")

            st.bar_chart(
                df.set_index("controller")[
                    "movement_loops"
                ]
            )

            st.markdown("#### Repeated Blockages")

            st.bar_chart(
                df.set_index("controller")[
                    "repeated_blockages"
                ]
            )

        st.markdown("### Action Distribution")

        actions = pd.DataFrame({
            label: episode["result"]["action_counts"]
            for label, episode in data.items()
        }).T

        st.bar_chart(actions)

        st.download_button(
            "Export Mission Comparison CSV",
            data=df.to_csv(index=False),
            file_name="G5_Mission_Comparison.csv",
            mime="text/csv"
        )

        st.caption(
            "These results represent the current room, "
            "not the complete independent benchmark."
        )

# ------------------------------------------------------------
# 10. Research analytics
# ------------------------------------------------------------

with tab3:

    st.subheader("Independent Research Evaluation")
    st.caption("Historical benchmark with falling-object hazards.")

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

    st.markdown("### Qualified Model Recommendations")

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
