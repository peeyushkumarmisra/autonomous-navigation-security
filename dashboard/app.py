"""
app.py
What:  Shows the saved results of Project A and Project B in a browser. It trains nothing and works
       nothing out. Start it from the project folder: python3 -m streamlit run dashboard/app.py
Core:  none
Shell: read_trips, show_charts, show_routes, main
"""

import streamlit as st

from core.config import PLOTS_DIR
from navigate import plots
from navigate.compare import Outcome, Planner, load_outcomes, make_world
from navigate.params import load_params
from navigate.report import NAMES
from run_navigate import REPORT_FILE, TRIPS_FILE

PLANNER_CHARTS = ("b6_scores", "b6_changes", "b5_learning", "b4_legacy_claim", "b6_knobs")
MACHINE_CHARTS = ("a4_telemetry_detection", "a8_image_detection", "a8_false_alarms")


@st.cache_data
def read_trips(changed: float) -> list[Outcome]:
    """
    Purpose:    Reads the trips once, and again only when a new run has replaced them.
    Input:      changed, float, when the file was last written.
    Output:     list of Outcomes.
    Complexity: O(file) time, O(file) memory.
    Hazards:    FileNotFoundError before the first run.
    """
    return load_outcomes(TRIPS_FILE)


def show_charts(names: tuple[str, ...], command: str) -> None:
    """
    Purpose:    Shows charts exactly as the run script saved them.
    Input:      names, files in PLOTS/ without .png.
                command, str, what to run when one is missing.
    Output:     None. Draws on the page.
    Complexity: O(charts) time.
    Hazards:    none; a missing chart becomes a hint.
    """
    for name in names:
        path = PLOTS_DIR / f"{name}.png"
        if path.exists():
            st.image(str(path))
        else:
            st.info(f"{path.name} isn't there yet. Run: {command}")


def show_routes(outcomes: list[Outcome]) -> None:
    """
    Purpose:    Shows how each planner walks a map: pick the style, the size and the number.
    Input:      outcomes, list of Outcomes.
    Output:     None. Draws on the page.
    Complexity: O(outcomes) time, O(size^2) memory.
    Hazards:    Shows the first training of each learner, on the map it practised on.
    """
    params = load_params()
    left, middle, right = st.columns(3)
    style = left.selectbox("Map style", sorted({o.job.style.value for o in outcomes}))
    size = middle.selectbox("Map size", sorted({o.job.size for o in outcomes}))
    here = [o for o in outcomes if (o.job.style, o.job.size) == (style, size)]
    seed = right.selectbox("Map number", sorted({o.job.map_seed for o in here}))
    first = {o.job.planner: o for o in here if (o.job.map_seed, o.job.learner_seed) == (seed, 0)}
    trips = [
        (
            NAMES[planner],
            make_world(first[planner].job, seed, params).grid,
            first[planner].grades[0],
        )
        for planner in Planner
        if planner in first
    ]
    st.pyplot(plots.route_chart(trips, params.charts))


def main() -> None:
    """
    Purpose:    Lays out the page.
    Input:      none; reads RESULTS/ and PLOTS/.
    Output:     None. Draws the page.
    Complexity: seconds on first load.
    Hazards:    Don't use st.dataframe here: it needs NumPy 2, and ROS 2 Jazzy needs NumPy 1.
    """
    st.set_page_config(page_title="Patrol results", layout="wide")
    st.title("Patrol results")
    planners, routes, report, machines = st.tabs(
        ["Planners", "Routes", "Report", "Machine checks"]
    )
    with planners:
        show_charts(PLANNER_CHARTS, "python3 run_navigate.py")
    with routes:
        if TRIPS_FILE.exists():
            show_routes(read_trips(TRIPS_FILE.stat().st_mtime))
        else:
            st.info("No trips yet. Run: python3 run_navigate.py")
    with report:
        if REPORT_FILE.exists():
            st.markdown(REPORT_FILE.read_text(encoding="utf-8"))
        else:
            st.info("No report yet. Run: python3 run_navigate.py")
    with machines:
        show_charts(MACHINE_CHARTS, "python3 run_inspect.py")


if __name__ == "__main__":
    main()
