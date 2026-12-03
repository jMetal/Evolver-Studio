"""Validation analysis: study the results of a validation, the last step of meta-optimization.

Pick a study kept under validation-runs/ and an indicator, and read it tab by tab: whether the
tuned configuration (the pivot) wins, on which problems, by how much, over all the problems at
once, with what probability, how stable it is, what its fronts look like, where in the objective
space it reaches, whether the indicators agree, what it costs and how the study was made.
Tables and charts are saved as LaTeX, PNG or PDF, and the runs as the files SAES reads.
"""

import streamlit as st

from evolver_studio import validation_view
from evolver_studio.app_state import require_evolver_jar
from evolver_studio.catalogue import quality_indicator
from evolver_studio.evolver_client import WORKING_DIRECTORY
from evolver_studio.runs import RunPhase, run_phase
from evolver_studio.validation import collect_runs, feasibility, list_studies
from evolver_studio.validation_runner import VALIDATION_RUNS_DIRECTORY_NAME
from evolver_studio.validation_stats import indicator_names

# Set by Validation when a study finishes, to open it here.
STUDY_KEY = "validation_analysis_study"

st.title("Validation analysis")

require_evolver_jar()

studies = {
    study.study_id: study
    for study in list_studies(WORKING_DIRECTORY / VALIDATION_RUNS_DIRECTORY_NAME)
}
if not studies:
    st.info(
        "There is no validation study to analyze: the ones you run in Validation are kept and "
        "listed here."
    )
    st.page_link("app_pages/validation.py", label="Go to Validation", icon="✅")
    st.stop()

if st.session_state.get(STUDY_KEY) not in studies:
    st.session_state[STUDY_KEY] = next(iter(studies))
study_id = st.selectbox(
    "Study", list(studies), format_func=lambda s: studies[s].label, key=STUDY_KEY
)
study = studies[study_id]
phase = run_phase(study.directory)
if phase == RunPhase.CANCELLED:
    st.info("This study was cancelled: what follows is what had finished.")
elif phase in (RunPhase.STARTING, RunPhase.RUNNING):
    st.info("This study is still in progress: what follows is what has finished so far.")

runs = collect_runs(study.directory, WORKING_DIRECTORY)
if runs.empty:
    st.info("No job of this study has finished yet.")
    st.stop()

pivot = study.manifest["pivot"]
indicators = indicator_names(runs)
choices = st.columns([3, 2])
indicator = choices[0].selectbox(
    "Indicator",
    indicators,
    key=f"validation_analysis_indicator_{study_id}",
    help="The one every tab but Verdict and Indicators uses; it also chooses the run shown in "
    "Fronts.",
)
correction = choices[1].selectbox(
    "Correction for many comparisons",
    list(validation_view.CORRECTIONS),
    format_func=validation_view.CORRECTIONS.get,
    key=f"validation_analysis_correction_{study_id}",
    help="A Wilcoxon test on each problem and algorithm is many tests: at 0.05, some find a "
    "difference by chance. Holm keeps the chance of any false difference below 0.05; "
    "Benjamini-Hochberg keeps the share of false ones among those found below 0.05, and finds "
    "more. It applies to Verdict, Wilcoxon (and its LaTeX table) and Effect size.",
)
st.caption(
    f"{runs['problem'].nunique()} problems · {runs['contender'].nunique()} algorithms · "
    f"pivot **{pivot}** · {indicator}: {validation_view.direction(indicator)}"
)

feasible = feasibility(study.directory)
if not feasible.empty and not feasible["feasible"].all():
    chosen = quality_indicator(indicator)
    if chosen is not None and not chosen.for_constraints and not chosen.computed_by_studio:
        st.warning(
            f"Some runs found no feasible solution, and {indicator} measures them as if their "
            "solutions were feasible: prefer ICMOP or CEP, and see the Feasibility tab."
        )
names = list(validation_view.TAB_NAMES)
if not feasible.empty:
    names.insert(1, validation_view.FEASIBILITY_TAB)
tabs = iter(st.tabs(names))
with next(tabs):
    validation_view.render_verdict(runs, pivot, correction)
if not feasible.empty:
    with next(tabs):
        validation_view.render_feasibility(feasible)
with next(tabs):
    validation_view.render_wilcoxon(runs, indicator, pivot, study_id, correction)
with next(tabs):
    validation_view.render_effect_size(runs, indicator, pivot, study_id, correction)
with next(tabs):
    validation_view.render_ranking(runs, indicator, pivot, study_id)
with next(tabs):
    validation_view.render_bayesian(runs, indicator, pivot, study_id)
with next(tabs):
    validation_view.render_distributions(runs, indicator, study_id)
with next(tabs):
    validation_view.render_fronts(study, runs, indicator, WORKING_DIRECTORY)
with next(tabs):
    validation_view.render_attainment(study, runs, WORKING_DIRECTORY)
with next(tabs):
    validation_view.render_indicators(runs, study_id)
with next(tabs):
    validation_view.render_cost(runs, study_id)
with next(tabs):
    validation_view.render_runs_and_details(study, runs, WORKING_DIRECTORY)
