"""The results of a validation study as the files SAES reads.

SAES (https://github.com/saes-suite/saes) analyzes the results of an experimental study. Two of its
inputs are written here, so that it can be run on a study as on any other:

- the **indicator values**: one CSV in long format, a row per independent run of an algorithm on a
  problem and quality indicator, with the columns `algorithm`, `instance`, `metric`, `run_id`,
  `value` and `maximize` (whether higher values of the indicator are better);
- the **fronts**, for its `pareto` plugin (attainment surfaces, EAF differences, coverage): a CSV
  with the columns `algorithm`, `instance`, `run_id` and one per objective (`f1`, `f2`, ...), a
  row per solution, and the reference front of each problem as the rows of the algorithm
  `Reference`. SAES takes as objectives the columns with a value in every row, so a study whose
  problems have different numbers of objectives gets a CSV for each number, in a zip.

The names of the contenders and problems are kept as they are: SAES reads them from the columns,
not from folder names, so "MOEA/D" or "DTLZ2(12, 2)" need no escaping. On a problem with
constraints the fronts hold only the feasible solutions, as the charts of Evolver-Studio do.

SAES is not needed to write them. Nothing here depends on Streamlit.
"""

import io
import zipfile
from pathlib import Path

import pandas as pd

from evolver_studio.catalogue import is_maximized
from evolver_studio.problems import reference_front_dimension
from evolver_studio.validation import (
    read_study_front,
    read_study_reference_front,
    reference_fronts_by_problem,
)
from evolver_studio.validation_stats import indicator_names

SAES_URL = "https://github.com/saes-suite/saes"
INDICATOR_COLUMNS = ("algorithm", "instance", "metric", "run_id", "value", "maximize")
FRONT_ID_COLUMNS = ("algorithm", "instance", "run_id")
REFERENCE_ALGORITHM = "Reference"


def saes_indicators(runs: pd.DataFrame) -> pd.DataFrame:
    """The indicator values of a study, in SAES's long format.

    Args:
        runs: The runs table of the study (see `validation_stats`).

    Returns:
        One row per run and indicator, with the columns `INDICATOR_COLUMNS`; the run's number is
        its `run_id`. Runs without a value of an indicator are left out of it.
    """
    names = indicator_names(runs)
    if runs.empty or not names:
        return pd.DataFrame(columns=list(INDICATOR_COLUMNS))
    values = runs.melt(
        id_vars=["contender", "problem", "Run"],
        value_vars=names,
        var_name="metric",
        value_name="value",
    ).rename(columns={"contender": "algorithm", "problem": "instance", "Run": "run_id"})
    values = values.dropna(subset=["value"])
    values["maximize"] = values["metric"].map(is_maximized)
    return values[list(INDICATOR_COLUMNS)].reset_index(drop=True)


def objectives_by_problem(manifest: dict, working_directory: Path) -> dict[str, int]:
    """The number of objectives of each problem of a study, from its reference front.

    Args:
        manifest: The study's manifest.
        working_directory: The JVM's working directory, the reference fronts' paths are relative
            to it.

    Returns:
        The objectives of each problem, by its label in the jobs (e.g. "DTLZ2(12, 2)"); a problem
        whose reference front cannot be read is left out.
    """
    counts = {
        problem: reference_front_dimension(working_directory / file)
        for problem, file in reference_fronts_by_problem(manifest).items()
    }
    return {problem: count for problem, count in counts.items() if count is not None}


def fronts_in_one_csv(manifest: dict, working_directory: Path) -> bool:
    """Whether the fronts of a study fit in one CSV: its problems have the same objectives."""
    return len(set(objectives_by_problem(manifest, working_directory).values())) <= 1


def saes_fronts(
    study_directory: Path, manifest: dict, runs: pd.DataFrame, working_directory: Path
) -> dict[int, pd.DataFrame]:
    """The fronts of a study, and the reference fronts of its problems, as SAES reads them.

    Args:
        study_directory: The study's directory.
        manifest: Its manifest.
        runs: The runs table of the study: the contender, problem and number of each run.
        working_directory: The JVM's working directory.

    Returns:
        A table for each number of objectives, with the columns `FRONT_ID_COLUMNS` and `f1`,
        `f2`, ...: a row per solution of each run (only the feasible ones, on a problem with
        constraints; a run without any is left out), and the reference front of each problem as
        the run 0 of `REFERENCE_ALGORITHM`.
    """
    fronts: dict[int, list[pd.DataFrame]] = {}

    def add(front: pd.DataFrame | None, algorithm: str, problem: str, run: int) -> None:
        if front is None or front.empty:
            return
        table = front.copy()
        table.insert(0, "run_id", run)
        table.insert(0, "instance", problem)
        table.insert(0, "algorithm", algorithm)
        fronts.setdefault(front.shape[1], []).append(table)

    for contender, problem, run in runs[["contender", "problem", "Run"]].itertuples(index=False):
        front = read_study_front(study_directory, manifest, contender, problem, int(run))
        add(front, contender, problem, int(run))
    for problem in dict.fromkeys(runs["problem"]):
        reference = read_study_reference_front(manifest, problem, working_directory)
        add(reference, REFERENCE_ALGORITHM, problem, 0)
    return {
        objectives: pd.concat(tables, ignore_index=True)
        for objectives, tables in sorted(fronts.items())
    }


def saes_fronts_file(
    study_directory: Path,
    manifest: dict,
    runs: pd.DataFrame,
    working_directory: Path,
    as_zip: bool,
) -> bytes:
    """The fronts of a study as the file to download: a CSV, or a zip of a CSV per objectives.

    Args:
        study_directory: The study's directory.
        manifest: Its manifest.
        runs: The runs table of the study.
        working_directory: The JVM's working directory.
        as_zip: Whether to write a zip (see `fronts_in_one_csv`); without it, the fronts of the
            problems with the most common number of objectives.
    """
    tables = saes_fronts(study_directory, manifest, runs, working_directory)
    if not as_zip:
        if not tables:
            return pd.DataFrame(columns=list(FRONT_ID_COLUMNS)).to_csv(index=False).encode()
        largest = max(tables.values(), key=len)
        return largest.to_csv(index=False).encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for objectives, table in tables.items():
            archive.writestr(fronts_csv_name(objectives), table.to_csv(index=False))
    return buffer.getvalue()


def fronts_csv_name(objectives: int) -> str:
    """The name, in the zip, of the CSV with the fronts of the problems of some objectives."""
    return f"fronts_{objectives}_objectives.csv"
