"""Tests for the results of a validation study as the files SAES reads."""

import io
import zipfile
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from evolver_studio.saes_export import (
    FRONT_ID_COLUMNS,
    INDICATOR_COLUMNS,
    REFERENCE_ALGORITHM,
    fronts_csv_name,
    fronts_in_one_csv,
    saes_fronts,
    saes_fronts_file,
    saes_indicators,
)
from evolver_studio.validation import (
    Contender,
    StudyProblem,
    ValidationStudy,
    collect_runs,
    read_manifest,
    write_study,
)

PIVOT = "NSGA-II (tuned)"
SLASHED = "NSGA-II/SBX"
ZDT1 = StudyProblem("ZDT1", (), "resources/referenceFronts/ZDT1.csv")
DTLZ2 = StudyProblem("DTLZ2", (12, 3), "resources/referenceFronts/DTLZ2.3D.csv")


def _runs() -> pd.DataFrame:
    """Two problems; on WFG2 the pivot is better than both, on ZDT_1 MOEA/D is better than it."""
    values = {
        ("WFG2", "NSGA-II"): [0.30, 0.31, 0.32, 0.33, 0.34, 0.35],
        ("WFG2", "MOEA/D"): [0.50, 0.51, 0.52, 0.53, 0.54, 0.55],
        ("WFG2", PIVOT): [0.10, 0.11, 0.12, 0.13, 0.14, 0.15],
        ("ZDT_1", "NSGA-II"): [0.30, 0.31, 0.32, 0.33, 0.34, 0.35],
        ("ZDT_1", "MOEA/D"): [0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
        ("ZDT_1", PIVOT): [0.20, 0.21, 0.22, 0.23, 0.24, 0.25],
    }
    rows = [
        {
            "contender": c,
            "problem": p,
            "Run": r + 1,
            "Seed": r + 1,
            "TimeMs": 1,
            "EP": v,
            "HV": 1 - v,
        }
        for (p, c), run_values in values.items()
        for r, v in enumerate(run_values)
    ]
    return pd.DataFrame(rows)


class TestSaesIndicators:
    def test_should_write_a_row_per_run_and_indicator(self):
        # Act
        values = saes_indicators(_runs())

        # Assert
        assert list(values.columns) == list(INDICATOR_COLUMNS)
        assert len(values) == 36 * 2
        first = values.iloc[0]
        assert (first["algorithm"], first["instance"], first["metric"], first["run_id"]) == (
            "NSGA-II",
            "WFG2",
            "EP",
            1,
        )

    def test_should_say_on_each_row_whether_the_indicator_is_maximized(self):
        # Act
        values = saes_indicators(_runs())

        # Assert: the epsilon is minimized, the hypervolume maximized
        maximized = values.groupby("metric")["maximize"].unique()
        assert list(maximized["EP"]) == [False]
        assert list(maximized["HV"]) == [True]

    def test_should_meet_the_rules_of_saes_validator(self):
        # Act
        values = saes_indicators(_runs())

        # Assert: no missing values, no repeated observation, run ids non-negative integers
        assert not values.isna().any().any()
        assert not values.duplicated(subset=["algorithm", "instance", "metric", "run_id"]).any()
        assert (values["run_id"] >= 0).all() and values["run_id"].dtype.kind == "i"
        assert values["maximize"].dtype == bool

    def test_should_leave_out_the_runs_without_a_value(self):
        # Arrange
        runs = _runs()
        runs.loc[0, "HV"] = None

        # Act / Assert
        assert len(saes_indicators(runs)) == 36 * 2 - 1

    def test_should_write_only_the_header_of_a_study_without_runs(self):
        # Act
        values = saes_indicators(pd.DataFrame())

        # Assert
        assert values.empty and list(values.columns) == list(INDICATOR_COLUMNS)


@pytest.fixture
def working_directory(tmp_path: Path) -> Path:
    """The reference fronts of ZDT1 (two objectives) and DTLZ2 (three)."""
    fronts = tmp_path / "resources" / "referenceFronts"
    fronts.mkdir(parents=True)
    (fronts / "ZDT1.csv").write_text("0,1\n1,0\n")
    (fronts / "DTLZ2.3D.csv").write_text("0,0,1\n0,1,0\n1,0,0\n")
    return tmp_path


def _study(problems: tuple[StudyProblem, ...]) -> ValidationStudy:
    return ValidationStudy(
        encoding="Double",
        problems=problems,
        contenders=(
            Contender(PIVOT, "NSGA-II", "--crossover SBX --tuned 1"),
            Contender(SLASHED, "NSGA-II", "--crossover SBX"),
        ),
        pivot=PIVOT,
        runs=2,
        max_evaluations=1000,
    )


def _run_every_job(directory: Path, violations: dict[tuple[str, int], str] | None = None) -> None:
    """Write two runs of every job: a front with as many objectives as the problem, and their
    indicator values; with `violations`, the constraint violations of some runs."""
    manifest = read_manifest(directory)
    for job in manifest["jobs"]:
        output = directory / "jobs" / job["directory"] / "output"
        objectives = 3 if job["problem"].startswith("DTLZ2") else 2
        for run in (1, 2):
            (output / f"run-{run}").mkdir(parents=True)
            front = "\n".join(",".join([str(0.1 * run)] * objectives) for _ in range(2))
            (output / f"run-{run}" / "FUN.csv").write_text(front + "\n")
            cv = (violations or {}).get((job["contender"], run))
            if cv is not None:
                (output / f"run-{run}" / "CV.csv").write_text(cv)
        (output / "INDICATORS.csv").write_text("Run,Seed,TimeMs,EP\n1,1,10,0.5\n2,2,10,0.4\n")


class TestSaesFronts:
    def test_should_write_the_fronts_and_reference_fronts_of_problems_of_two_objectives(
        self, working_directory: Path
    ):
        # Arrange
        directory = working_directory / "validation-runs" / "x"
        write_study(_study((ZDT1,)), directory, working_directory)
        _run_every_job(directory)
        manifest = read_manifest(directory)
        runs = collect_runs(directory, working_directory)

        # Act
        tables = saes_fronts(directory, manifest, runs, working_directory)

        # Assert: 2 contenders x 2 runs x 2 solutions, and the 2 points of the reference front
        assert list(tables) == [2]
        fronts = tables[2]
        assert list(fronts.columns) == [*FRONT_ID_COLUMNS, "f1", "f2"]
        assert len(fronts) == 2 * 2 * 2 + 2
        assert set(fronts["algorithm"]) == {PIVOT, SLASHED, REFERENCE_ALGORITHM}
        reference = fronts[fronts["algorithm"] == REFERENCE_ALGORITHM]
        assert set(reference["run_id"]) == {0} and set(reference["instance"]) == {"ZDT1"}
        assert fronts_in_one_csv(manifest, working_directory)

    def test_should_keep_the_names_with_slashes_and_arguments_in_the_columns(
        self, working_directory: Path
    ):
        # Arrange
        directory = working_directory / "validation-runs" / "x"
        write_study(_study((DTLZ2,)), directory, working_directory)
        _run_every_job(directory)
        manifest = read_manifest(directory)
        runs = collect_runs(directory, working_directory)

        # Act
        csv = saes_fronts_file(directory, manifest, runs, working_directory, as_zip=False)

        # Assert: read back, the same names, also for the reference front
        fronts = pd.read_csv(io.BytesIO(csv))
        assert set(fronts["instance"]) == {"DTLZ2(12, 3)"}
        assert SLASHED in set(fronts["algorithm"])
        assert list(fronts.columns)[-3:] == ["f1", "f2", "f3"]

    def test_should_write_a_csv_per_number_of_objectives_in_a_zip(self, working_directory: Path):
        # Arrange
        directory = working_directory / "validation-runs" / "x"
        write_study(_study((ZDT1, DTLZ2)), directory, working_directory)
        _run_every_job(directory)
        manifest = read_manifest(directory)
        runs = collect_runs(directory, working_directory)

        # Act
        one_csv = fronts_in_one_csv(manifest, working_directory)
        archive = saes_fronts_file(directory, manifest, runs, working_directory, as_zip=True)

        # Assert: every column of objectives has a value in every row
        assert not one_csv
        with zipfile.ZipFile(io.BytesIO(archive)) as files:
            assert sorted(files.namelist()) == [fronts_csv_name(2), fronts_csv_name(3)]
            two = pd.read_csv(files.open(fronts_csv_name(2)))
            three = pd.read_csv(files.open(fronts_csv_name(3)))
        assert set(two["instance"]) == {"ZDT1"} and set(three["instance"]) == {"DTLZ2(12, 3)"}
        assert not two.isna().any().any() and not three.isna().any().any()

    def test_should_leave_out_the_infeasible_solutions(self, working_directory: Path):
        # Arrange: the first run of the pivot has one feasible solution, its second run none
        directory = working_directory / "validation-runs" / "x"
        write_study(_study((ZDT1,)), directory, working_directory)
        _run_every_job(directory, {(PIVOT, 1): "0.0\n2.0\n", (PIVOT, 2): "1.0\n2.0\n"})
        manifest = read_manifest(directory)
        runs = collect_runs(directory, working_directory)

        # Act
        fronts = saes_fronts(directory, manifest, runs, working_directory)[2]

        # Assert
        pivot = fronts[fronts["algorithm"] == PIVOT]
        assert pivot["run_id"].tolist() == [1]

    def test_should_write_only_the_header_without_fronts(self, working_directory: Path):
        # Arrange
        directory = working_directory / "validation-runs" / "x"
        study = replace(_study((ZDT1,)), problems=(replace(ZDT1, reference_front="missing.csv"),))
        write_study(study, directory, working_directory)
        manifest = read_manifest(directory)

        # Act
        csv = saes_fronts_file(
            directory,
            manifest,
            pd.DataFrame(columns=["contender", "problem", "Run"]),
            working_directory,
            as_zip=False,
        )

        # Assert
        assert csv.decode().strip() == ",".join(FRONT_ID_COLUMNS)
