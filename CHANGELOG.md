# Changelog

All notable changes to Evolver-Studio are documented in this file. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and Evolver-Studio adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Its version numbers are independent of
Evolver's: the [README](README.md) says which Evolver release each version works with.

## [Unreleased]

## [1.0.0] - 2026-12-03

First release. Works with Evolver 3.0, which uses jMetal 8.0.1: its fix of problem RE41 makes the
results on RE41 not comparable with those obtained with earlier Evolver versions.

### Added

- Explore › Base algorithms and Meta-optimizers: the parameter space of each algorithm and encoding,
  including the spaces for problems with constraints.
- Explore › Problems: Evolver's problem catalogue, filterable by encoding, family, name and
  constraints.
- Explore › Quality indicators: what each indicator measures and whether it is minimized.
- Run algorithm: run any configurable algorithm of Evolver on a problem, from its default
  configuration or an adjusted one, and inspect the fronts, indicators and solutions of each run.
- Run algorithm: the front drawn while the algorithm runs.
- Training: configure, launch, monitor and cancel a meta-optimization, with six meta-optimizers,
  flat or tree encoding, and a budget of evaluations or computing time.
- Training: export a training as a package for a Slurm cluster, run as independent replications.
- Training analysis: convergence, fronts, population and final configurations of a training, and
  how its configurations differ from the default one.
- Training analysis: import the replications of a training run on a cluster.
- Validation: compare a tuned configuration with the default configurations of Evolver's
  algorithms, in the background, with the hypervolume computed by the app.
- Validation analysis: Wilcoxon pivot table, A12 effect sizes, Friedman, aligned Friedman and Quade
  tests with critical difference plots, Bayesian signed-rank test, boxplots, fronts, attainment
  surfaces and EAF differences, indicator correlations and cost.
- Validation analysis: export of the indicator values and fronts in the formats of SAES 2.
- Support for problems with constraints in every section: constraint-handling techniques, the
  ICMOP and CEP indicators, and the feasibility of runs and configurations.
- LaTeX export of tables, and PNG and PDF export of every chart.
- Nine interactive tutorials, S1 to S9, each paired with Evolver's tutorials.
- Home page with the latest result, the recent runs and the tutorials.
- Download of Evolver's jar from Maven Central, with checksum verification.
- Conda environment with Java 21 and minimum versions of the Python dependencies.
- Drift-detection tests against Evolver's catalogue, and the `/bump-evolver` and
  `/sync-catalogue` commands.

[Unreleased]: https://github.com/jMetal/Evolver-Studio/compare/v1.0.0...develop
[1.0.0]: https://github.com/jMetal/Evolver-Studio/releases/tag/v1.0.0
