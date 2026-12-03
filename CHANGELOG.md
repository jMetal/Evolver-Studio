# Changelog

All notable changes to Evolver-Studio are documented in this file. Evolver-Studio has its own
version numbers, independent of Evolver's: the [README](README.md) says which Evolver release each
version works with.

## 0.1.0 (unreleased)

Works with Evolver 3.0.

### Evolver 3.0

- The app runs **Evolver 3.0**, which is Evolver 2.7 on jMetal 8.0.1: the parameter spaces, default
  configurations, problems and resources are those of 2.7. jMetal 8.0.1 fixes RE41, which rounded
  its continuous variables, so its results are not comparable with those of trainings and
  validation studies made with earlier versions.

### Evolver 2.7

- The app runs **Evolver 2.7** and its resources. The catalogue has each algorithm's parameter space
  and default configuration for **problems with constraints**, and the indicators for them, ICMOP
  (`ConstrainedMultiobjectiveIndicator`) and CEP (`ConstrainedEpsilon`). RDE-MOEA has a default
  configuration only for those problems.
- The values that *Solving a problem with a configurable algorithm* announces are those of Evolver
  2.7, which differ from those of 2.5 with the same seed, and the tutorials name those of Evolver
  with their new numbers.

### Fixes

- The **citation** of Evolver's article in the README gave a wrong volume and year: it is SoftwareX
  24, 2023.
- A page opened **by its URL** before any other showed Streamlit's own sidebar instead of the menu:
  the folder of the pages is now `app_pages/`.
- Run algorithm, Training and Validation **warn** when NormalizedHypervolume may take minutes, or not
  finish: with reference fronts of 6 objectives or more, or of 4 and 5 with many points.

### Explore

- **Problems** shows the number of constraints of each problem and filters those with or without
  them; Training and Validation, which share the listing, have the filter too.
- **Base algorithms** shows, for the Double encoding, the parameter space for problems with
  constraints, and what each constraint-handling technique does.
- **Quality indicators** explains what happens on problems with constraints.

### Run algorithm

- **Problems with constraints**, listed apart from the others: the algorithms run with their
  parameter space and default configuration for them, and are measured with ICMOP and CEP by
  default. The live front draws the whole population, the infeasible solutions in red, and counts
  the feasible ones; the results say in how many runs feasible solutions were found and how much
  each solution violates the constraints. The home page draws only feasible solutions.
- **The front while it runs**, right below the Run button: a run in progress draws the
  non-dominated solutions it has found so far (Evolver's `CURRENT_FRONT.csv`), over the problem's
  reference front, with the run and the evaluation they belong to. It shows 20 fronts spread over
  the run, can be turned off in the budget, is restored when a past run is reopened, and needs
  Evolver 2.3 or later. A fast run can end before the page has drawn more than a few of them, so
  the run **pauses 300 ms after each front** (the budget asks only for that pause, in milliseconds;
  0 does not pause; Evolver 2.4 or later): every front adds that pause, a few seconds in all, and
  every one can be seen.

### Training and Training analysis

- **Trainings on a cluster managed by Slurm.** *Run it on a cluster (Slurm)*, in Training, writes
  the training as a zip, in `cluster-exports/`, instead of launching it: Evolver's jar, the training
  with paths relative to the package, the reference fronts, weight vectors and instances it reads,
  a batch script and a script that submits the independent replications as a job array (adapted
  from Evolver's `scripts/slurm/`), and a README with the steps. The form asks for the
  replications, the time limit, the memory, how to load Java and other sbatch options; the cores are
  those of the meta-optimizer. The scripts check the version of Java, run on the local disk of the
  node if it has one, bring the results back even if the training fails, and submit again only the
  replications that are not done. *Import a training run on a cluster*, in Training analysis, turns
  each finished replication of the folder brought back into a training of the app, once.
- A training asks for an **experiment name**, and keeps its results in
  `results/<algorithm>/<name>.<date-time>` (the folder can be changed). Until now the suggested
  folder was that of ZDT4, whatever was trained. The name identifies the training in Training
  analysis and in Validation.
- **Problems with constraints**: the training set is chosen among the problems without constraints,
  with them or both, before the parameter space, which is then the one that handles constraints.
  The meta-objectives are restricted to those that make sense: ICMOP, EP, NHV and IGD+ with constraints
  (ICMOP and EP by default), all but ICMOP and CEP without them. A **Feasibility** tab, in the
  monitor and in the analysis, tells how many configurations find feasible solutions in all their
  runs, and on which problems they fail; the population draws those that fail in red.

### Validation and Validation analysis

- **Problems with constraints**: a study chooses its problems among those without constraints, with
  them or both. With constraints every algorithm uses its parameter space and default configuration
  for them, the tuned configuration must say how it handles them, and ICMOP and CEP are the default
  indicators. The analysis has a **Feasibility** tab (in how many runs each algorithm found feasible
  solutions); the hypervolume, the fronts and the attainment use only the feasible solutions.
- The files for **SAES** follow its version 2 (now at https://github.com/saes-suite/saes), which no
  longer reads the two CSV files of version 1. *Runs & details* has two buttons:
  - **Indicators for SAES**: one CSV, a row per run and indicator, with the columns `algorithm`,
    `instance`, `metric`, `run_id`, `value` and `maximize`, the dataset `saes.load` reads;
  - **Fronts for SAES** (new): every front of every run and the reference front of each problem,
    as SAES's `pareto` plugin reads them (`pareto.load_csv`) for its attainment surfaces, EAF
    differences with the KS test, and coverage. A study whose problems have different numbers of
    objectives gets a CSV for each, in a zip; on a problem with constraints, only the feasible
    solutions. It is written when the button is pressed.

### Installation

- The Python dependencies have **minimum versions**, those the tests have passed with: Streamlit
  1.63, pandas 3.0, NumPy 2.0, Plotly 7.0, Kaleido 1.0, SciPy 1.17, moocore 0.3 and PyYAML 6.0. An
  older environment is updated by `make env` instead of failing in unexpected ways.
- `make env` installs **Java 21** (`openjdk` from conda-forge) in the Conda environment, so Java
  need not be installed beforehand. The README lists what to have first (git, make and Conda), says
  that the `make` targets run inside the environment and how to activate it to use its tools
  directly, and the "Java was not found" messages point to `make env`.

### Design


- The **menu is at the top** of the page (Home, and a dropdown each for Explore, Solve,
  Meta-optimization and Learn) instead of on the left.
- A **theme** of its own (`.streamlit/config.toml`): the colors of the logo, Montserrat for
  headings, light and dark variants, and no developer options in the toolbar.
- There is **no sidebar**: the jar's status (a missing jar with its download button, a missing
  Java) is shown at the top of the page, and only when there is something to say.
- The **home page** is a panel of the studio: a first action (run an algorithm, start a training,
  take the tour) beside the front of the latest result of either use — or the run in progress —,
  a band with what Evolver offers (read from the jar) and the tutorials written, the three steps
  (Explore, Solve, Meta-optimization) as numbered columns with their pages and how many runs there
  are, and the tutorials by level below. It takes the colors of the logo. Under the title it says
  which Evolver and which Java are in use, it lists the newest runs of either use, and each figure
  of the band has examples read from the jar (algorithms, meta-optimizers, problem families,
  indicators).

### Documentation

- The **README** is rewritten for new users: why Evolver-Studio, a gallery of screenshots of the
  home page, the training monitor, a training's convergence and a validation's effect sizes and
  fronts, the workflow, the pages, the tutorials, where the data lives and troubleshooting.
  `scripts/screenshots.py` retakes the screenshots from a running app with headless Chrome.

### Tutorials

- **Tutorial S9, *Problems with constraints*** (pairs with E12): the constraint-handling techniques;
  how ICMOP measures a run that may find no feasible solution; NSGA-II without a technique, with
  cdp and with push and pull on DASCMOP2 and DASCMOP5; and a training that chooses the technique,
  with how it reaches the configurations that find feasible solutions. Its text is computed from
  the reader's runs.
- **Tutorial S1, *A tour of Evolver-Studio*** (pairs with E4): how the app connects to Evolver (Java
  and the jar, checked live), what Evolver offers (read from the jar's manifest), what each page is
  for, and where runs and results are kept.
- *A tour of Evolver-Studio* links Evolver's E4, *Evolver in 10 minutes* (it linked E16), names the
  four steps of meta-optimization, and lists what to read next from the catalogue.
- **Tutorial *Analyzing a validation*** (pairs with E8): reads the study of *Validating a
  configuration* with the views of Validation analysis, tab by tab — the verdict and the correction
  for many comparisons, the Wilcoxon pivot table, effect sizes, the ranking (and why four problems
  are too few to rank), a Bayesian test, the fronts and the attainment differences, indicator
  agreement and cost, and what to put in a paper. Its text is read from the study.
- *Solving a problem with a configurable algorithm* begins with a new step, **Choosing a
  problem**: the listing of Explore › Problems and what it says of each problem, with a quick
  check read from the jar's problem catalogue.
- **Tutorial *Your first guided training*** (pairs with E3): the training of Evolver's E3 (NSGA-II
  tuned for ZDT4 by NSGA-II, NHV and EP, 2000 configurations), piece by piece; a button opens
  Training with it in the form, to launch and follow it there; then it reads what the training
  found (or, until the reader has run one, the training that ships with the app) and runs the
  configuration with the lowest NHV and the default NSGA-II five times each on ZDT4 — which can
  show that a configuration chosen by a single run per configuration was a lucky one.
- **Tutorial *Customizing a training run*** (pairs with E5, E6, E10): what else a training can
  choose and why — the training set, the meta-objectives and the runs per configuration (how
  Evolver aggregates them: the median over the runs, the mean over the problems), a calculator of
  the cost, the parameter space (how removing crossovers shrinks the flat encoding), the
  meta-optimizer with its encoding and budget, and binary and permutation problems; each step
  opens Training with an example.
- **Tutorial *Analyzing training results*** (pairs with E7): reads a real training that ships
  with the app (`evolver_studio/tutorial_data/analysis/`) with the views of Training analysis —
  summary, convergence, front and population, final-front configurations, parameter agreement.
- The written tutorials are renumbered, as Evolver does: S1 tour, S2 parameter spaces, S3 solving,
  S4 first training, S5 customizing a training, S6 training analysis, S7 validation, S8 validation
  analysis. Their text names
  the other tutorials by title, not by number.

### Quality indicators: which way is better

- Each quality indicator of the catalogue says whether it is **maximized**, and the analysis of a
  validation follows it (the best median, the A12 effect size and the Wilcoxon verdict, the
  highlighted cells, "lower/higher is better", the `Maximize` column of SAES's metrics file).
  Every indicator Evolver offers today is minimized; Explore › Quality indicators shows the
  direction of each.
- *Validation* offers the **Hypervolume** (HV, maximized), which Evolver does not register:
  Evolver-Studio computes it from each run's front (`run-K/FUN.csv`) as Evolver computes its own
  hypervolume indicators (the front normalized with the reference front's bounds, clipped to
  [0, 1], reference point (1, ..., 1)), with moocore (a new dependency), and keeps it in each job's
  `STUDIO_INDICATORS.csv`. On the 360 fronts of a WFG study and on DTLZ2 with 3, 4 and 6
  objectives, 1 - HV/HV(reference front) equals Evolver's NormalizedHypervolume to 1e-15.
- *Validation* no longer offers **HypervolumeMinus**: it only exists so that a training can
  minimize the hypervolume; *NormalizedHypervolume* tells the same about a validation.

### The four steps of meta-optimization

- The Meta-optimization menu follows the workflow: **Training**, **Training analysis** (the page
  called *Analysis* until now), **Validation** and **Validation analysis**. Validation designs,
  runs and follows a study, and offers to analyze it when it finishes.
- **Validation analysis** reads a study, for the indicator chosen, in eleven tabs, with an optional
  correction of the Wilcoxon tests for being many (Holm or Benjamini-Hochberg) that the verdicts,
  the marks and the LaTeX table follow:
  - *Verdict*: the pivot's wins, ties and losses against each algorithm, per indicator;
  - *Wilcoxon*: the Wilcoxon pivot table (median and IQR, `+`/`-`/`=`, best two shaded), on
    screen and as LaTeX, and each comparison's p-value and A12;
  - *Effect size*: a heatmap of A12, shaded by the size of the effect as Vargha and Delaney
    classify it (negligible, small, medium, large), in ColorBrewer's RdBu or in grays for
    printing in black and white;
  - *Ranking*: average ranks, Friedman's test, Demšar's critical difference plot (Nemenyi) and
    Holm's procedure against the pivot, with a LaTeX table; the Friedman aligned-ranks and Quade
    tests (more power with few problems); and Wilcoxon's signed-rank test of the pivot against
    each algorithm over the problems, with Holm's procedure;
  - *Bayesian*: Benavoli et al.'s Bayesian signed-rank test, the probabilities that the pivot is
    better, practically equivalent (a ROPE, on relative or absolute differences) or worse, and
    its posterior in a simplex;
  - *Distributions*: boxplots;
  - *Fronts*: the median, best or worst run of each algorithm on a problem, a panel each on the
    same axes: the reference front first, then the pivot's and the others', each over the
    reference front, faint (2D scatters for two objectives, 3D for three, a parallel-coordinates
    chart each for more);
  - *Attainment* (two objectives): the best, median and worst attainment surfaces of each
    algorithm, and the differences of the empirical attainment functions of the pivot and another
    (where in the objective space each reaches more often), with moocore;
  - *Indicators*: Spearman's correlation of every pair of indicators, within each problem;
  - *Cost*: the median computing time of a run;
  - *Runs & details*: the study's design, every run, and the CSV files SAES reads.

### Saving tables and charts

- A study's results are saved as the two CSV files **SAES** reads: the results (one row per run
  and indicator: `Algorithm`, `Instance`, `MetricName`, `ExecutionId`, `MetricValue`) and the
  metrics (`MetricName`, `Maximize`).
- The **Wilcoxon pivot table** and the **ranking** are saved as LaTeX documents that compile on
  their own. The Wilcoxon table has the layout of SAES's (and of Evolver's
  `scripts/wilcoxon_pivot_tables.py`), but is written by Evolver-Studio, without SAES, and with the
  rank-sum test (SAES pairs the runs with the signed-rank test; they are independent).
- **Every chart** of the app (fronts, solutions, boxplots, convergence, population, parameters, in
  the pages and in the tutorials) has **PNG** and **PDF** buttons. The images are made with Kaleido
  (a new dependency) in the Chrome installed on the computer, only when a button is pressed.
- The **critical difference plot** is drawn for papers: black on white, thin lines, a scale with
  half-rank ticks, the critical difference as a rule above it, each group of algorithms that do not
  differ significantly as a thin bar on a row of its own, and each name with its average rank (the
  pivot in bold), on both sides of the scale.

### Validation

- The algorithms the tuned configuration is compared with start from their default configuration,
  and each has an **Adjust the parameters** form, the one of *Run algorithm*: a changed algorithm
  enters the study as "<name> (adjusted)", and *Open in Validation* brings it back adjusted.
- The problems of a study, and those of a training set in *Training*, are set with the form of *Run
  algorithm* instead of a text table: **Set its arguments** gives an input per argument, with its
  name and its default, and the reference front is chosen among the problem's own and follows its
  number of objectives (DTLZ1 with 6 objectives offers DTLZ1.6D.csv); another file can still be
  typed. With Evolver 3.0, whose manifest names the objectives of WFG as those of the other
  families, this also lets WFG run with 3 objectives.

### Training analysis

- *Training*'s best configurations, while it runs and once it has finished, have a **Validate this
  configuration** button that opens *Validation* with the chosen one as the tuned configuration (the
  box can still be copied and pasted there by hand). Validation opens with the algorithm and the
  population size of the training, and the list of problems empty, for you to fill. The
  indicators are Validation's own, not those the training minimized: a validation measures every
  front it gets with the indicators chosen for it.

- *Meta-optimization › Training analysis* lists the finished trainings and, for the one chosen, shows how it
  was run and what it took, how its meta-objectives converged, the front and (if it was written) the
  population at each checkpoint, and the configurations of its final front. A configuration can be
  downloaded, sent to *Validation* as the tuned configuration, or to *Run algorithm* on one of the
  training's problems. A *Parameters* tab shows, per parameter, how much the front's configurations
  agree and where they differ from the algorithm's default configuration.

### Moving to Evolver 2.5

- **SPEA2** as a meta-optimizer takes the operators of NSGA-II (crossover, mutation and selection,
  from `SPEA2MetaDouble.yaml`) plus the optional `knnNeighborhoodSize` and `knnNormalizeObjectives`,
  and supports the tree encoding (`SPEA2MetaTree.yaml`, `MetaSPEA2TreeConfiguration.yaml`).
- **AGE-MOEA**: Run algorithm offers its two default configurations, AGE-MOEA and AGE-MOEA-II, as
  for the variants of RVEA; the parameter that selects the variant is `replacement` (`agemoea` or
  `agemoeaII`), also in AGE-MOEA as meta-optimizer.
- The problems of the WFG family name their arguments as the others (`numberOfPositionParameters`,
  `numberOfDistanceParameters`, `numberOfObjectives`), so their number of objectives is recognized.
- The bundled resources come from tag `v2.5` (MaF's reference fronts are still left out, now also
  the new three-objective ones).

### Moving to Evolver 2.4

- **Base algorithms**: NSGA-III, SMS-EMOA, RDE-MOEA, AGE-MOEA, PAES and SSMOEA can be launched from
  Training and Run algorithm, and MOEA/D also with its Binary and Permutation encodings, as
  Evolver's `DescribeMain` registers them. Run algorithm starts from the default configuration the
  jar ships for each, where there is one. MOPSO is still browsable only.
- **Problems**, from the problem catalogue of Evolver's `DescribeMain`:
  - *Explore › Problems* lists every problem with its family, encoding, number of objectives and
    variables, constructor arguments and reference fronts, filtered by encoding, family and name.
  - *Run algorithm* offers binary and permutation problems (ZDT5, OneZeroMax, the TSP instances),
    shows only the algorithms that solve the chosen problem's encoding, lets its arguments be set
    (the number of objectives and variables of DTLZ, WFG or ZCAT, for instance), picks the
    reference front with its number of objectives and warns when the chosen one has another. A
    past run's arguments are restored with it.
  - *Training*: a problem of the training set can be given its arguments, the curated names
    offered are those of the base algorithm's encoding, and a problem of another encoding is
    reported before launching.
- **Validation**: compare a tuned configuration (a configuration of a finished training run, or
  one pasted) with the default configurations of Evolver's algorithms, on problems of one encoding.
  Every algorithm runs many times on every problem, with the same population size, evaluation
  budget and seeds, in the background (a blinking label counts the jobs finished, and the study can
  be cancelled); an algorithm that reads weight vectors is left out of the problems that have no
  file for the population size. The results show the median of each indicator per problem, a
  Wilcoxon rank-sum test and the A12 effect size of each algorithm against the tuned one, boxplots
  per problem and every run, with CSV downloads. The problems are chosen from a list or from the
  listing of Explore › Problems, as in Training. Studies are kept under `validation-runs/` and can
  be reopened. Needs scipy.
- **Tutorial *Validating a configuration*** (pairs with E8): it runs a small validation study
  in the background and reads it step by step. The pivot is the NSGA-II that Evolver's tutorial E8
  tuned for the nine bi-objective WFG problems (bundled in Evolver's jar), against the default
  NSGA-II, MOEA/D and RVEA, on two WFG problems it was tuned for and on ZDT1 and DTLZ2 with two
  objectives, which it never saw. The steps read the medians, the Wilcoxon test and the A12 effect
  size, what the same comparison says with 5 to 15 runs, and the problems seen and not seen in the
  tuning; what the text says about the results is read from them, and one comparison that the test
  cannot settle is used as the example. "Open in Validation" fills Validation's form with the study.
  It needs Evolver 2.4 or later.
- **Training monitor**, for runs that last hours: tabs with the progress, pace, time left and a
  warning when the run seems stuck (*Overview*); the front; optionally the meta-optimizer's whole
  population at a checkpoint, with the front over it and a control to browse the earlier ones
  (*Population*, from a checkbox before launching, which makes Evolver write
  `POPULATION_INDICATORS.csv`); how the best, the median and the worst of each meta-objective
  improve, by evaluations or by computing time (*Convergence*); the configurations found so far,
  one of them downloadable (*Best so far*); and the runner's log. The files are followed from where
  the last refresh stopped, so a run of days does not slow the page down, and a finished run shows
  the same views. Verified with real runs.
- **Training**: the **meta-objectives** (two quality indicators that Evolver computes, Spread only
  for problems with two objectives), the **independent runs** that measure each configuration and
  the **base population size** (checked against the weight vector files for MOEA/D and RVEA) can be
  chosen; they were fixed to EP and NHV, one run and 100.
- **Training**: the size of the meta-optimizer's population can be chosen (Random Search has none),
  the update frequency must be a multiple of it (Evolver writes a checkpoint only then, and a
  frequency that was not gave no checkpoints), SPEA2 and SMPSO say which operators they hardcode
  and why they have no tree encoding instead of showing an empty box, and the preview of the
  request says where the parameter space file will be instead of a placeholder.
- **Fixes in Training**: the runner's output goes to `runner.log` (it was a pipe that nobody read,
  which in a long run could block Evolver); a run that has not written its first status yet is
  found, so the page no longer shows the launch form again right after *Launch*; and the
  configurations a training found are those of its last checkpoint, no longer those of every
  checkpoint (this affected the tuned configurations Validation offers).
- **Training**: a selector chooses the meta-optimizer's encoding, flat or tree (the latter for the
  meta-optimizers that support it), right before the box with its operator flags, which start
  from the example file of the chosen encoding; and another chooses when the meta-optimizer stops,
  after a number of evaluations or an amount of computing time (Evolver takes one limit or the
  other), with the progress shown as time spent of the limit. Verified with real runs of the tree
  encoding and of a time limit.
- **Training**: the problems of the training set are chosen from a list instead of typed (the
  problems of the base algorithm's encoding, with the option to type any other jMetal class name),
  and a *Browse the problems* switch shows the listing of Explore › Problems, with its filters, to
  select several rows at once and add them to the set. Each chosen problem gets its reference
  front when there is no doubt about which one (DTLZ2's three-objective front, for instance).
- **Tutorials** numbered as Evolver numbers its own: only the written ones have a number,
  consecutive by level (*Exploring a parameter space* is now S2 and *Solving a problem with a
  configurable algorithm* S3), and the planned ones are listed without one. Each pairs with
  Evolver's tutorials by their new numbers, and the catalogue links to Evolver's tutorials index.

### Added

- **Explore**, four read-only pages: *Base algorithms* and *Meta-optimizers* show the parameter space
  of each algorithm, per encoding, as a filterable table (one row per parameter, with the condition
  that activates it); *Quality indicators* lists the indicators a training run can minimize;
  *Problems* is a placeholder. The pages open with nothing selected, and warn when the Evolver jar
  in use is older than the release the app mirrors.
- **Training**: configure, launch, monitor and cancel a meta-optimization run, with a live view of
  the front of configurations found. NSGA-II (Double, Binary and Permutation), MOEA/D and RVEA as base
  algorithms; NSGA-II, AGE-MOEA, SPEA2, SMPSO, AsyncNSGA-II and Random Search as meta-optimizers,
  with the flat encoding and, for NSGA-II, AGE-MOEA, AsyncNSGA-II and Random Search, the tree
  encoding. Arbitrary multi-problem training sets, and a guided or expert editor of the base
  algorithm's parameter space.
- **Run algorithm**: run one of Evolver's configurable algorithms (NSGA-II, MOEA/D, RVEA) on a
  problem, through `cli.solving`. The configuration starts from the algorithm's default one and can
  be adjusted within its parameter space (a widget per active parameter, limited to what the space
  allows, with the parameters that changed marked); the fronts of the independent runs are plotted
  over the problem's reference front, with the quality indicators of each run and their summary, and
  the results can be downloaded. Every run is kept under `solve-runs/` and can be reopened.
  For MOEA/D and RVEA the population size is chosen among the sizes that have a weight vector file
  for the problem's number of objectives, instead of failing when none matches. A past run can be
  repeated: "Use this configuration for a new run" fills the form with its problem, algorithm,
  configuration (the adjusted one included) and budget, and "Download request.yaml" gives the file
  to run it outside Evolver-Studio with `SolveRunnerMain`. A *Solutions* tab lists the solutions of
  a run with their objectives and decision variables, filters them by a range for each objective,
  shows the variables of a selected one (as a permutation when it is one) and downloads the table.
  While a run is in progress the page shows a blinking label with the evaluation it is at (with
  Evolver 2.3 or later; with an older one, only that it is running) and a button to cancel it, and
  moves on to its results when it ends.
- **Tutorials**, with the first one, *Exploring a parameter space*, which pairs with Evolver's
  tutorial E1: it reads a space in the same table the Explore pages show, with its *Active if*
  column and filter, writes the configuration a choice of values gives, and ends with the
  meta-optimizers' operators and the quality indicators. The second one, *Solving a problem with a
  configurable algorithm* (pairs with E2), runs NSGA-II, MOEA/D and RVEA through Run algorithm:
  every step has a prepared run (fixed seed, with the values the text announces) that can be run in
  the tutorial or opened in Run algorithm, to repeat it by hand.
- A **home page** with a card for each part of the app, and a menu grouped by purpose (Explore,
  Solve, Meta-optimization, Learn). *Analysis* is a placeholder.
- No Evolver checkout and no Maven needed: the app downloads Evolver's release jar from Maven Central
  (checksum-verified) and copies the reference fronts, weight vectors and TSP instances it needs from
  the release's tag (`make sync-resources`). `EVOLVER_JAR` runs it against another build.
- Drift detection between the app's catalogue of algorithms and Evolver's `DescribeMain` manifest and
  parameter spaces (`tests/test_catalogue.py`), and the `/sync-catalogue` and `/bump-evolver`
  commands to keep the app in line with an Evolver release.
