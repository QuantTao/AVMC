# AVMC reproducible core synthesis

This directory analyzes the archived core position-space frozen replay only. It makes no API calls and runs no training. Dependencies: Python >=3.10, NumPy and Matplotlib (only plotting requires them). All extraction, auditing and exact random enumeration use the Python standard library.

```bash
python3 -m pip install -r /path/to/results_synthesis/requirements-analysis.txt
python3 /path/to/results_synthesis/analyze_results.py --repo /path/to/vmc_replay --out /path/to/new/results_synthesis_reproduced
python3 /path/to/results_synthesis/random_baseline.py --repo /path/to/vmc_replay --out /path/to/new/random_exact
```

Use a fresh output directory to preserve any previous synthesis. The script may regenerate its own deliverables in an existing output directory, but it never writes any original experiment record. Repository discovery uses only core runs/verified paths; it never discovers extension-sweep data. The main analysis does not import JAX, training code, replay.roles, or any API client.

Artifacts:

- `episode_results.csv`: 27 original event traces (including duplicate, rejected and empty records) plus 12 exactly enumerated random branches. `record_origin` and `branch_probability` distinguish them; `included_primary` selects the 16 original held-out policy episodes.
- `aggregate_results.csv`: the two-seed held-out fault and control results, plus exact random expectations. Random branches are not independent episodes.
- `slot_results.csv`: prediction text, before/after measurements, original reviewer verdict, independent numeric prediction rubric, and separately preserved decisions.
- `development_results.csv`: 14 matched reviewer-only experiments. Development end-to-end runs remain in episode_results and are excluded from primary aggregates.
- `random_baseline/`: two exact probability-1/2 branches per selected seed/input, events, scores, and rational expectations. See `random_baseline/README.md`.
- `source_manifest.json`, `record_inventory.csv`, `training_archive_inventory.csv`, `validation.json`, `provenance_checks.json`: source hashes, all score/event inventories and consistency checks.
- `source_snapshots/`: copies of external helper source used to interpret archived development/control runs; analysis remains runnable if those external files are absent.
- `figures/`: publication-sized PDFs with embedded TrueType fonts and 300 dpi PNGs; no error bars or significance tests are inferred from two seeds.
- `results_report.md`, `audit.md`, `development_findings.md`: findings, interpretation limits and unresolved data gaps.

Definitions: frozen recovery requires zero local/solve/direction/weight nonfinite flags, >1 distinct state, and a finite positive applied norm. The random stopping condition is the literal deterministic reviewer gate, documented separately. First recovery includes slot 0 for initially informative healthy controls; termination counts explicit stop slots and rejected slots. Interventions count ridge/resample only. Healthy diagnostic resampling, unnecessary ridge repair, post-recovery actions, unchanged-report no-ops and repeated archived resampling are separate fields. Null CSV cells mean unknown/unmeasured; no energy success, dollar cost or stability is imputed. Model usage sums include cached prompt tokens; measured latency is provider wait only. Diagnosis fields preserve labels and do not assert an invented unique gold label.

Independent prediction assessment uses only central scalar claims and keeps unsupported vector/future/similarity claims in a separate field. See analyze_results.py and slot_results.csv for the exact rubric, and development_analysis.py for the controlled wording tests. These are synthesis annotations, not edits to historical scoring.
