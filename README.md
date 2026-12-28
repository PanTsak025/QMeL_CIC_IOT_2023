# Learning quantum representations for network intrusion detection

Code for a controlled study of **trainable quantum feature maps** for network intrusion detection: Quantum Metric
Learning (QMeL), end-to-end training, joint training and kernel–target alignment, read out by a **fidelity
classifier**, a **QSVM** (quantum fidelity kernel + classical SVM) or a **variational quantum classifier (VQC)**,
against classical counterparts on identical rows and features. Datasets: CIC-IoT-2023 (main) and ToN-IoT
(independent replication). All quantum models run in exact simulation (PennyLane).

The design, the arms, the fairness rules and every success criterion are fixed in **[PROTOCOL.md](PROTOCOL.md)**
before the experiments run. Background in plain words: **[docs/lesson_01_states_fidelity_qmel.md](docs/lesson_01_states_fidelity_qmel.md)**.

## Layout

| Path | Content |
|---|---|
| `qmelnids/encoding.py` | trainable encoding (data re-uploading, per-upload scales, ZZ + RY), scales-only variant, fidelity kernel |
| `qmelnids/objectives.py` | HS-QMeL, normalised QMeL, kernel–target alignment (written with fidelities only) |
| `qmelnids/training.py` | training of encodings and VQC readouts; fidelity classifier; QSVM |
| `qmelnids/classical.py` | RBF mean-similarity, RBF-SVM, parameter-matched MLP, LogReg, RF, RF on all features |
| `qmelnids/arms.py` | the 16 arms (+ KTA arms, budget control) and one job = task × qubits × size × seed |
| `qmelnids/metrics.py`, `geometry.py` | detection metrics (incl. low false-alarm operating points) and state geometry |
| `data/prepare_cic_pools.py` | CIC-IoT-2023 cleaning: NaN/inf, exact duplicates, label conflicts, hash split |
| `data/build_tasks_cic.py` | tasks, feature sets F1/F2/F3, disjoint selection pool, calibration and large benign sets |
| `data/inventory_ton.py` | ToN-IoT step 1: read-only inventory (columns, missing markers, types, time ranges, duplicates, conflicts) |
| `data/prepare_ton_pools.py` | ToN-IoT cleaning on the 33 inputs: duplicates once, conflicting records removed, hash split, pools per type; per-label duplicate/conflict reports; `verify` stage |
| `data/build_tasks_ton.py` | ToN-IoT tasks: one-hot encoding, the same global rule, per-task mRMR and screening, rare-class slices |
| `experiments/run.py` | runs a config (parallel, resumable) |
| `experiments/configs/` | one JSON file per experiment |
| `analysis/summarise.py` | tables and pre-specified tests of one experiment |
| `analysis/sweep.py` | curves and E1's conclusions across qubits or training sizes |
| `analysis/ceiling.py` | ceiling group by the frozen rule (best single-feature stump >= 0.90 on validation, unrounded), both datasets |
| `analysis/matched.py` | diagnostic: every model's balanced accuracy on test rows that repeat a training row vs new rows, from the saved scores |
| `analysis/geometry_within.py` | RQ3 post-hoc: geometry change vs F1 change against the fixed encoding, within tasks, per readout |
| `analysis/task_level.py` | post-hoc: seed-level (registered) and task-level statistics side by side; objective × readout interactions; E12 merge |
| `analysis/low_fpr.py` | post-hoc: recall at 0.1/0.5/1% FPR with achieved FPR, bootstrap intervals, partial AUC, unseen vs repeated attacks |
| `analysis/audit_sampling.py` | v1.6 audit: family composition of every slice of multi-family classes, original vs corrected; identical vectors between slices |
| `analysis/fs_discrete_diagnostic.py` | v1.6: feature ranking with one-hot columns as discrete vs as used (continuous) |
| `analysis/costs.py` | v1.6: measured wall-clock cost per training strategy from the saved job timings |
| `analysis/e14_compare.py` | v1.6: original vs corrected pooled task; builds merged (corrected) result folders |
| `analysis/e15_security.py` | v1.6 E15: operating points with independent calibration, paired bootstrap, pooled detectors' family recall, unmatched inputs, prevalence |
| `analysis/temporal_audit.py` | v1.6 E16 gate: temporal feasibility audit (data only) |
| `qmelnids/oppoints.py` | conservative thresholds and weighted partial AUC (tested against brute force and scikit-learn) |
| `analysis/overlap.py` | diagnostic: held-out rows identical to a training row in the selected features and after the angle transform |
| `analysis/figures.py` | paper figures, drawn only from the tables the scripts above write |
| `analysis/compare_conditions.py` | compares runs under different feature sets or masking, paired by task and seed |
| `tests/test_math.py` | checks of the equations used in the paper |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -q
```

## 1. Check that the code reproduces the pilot

The Study 1 pilot task file is included (`data/pilot_tasks/`). This reruns 9 seeds of four arms and must give the
per-seed macro-F1 values of the pilot sweep exactly (e.g. seed 0: 0.622, 0.641, 0.627, 0.704):

```bash
python experiments/run.py --config experiments/configs/check_pilot_reproduction.json --workers 4
```

## 2. Data (CIC-IoT-2023)

Download the merged CSV release (63 files) to a folder, e.g. `data/raw/CIC-IoT-2023/`. Then:

```bash
python data/prepare_cic_pools.py all --data data/raw/CIC-IoT-2023 --out data/prepared/cic
python data/build_tasks_cic.py --prepared data/prepared/cic --feature-set F2 F1 F3
python data/build_tasks_cic.py --prepared data/prepared/cic --feature-set F2 --tasks Labels34 --n-val 100 --n-sel 500
```

`prepare_cic_pools.py` must report 19,852,712 clean rows and 1,152,528 label-conflict rows; the global preprocessing must keep 33 features in F1, 31 in F2 and 28 in F3. Labels34 uses smaller validation and selection slices because seven rare labels have too few training rows (see `docs/E0_data_audit.md`). The screening tables of
`build_tasks_cic.py` (single-feature stumps per task) are written to `data/prepared/cic/reports/`.

## 3. Experiments

```bash
python experiments/run.py --config experiments/configs/pilot_timing.json --workers 1   # timing pilot (PROTOCOL 8)
python experiments/run.py --config experiments/configs/E1_cic_main.json --workers 8    # E1
```

Then the tables and pre-specified tests (central representation × readout table, comparisons P1–P7 with Holm and
bootstrap intervals, security metrics, geometry vs performance):

```bash
python analysis/summarise.py --results results/E1_cic_main
```

**E2 (lab artefacts)**: four runs, then one comparison with E1:

```bash
python experiments/run.py --config experiments/configs/E2_F1_original.json --workers 8
python experiments/run.py --config experiments/configs/E2_F3_conservative.json --workers 8
python experiments/run.py --config experiments/configs/E2m_mask_construction.json --workers 8
python experiments/run.py --config experiments/configs/E2m_mask_environment.json --workers 8
python analysis/compare_conditions.py --pair results/E2_F1_original results/E1_cic_main "F1 vs F2" --pair results/E2_F3_conservative results/E1_cic_main "F3 vs F2" --pair results/E2m_mask_construction results/E2_F1_original "F1 masked (Number, Tot sum) vs F1" --pair results/E2m_mask_environment results/E1_cic_main "F2 masked (TTL, HTTPS, IAT) vs F2"
```

**E4 / E5 (scale sweeps)**: qubits 2, 6, 8 and sizes 25–800, with E1 as the anchor point:

```bash
python experiments/run.py --config experiments/configs/E4_cic_qubits.json --workers 8
python experiments/run.py --config experiments/configs/E5_cic_sizes.json --workers 8
python analysis/sweep.py --axis qubits  --runs results/E4_cic_qubits results/E1_cic_main --out results/E4_analysis
python analysis/sweep.py --axis n_train --runs results/E5_cic_sizes  results/E1_cic_main --out results/E5_analysis
python analysis/figures.py --e1 results/E1_cic_main/analysis --e4 results/E4_analysis --e5 results/E5_analysis --out docs/paper/figures
```

**Ceiling group (frozen rule, both datasets; PROTOCOL v1.4)** and the train–test representation diagnostics for E1:

```bash
python analysis/ceiling.py --prepared data/prepared/cic --feature-set F2 --tasks DDoS_vs_Benign DoS_vs_Benign Mirai_vs_Benign Recon_vs_Benign Spoofing_vs_Benign BruteForce_vs_Benign Web_vs_Benign AllAttacks_vs_Benign Families8
python analysis/overlap.py --config experiments/configs/E1_cic_main.json --out results/E1_cic_main/analysis
python analysis/matched.py --config experiments/configs/E1_cic_main.json --results results/E1_cic_main --ceiling-json data/prepared/cic/reports/ceiling_F2.json
```

## 4. ToN-IoT (independent replication)

Download the full processed network dataset (`Network_dataset_1.csv` … `Network_dataset_23.csv`, 22,339,021 rows) to
`data/raw/Ton_IoT/`. Inventory (read-only), cleaning, verification and tasks:

```bash
python data/inventory_ton.py --data data/raw/Ton_IoT --out data/prepared/ton
python data/prepare_ton_pools.py all --data data/raw/Ton_IoT --out data/prepared/ton
python data/build_tasks_ton.py --prepared data/prepared/ton
python analysis/ceiling.py --prepared data/prepared/ton --feature-set F2
```

`prepare_ton_pools.py` must report 6,764,245 clean records (ransomware 91, MITM 994, backdoor 1,144), 0 hash
collisions and 100% reproduced pool hashes; `build_tasks_ton.py` must keep 144 eligible columns; `ceiling.py` must give
no ceiling task, with DDoS near the threshold (0.897764). Then E3 and the sweeps (E3 is their anchor point):

```bash
python experiments/run.py --config experiments/configs/E3_ton_main.json --workers 8
python experiments/run.py --config experiments/configs/E6_ton_qubits.json --workers 8
python experiments/run.py --config experiments/configs/E7_ton_sizes.json --workers 8
python analysis/summarise.py --results results/E3_ton_main --ceiling-json data/prepared/ton/reports/ceiling_F2.json --groups split --sensitivity-exclude DDoS_vs_Normal
python analysis/sweep.py --axis qubits --runs results/E6_ton_qubits results/E3_ton_main --out results/E6_analysis --ceiling-json data/prepared/ton/reports/ceiling_F2.json --groups split --sensitivity-exclude DDoS_vs_Normal
python analysis/sweep.py --axis n_train --runs results/E7_ton_sizes results/E3_ton_main --out results/E7_analysis --ceiling-json data/prepared/ton/reports/ceiling_F2.json --groups split --sensitivity-exclude DDoS_vs_Normal
python analysis/overlap.py --config experiments/configs/E3_ton_main.json --out results/E3_ton_main/analysis
python analysis/matched.py --config experiments/configs/E3_ton_main.json --results results/E3_ton_main --ceiling-json data/prepared/ton/reports/ceiling_F2.json
```

## 5. Post-hoc analyses and the ToN budget control (PROTOCOL v1.5)

No training except E12. Within-task geometry (RQ3), dependence-aware statistics with objective × readout
interactions (also gives the CIC binary-only and multiclass tables), and the low false-alarm verification:

```bash
python analysis/geometry_within.py --results results/E1_cic_main --ceiling-json data/prepared/cic/reports/ceiling_F2.json
python analysis/geometry_within.py --results results/E3_ton_main --ceiling-json data/prepared/ton/reports/ceiling_F2.json --sensitivity-exclude DDoS_vs_Normal
python analysis/summarise.py --results results/E1_cic_main --ceiling-json data/prepared/cic/reports/ceiling_F2.json --groups split
python analysis/task_level.py --results results/E1_cic_main --ceiling-json data/prepared/cic/reports/ceiling_F2.json
python analysis/task_level.py --results results/E3_ton_main --ceiling-json data/prepared/ton/reports/ceiling_F2.json --sensitivity-exclude DDoS_vs_Normal
python analysis/low_fpr.py --config experiments/configs/E1_cic_main.json --results results/E1_cic_main --tasks AllAttacks_vs_Benign
python analysis/low_fpr.py --config experiments/configs/E3_ton_main.json --results results/E3_ton_main --tasks Backdoor_vs_Normal AllAttacks_vs_Normal Scanning_vs_Normal
```

E12 on ToN (A12 for 900 steps on every E3 task and seed), then the equal-budget comparisons:

```bash
python experiments/run.py --config experiments/configs/E12_ton_budget.json --workers 8
python analysis/task_level.py --results results/E3_ton_main --ceiling-json data/prepared/ton/reports/ceiling_F2.json --sensitivity-exclude DDoS_vs_Normal --extra-runs results/E12_ton_budget
```

## 6. Methodological corrections (PROTOCOL v1.6)

**Phase 1 audit** (no training): family composition of every slice of the pooled tasks on the real task files;
feature-selection diagnostic; measured training costs:

```bash
python analysis/audit_sampling.py --task-dirs data/prepared/cic/tasks/F2 data/prepared/ton/tasks/F2 --prepared data/prepared/cic data/prepared/ton --out results/audit
python analysis/fs_discrete_diagnostic.py --prepared data/prepared/ton --out results/audit
python analysis/costs.py --runs results/E1_cic_main results/E3_ton_main results/E12_ton_budget --out results/audit
```

**E14** (corrected pooled tasks; new result folders, originals untouched):

```bash
python experiments/run.py --config experiments/configs/E14_cic_allattacks.json --workers 8
python experiments/run.py --config experiments/configs/E14_ton_allattacks.json --workers 8
python experiments/run.py --config experiments/configs/E14v_cic_valonly.json --workers 8
python experiments/run.py --config experiments/configs/E14v_ton_valonly.json --workers 8
python experiments/run.py --config experiments/configs/E14s_E2_F1_original.json --workers 8
python experiments/run.py --config experiments/configs/E14s_E2_F3_conservative.json --workers 8
python experiments/run.py --config experiments/configs/E14s_E2m_mask_construction.json --workers 8
python experiments/run.py --config experiments/configs/E14s_E2m_mask_environment.json --workers 8
python experiments/run.py --config experiments/configs/E14s_E4_cic_qubits.json --workers 8
python experiments/run.py --config experiments/configs/E14s_E5_cic_sizes.json --workers 8
```

E14 comparison, then the merged (corrected) benchmark analyses:

```bash
python analysis/e14_compare.py --orig results/E1_cic_main --corrected results/E14_cic_allattacks --valonly results/E14v_cic_valonly --task AllAttacks_vs_Benign --task-dir data/prepared/cic/tasks/F2 --merged-out results/E1_cic_main_E14corrected
python analysis/e14_compare.py --orig results/E3_ton_main --corrected results/E14_ton_allattacks --valonly results/E14v_ton_valonly --task AllAttacks_vs_Normal --task-dir data/prepared/ton/tasks/F2 --merged-out results/E3_ton_main_E14corrected --extra-orig results/E12_ton_budget
```

**E15** (low-FPR security evaluation; saved scores only) and the **E16 feasibility audit** (data only):

```bash
python analysis/e15_security.py --dataset cic --main-run results/E1_cic_main --pooled-run results/E14_cic_allattacks --task-dir data/prepared/cic/tasks/F2 --ceiling-json data/prepared/cic/reports/ceiling_F2.json --out results/E15_cic
python analysis/e15_security.py --dataset ton --main-run results/E3_ton_main --pooled-run results/E14_ton_allattacks --task-dir data/prepared/ton/tasks/F2 --ceiling-json data/prepared/ton/reports/ceiling_F2.json --out results/E15_ton
python analysis/temporal_audit.py --prepared data/prepared/ton --data data/raw/Ton_IoT --out results/E16_audit
```

`results/` and all `.csv` files are not committed (`.gitignore`). To keep a printed analysis in the repository,
add `| tee posthoc_outputs/<name>.txt` to its command; the v1.5 outputs are in `posthoc_outputs/1–7_*.txt`.

## 7. Final experiments (PROTOCOL v1.7): E12 on CIC and E17

E12 on CIC trains the end-to-end VQC for 900 steps (90 trainings). E17 trains nothing: it reads the saved QMeL-FT
encodings with the QSVM and the fidelity rule, and stops if the original QSVM numbers are not reproduced.

```bash
python experiments/run.py --config experiments/configs/E12_cic_budget.json --workers 4
python experiments/run.py --config experiments/configs/E12_cic_budget_pooled.json --workers 4
python analysis/ft_qsvm.py --main-run results/E1_cic_main --pooled-run results/E14_cic_allattacks --budget-runs results/E12_cic_budget results/E12_cic_budget_pooled --out results/E17_cic
python analysis/ft_qsvm.py --main-run results/E3_ton_main --pooled-run results/E14_ton_allattacks --budget-runs results/E12_ton_budget --out results/E17_ton
```

## Documentation

| File | Content |
|---|---|
| [docs/PROJECT_RECORD.md](docs/PROJECT_RECORD.md) | **the full record: what was done, why, how it was verified, limits, open decisions** |
| [PROTOCOL.md](PROTOCOL.md) | the research protocol (v1.6) with every dated amendment in Section 0 |
| `docs/E0_data_audit.md`, `docs/E0_ton_inventory.md` | data audits: CIC-IoT-2023 and ToN-IoT (inventory, cleaning, verification, tasks, ceiling rule) |
| `docs/E1_results.md`, `E2_results.md`, `E4_results.md`, `E5_results.md` | CIC experiments: main benchmark, lab artefacts, qubits, training size |
| `docs/E3_results.md`, `E6_E7_results.md` | ToN experiments: replication, qubits and training size |
| `docs/matched_diagnostic.md` | new vs repeated test rows (both datasets) |
| `docs/METHODOLOGICAL_REVIEW.md` | v1.6: every reviewed issue, its verification against the code, verdict and correction |
| `docs/E14_sampling_corrections.md` | v1.6: the pooled-task sampling corrections (results pending until run) |
| **`docs/FINAL_RESULTS.md`** | **start here: final tables, QMeL-FT results and the list of supported and unsupported claims** |
| `docs/E15_low_fpr_security.md`, `docs/E16_temporal_robustness.md` | v1.6 E15 and E16 (E15: methods and results; E16: design only, not run) |
| `docs/posthoc_v15_results.md` | post-hoc analyses: within-task geometry, task-level statistics, interactions, E12, low FPR |
| `docs/lesson_01_states_fidelity_qmel.md` | background in plain words |
| `docs/paper/draft_CIC.md` | paper draft (CIC part) |

Results go to `results/<experiment>/`: `metrics.csv` (one row per job × model), `geometry.csv`, `lambda.json`, and per
job the features used and timings (`jobs/`), the trained encodings (`params/`) and the test scores (`scores/`).
