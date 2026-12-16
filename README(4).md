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
| `experiments/run.py` | runs a config (parallel, resumable) |
| `experiments/configs/` | one JSON file per experiment |
| `analysis/summarise.py` | tables and pre-specified tests of one experiment |
| `analysis/sweep.py` | curves and E1's conclusions across qubits or training sizes |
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
```

Results go to `results/<experiment>/`: `metrics.csv` (one row per job × model), `geometry.csv`, `lambda.json`, and per
job the features used and timings (`jobs/`), the trained encodings (`params/`) and the test scores (`scores/`).
