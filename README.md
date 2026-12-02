# Constraint-Aware Machine Learning

Constraint-aware machine learning derives the learning algorithm from a
constrained optimisation problem. This repository contains experiments
spanning three learning paradigms — batch, continual and online — with ongoing
research into delayed and batched feedback constraints in online learning.

---

## Repository Structure

```
extreme-xp/
├── online-classification/    Online / batch / continual classification research
│   ├── algos.py              Learning algorithms (gradient & kernel-based)
│   ├── sim_experiments.py    Simulation experiment (11 synthetic datasets)
│   ├── online_experiments.py Online experiments (MNIST, Credit Fraud, Cybersec)
│   ├── batch_experiments.py  Batch paradigm experiments
│   ├── continual_experiments.py Continual paradigm experiments
│   ├── sig_tests.py          Significance tests over the result CSVs
│   ├── main.py               Experiment entry point
│   ├── example.ipynb
│   ├── requirements.txt
│   ├── dash/                 Flask-based interactive simulation dashboard
│   ├── data/                 Parquet datasets (not tracked; see "Data")
│   └── results/              Output CSVs and plots
│
├── online-regression/        Physics-informed kernel regression (PI-KRR / QKRR)
│   ├── algos.py              PI-KRR family (ridge/reweighted, phys/no-phys,
│   │                         direct/simulated solves), KRR/IKRR, PINN, HHL sim
│   ├── kernels.py            RFF, RBF and exact-ZZ kernels + derivative blocks
│   ├── pde.py                Manufactured PDE problems (Poisson-1D/2D/4D,
│   │                         advection-diffusion)
│   ├── experiments.py        PDE suite EXP 1-6, factorial comparisons, CSVs
│   ├── main.py               Entry point for the PDE suite
│   ├── make_figures.py       Paper figures from results/*.csv
│   ├── tune_qkrr.py          Coarse QKRR hyperparameter search
│   ├── tune_qkrr_fine.py     Fine QKRR hyperparameter search
│   ├── example.ipynb
│   ├── requirements.txt
│   ├── figures/              Generated figures
│   ├── data/                 NSL-KDD CSVs and tracked datasets
│   ├── exp/                  Real-world regression benchmarks (EXP-R1 / EXP-R2)
│   │   ├── algos.py          QKRR + quantum_kernel_sim + neural baselines
│   │   ├── experiments.py    Loaders (NSL-KDD, Household, Gaze, NO2, ISE)
│   │   │                     + exp_real_accuracy
│   │   ├── main.py           Real-world entry point
│   │   ├── run_kernels.py    KRR/IKRR (and coinciding PI rows) benchmarks
│   │   └── data/             Real-world datasets (Household download; see Data)
│   └── dash/                 Flask regression dashboard (local; commit it!)
│       ├── app.py            Paper-exact expR1 simulation engine
│       ├── generate_demo_video.py
│       ├── requirements.txt
│       └── templates/index.html
│
└── caml-initial-study/       Phase 1 "Initial Study" experiments (Deliverable 3.2)
```

## Data

- **Classification:** download the parquet files from
  [this Google Drive link](https://drive.google.com/file/d/1jixn6DH4HKCH4Yw_2wT5h-S-teBvJET-/view?usp=sharing)
  and place them in `online-classification/data/` (the directory is not
  tracked by git; create it locally).
- **Regression (real-world suite in `exp/`):**
  - NSL-KDD CSVs are included in `online-regression/data/` — copy them into
    `online-regression/exp/data/` to run `exp/main.py` (the dashboard reads
    either location).
  - Household Power Consumption (`household_power_consumption.txt`, ~127 MB):
    download from the
    [UCI ML Repository](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)
    and place it in `online-regression/exp/data/` (auto-downloaded on first
    use otherwise).
  - Gaze (`gaze_train/valid.inputs`, `gaze_train/valid.targets`), NO2
    (`NO2.dat`) and ISE (`ISE.rda`; requires `pip install pyreadr`) are
    tracked files — copy them from `data/` into `exp/data/`.

## Research Experiments

### Classification — `online-classification/`

Experiments across the three learning paradigms on MNIST, Kaggle Credit
Fraud, Cybersecurity and 11 synthetic datasets.

```bash
cd online-classification
python main.py --experiment all          # or: python main.py
python main.py --experiment simulation   # 11 synthetic datasets
python main.py --experiment online       # MNIST / Credit Fraud / Cybersecurity
python main.py --experiment batch        # batch paradigm
python main.py --experiment continual    # continual paradigm
python sig_tests.py                      # significance tests over results/
```

### Regression — `online-regression/` (PDE experiments EXP 1-6)

Factorial comparisons separating iterative reweighting, physics constraints,
and simulated solver/noise on four manufactured PDEs; spectra, batching and
cost-model studies. Runs save checkpoints after every completed problem/seed
and resume automatically after interruption.

```bash
cd online-regression
python main.py                                  # EXP 1 + EXP 2 (full suite)
python main.py --experiment exp1 --no-resume    # start EXP 1 afresh
python main.py --experiment exp2 --problem advecdiff1d
python main.py --experiment all --quick         # smoke test -> results_quick/
python make_figures.py                          # paper figures -> figures/
```

### Real-world regression benchmarks — `online-regression/exp/` (EXP-R1/R2)

Five datasets with no governing equation (Household Power, NSL-KDD, Gaze,
NO2, ISE): the quantum-kernel configuration versus six neural baselines, plus
the kernel-ridge family on identical splits.

```bash
cd online-regression/exp
python main.py                          # EXP-R1 on all five datasets
python main.py --dataset nslkdd         # a single dataset
python run_kernels.py                   # EXP-R2: KRR/IKRR (+ coinciding PI rows)
```

`main.py` accepts `--dataset {household,nslkdd,gaze,no2,ise,all}`,
`--max-samples` (default 1000, the paper setting), `--n-epochs` (default 100),
`--seed` (default 42), and `--results-dir`. Results are written to
`exp/results/` by default (`expR1_accuracy_<dataset>.csv`,
`expR2_kernels_<dataset>.csv`).

---

## Interactive Dashboards

### Classification — `online-classification/dash/`

```bash
cd online-classification/dash
python app.py
```

Then open http://127.0.0.1:5000 in a browser.

### Regression — `online-regression/dash/`


A live online-regression simulation that replicates the paper's expR1 NSL-KDD
experiment **exactly**: `log1p(src_bytes)` regression on the first 1,000 rows
of KDDTrain+ (24 numeric features, StandardScaler + PCA-3), random 80/20
split (seed 42), and the paper's `QKRR` from `exp/algos.py` with the
paper-tuned hyperparameters (n_qubits=10, length_scale=5.0, beta=0.07,
lambda_reg=1e-4, pde_weight=0.0, HHL eps=0.01). The dashboard streams the 200
held-out rows with frozen weights, reporting live RMSE / R^2, system logs,
anomaly forecasts with feature drivers, and final metrics that reproduce the
paper table (verified: QKRR RMSE 0.4420771289, R^2 0.8134990623).

```bash
cd online-regression/dash
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000 in a browser and press Start.

Optional narrated demo video (separate recording dependencies only):

```bash
pip install moviepy gtts pillow playwright
playwright install chromium
python generate_demo_video.py
```

---

## Initial Study

The `caml-initial-study/` directory preserves the foundational codebase for
Deliverable 3.2 (D3.2). This study established the experimental groundwork.

---

## Prerequisites

- Python 3.8+
- Classification:
  `pip install -r online-classification/requirements.txt`
  (numpy, pandas, scikit-learn, numba, scipy, matplotlib, flask, pyarrow)
- Regression: `pip install -r online-regression/requirements.txt` plus, for
  the real-world suite and dashboard, `scikit-learn` and `torch`
  (`pyreadr` only for the ISE dataset)
- Dashboard demo video (optional): `moviepy gtts pillow playwright`

## Related Working Papers

* **Jamil, W.** and Bouchachia, A. Online Gradient-based Classification. *In progress.*
* **Jamil, W.** and Bouchachia, A. Physics Informed Regularised Regression. *In progress.*