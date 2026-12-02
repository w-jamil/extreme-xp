# =============================================================================
# IMPORTS AND SETUP
# =============================================================================
from flask import Flask, render_template, jsonify, request
import pandas as pd
import numpy as np
from collections import deque
import threading
import time
import logging
import uuid
import os

logging.basicConfig(level=logging.INFO)

# The real-world suite has its own exp/algos.py (the QKRR class); it must
# shadow the PDE algos.py one level up. Force exp/ to the FRONT of sys.path
# (the script directory of `python app.py` would otherwise precede it).
import sys
_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_EXP_DIR = os.path.join(_PARENT_DIR, "exp")
sys.path = [p for p in sys.path if p not in (_EXP_DIR, _PARENT_DIR) and
            os.path.abspath(p or os.curdir) not in (_EXP_DIR, _PARENT_DIR)]
sys.path.insert(0, _PARENT_DIR)
sys.path.insert(0, _EXP_DIR)

from algos import QKRR, quantum_kernel_sim   # paper: exp/algos.py (QKRR)
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score

# The paper's expR1 protocol uses ONLY the train file: the first
# PAPER_MAX_SAMPLES rows of KDDTrain+ are split randomly into train/test.
TRAIN_FILE = "nslkdd_train.csv"

# The exp suite reads from exp/data/; fall back to ../data for older layouts.
_EXP_DATA_DIRECTORY = os.path.join(_EXP_DIR, "data")
_LEGACY_DATA_DIRECTORY = os.path.join(os.path.dirname(__file__), '..', 'data')
DATA_DIRECTORY = (_EXP_DATA_DIRECTORY
                  if os.path.exists(os.path.join(_EXP_DATA_DIRECTORY, TRAIN_FILE))
                  else _LEGACY_DATA_DIRECTORY)

# Streaming pace: rows processed per simulation tick and seconds between ticks.
ROWS_PER_TICK = 10
TICK_SECONDS = 0.6

# --- expR1 protocol constants (experiments.py / _qkrr_for_dataset) -----------
PAPER_MAX_SAMPLES = 1000      # first 1000 rows of KDDTrain+
PAPER_TRAIN_FRACTION = 0.8    # random 80/20 split (seed 42)
PAPER_SEED = 42
PCA_COMPONENTS = 3            # pca_components=3 in the loader
# Paper numeric_cols (minus the src_bytes target) as column indices in the
# headerless KDDTrain+ file.
FEATURE_COLUMN_INDICES = [0, 5, 7, 8, 9, 10, 12, 15, 16, 17, 18,
                          22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34]
SRC_BYTES_COLUMN_INDEX = 4    # target: log1p(src_bytes), z-scored

# Paper-tuned QKRR hyperparameters for nslkdd (_qkrr_for_dataset).
QKRR_KWARGS = dict(n_qubits=10, length_scale=5.0, beta=0.07, lambda_reg=1e-4,
                   pde_weight=0.0, hhl_eps=0.01, track_complexity=False)

# The paper's published expR1 reference values (shown for comparison).
PAPER_REFERENCE_RMSE = 0.4420771289722868
PAPER_REFERENCE_R2 = 0.8134990622839422

METHOD_NOTE = ('Paper expR1 protocol: log1p(src_bytes) regression on the first '
               '1,000 rows of KDDTrain+ (24 numeric features, StandardScaler '
               '+ PCA-3), random 80/20 split (seed 42), QKRR n_qubits=10, '
               'ls=5, beta=0.07, lambda=1e-4, HHL eps=0.01')


def read_csv_flexible(path, dataset_label):
    """Read the headerless KDDTrain+ CSV (43 columns)."""
    frame = pd.read_csv(path, header=None)
    frame.columns = ([f"feature_{index}"
                      for index in range(frame.shape[1] - 1)] + ["label"])
    logging.info(f"{dataset_label}: assigned generic column names (headerless).")
    return frame.dropna().reset_index(drop=True)


def find_dataset_file():
    """Return the train path if the pinned CSV file exists."""
    train_path = os.path.join(DATA_DIRECTORY, TRAIN_FILE)
    return train_path if os.path.exists(train_path) else None


# =============================================================================
# DATA PREPARATION (paper expR1 protocol)
# =============================================================================
def prepare_nslkdd_data():
    """Replicate the paper's expR1 data pipeline exactly (experiments.py).

    1. Read the train CSV, keep the first PAPER_MAX_SAMPLES rows.
    2. Features: the paper's 24 numeric columns (categoricals excluded);
       StandardScaler and PCA(n_components=3) are fit on the full 1000 rows,
       exactly as in the paper (which fits before splitting).
    3. Target: log1p(src_bytes), z-scored with the full-1000 mean/std.
    4. Random 80/20 split via np.random.RandomState(42), as in the paper.

    Returns
    -------
    X_train, y_train : np.ndarray — 800 rows
    X_test, y_test   : np.ndarray — 200 rows (the forecast stream)
    feature_names    : list[str] — ['pc1', 'pc2', 'pc3']
    clip_lo, clip_hi : float — observed raw-target range in z-units
    """
    train_path = find_dataset_file()
    if train_path is None:
        raise FileNotFoundError(f"{TRAIN_FILE} must exist in {DATA_DIRECTORY}")
    frame = read_csv_flexible(train_path, TRAIN_FILE).iloc[:PAPER_MAX_SAMPLES]

    source_names = [f"feature_{index}" for index in FEATURE_COLUMN_INDICES]
    X = frame[source_names].to_numpy(dtype=np.float64)
    raw_target = np.log1p(
        frame[f"feature_{SRC_BYTES_COLUMN_INDEX}"].to_numpy(dtype=np.float64))

    # Paper protocol: scaler/PCA fit on the full 1000 rows before the split.
    X = StandardScaler().fit_transform(X)
    X = PCA(n_components=PCA_COMPONENTS).fit_transform(X)
    target_mean = float(np.mean(raw_target))
    target_std = float(np.std(raw_target)) or 1.0
    y = (raw_target - target_mean) / target_std

    split_rng = np.random.RandomState(PAPER_SEED)
    permutation = split_rng.permutation(len(X))
    X = X[permutation]
    y = y[permutation]
    n_train = int(PAPER_TRAIN_FRACTION * len(X))
    X_train, y_train = X[:n_train], y[:n_train]
    X_test, y_test = X[n_train:], y[n_train:]

    feature_names = [f"pc{index + 1}" for index in range(PCA_COMPONENTS)]
    clip_lo = (float(raw_target.min()) - target_mean) / target_std
    clip_hi = (float(raw_target.max()) - target_mean) / target_std
    return X_train, y_train, X_test, y_test, feature_names, clip_lo, clip_hi


# =============================================================================
# PAPER MODEL
# =============================================================================
def fit_paper_model(X_train, y_train):
    """Fit the paper's QKRR exactly (algos.py). np.random.seed(42) reproduces
    the HHL simulator noise deterministically (paper's ensure_reproducibility).
    """
    np.random.seed(PAPER_SEED)
    model = QKRR(**QKRR_KWARGS)
    model.fit(X_train, y_train, X_train, np.zeros(len(y_train)))
    return model


def paper_final_metrics(model, X_test, y_test):
    """Final metrics from RAW forecasts over the whole test stream: RMSE and
    sklearn r2_score -- the exact expR1 convention."""
    X_test = np.asarray(X_test, dtype=np.float64)
    y_test = np.asarray(y_test, dtype=np.float64)
    raw_predictions = np.asarray(model.predict(X_test)).ravel()
    residuals = y_test - raw_predictions
    sum_squared_errors = float(np.sum(residuals ** 2))
    rmse = float(np.sqrt(sum_squared_errors / len(y_test)))
    return rmse, float(r2_score(y_test, raw_predictions))


def kernel_feature_contributions(model, x_row, feature_names, top_k=3):
    """Explain one forecast through the QKRR kernel expansion f(x) = sum_i
    alpha_i k(x, z_i) with the paper's quantum kernel: support vector i
    influences f(x) through |alpha_i| * k(x, z_i); weight each support
    vector's influence by its squared per-feature distance to x and
    aggregate. Returns the top_k features with percentage shares."""
    if getattr(model, "alpha", None) is None or len(model.alpha) == 0:
        return []
    x_row = np.asarray(x_row, np.float64).ravel()
    Z = np.asarray(model.Z, np.float64)
    kernel_row = quantum_kernel_sim(
        x_row.reshape(1, -1), Z, model.n_qubits, model.length_scale,
        model.beta, model.seed)[0].ravel()
    influences = np.abs(model.alpha) * kernel_row
    diff = x_row[None, :] - Z
    per_feature_sensitivity = (influences[:, None] * diff ** 2).sum(axis=0)
    total = float(per_feature_sensitivity.sum())
    if total <= 0:
        return []
    percentages = per_feature_sensitivity / total * 100.0
    top_indices = np.argsort(percentages)[::-1][:top_k]
    return [
        {"feature": feature_names[index],
         "percentage": float(percentages[index])}
        for index in top_indices
    ]


# =============================================================================
# SIMULATION STATE MANAGEMENT
# =============================================================================
class Simulation:
    """Holds all state of one live forecast run over the test stream."""

    def __init__(self, model, X_test, y_test, feature_names, clip_lo, clip_hi,
                 train_rmse=None, train_r2=None):
        self.train_rmse = train_rmse
        self.train_r2 = train_r2
        self.model = model
        self.X_data = np.asarray(X_test, dtype=np.float64)
        self.y_data = np.asarray(y_test, dtype=np.float64)
        self.feature_names = feature_names
        self.clip_lo = float(clip_lo)
        self.clip_hi = float(clip_hi)
        self.status = "running"
        self.logs = []
        self.alerts = []
        self.current_index = 0
        self.is_paused = False
        self.lock = threading.Lock()

        self.num_observations = 0
        self.sum_squared_errors = 0.0
        self.running_target_mean = 0.0
        self.sum_squared_total = 0.0
        self.recent_pairs = deque(maxlen=120)

        self.final_rmse_paper = None
        self.final_r2_paper = None

        self.add_log(f"QKRR (paper algos.py) fitted on {len(model.Z)} train "
                     f"rows: n_qubits={model.n_qubits}, "
                     f"length_scale={model.length_scale}, beta={model.beta}, "
                     f"lambda_reg={model.lambda_reg}, hhl_eps={model.hhl.eps}")
        if train_rmse is not None:
            self.add_log(f"In-sample train metrics: RMSE={train_rmse:.10f}, "
                         f"R2={train_r2:.10f} (the 800 fitted rows)")
        self.add_log("Forecasting the 200-row random-split test stream with "
                     "frozen trained weights (no online updates)")
        self.add_log(f"Forecasts clipped to [{self.clip_lo:.3f}, "
                     f"{self.clip_hi:.3f}] (observed log1p(src_bytes) range "
                     f"in z-units)")

    def add_log(self, message):
        with self.lock:
            self.logs.append(f"[{time.strftime('%H:%M:%S')}] {message}")

    def pause(self):
        self.is_paused = True

    def resume(self):
        self.is_paused = False

    def record_observation(self, actual, predicted):
        error = actual - predicted
        self.num_observations += 1
        self.sum_squared_errors += error ** 2
        delta = actual - self.running_target_mean
        self.running_target_mean += delta / self.num_observations
        self.sum_squared_total += delta * (actual - self.running_target_mean)

    def current_rmse(self):
        if self.num_observations == 0:
            return 0.0
        return float(np.sqrt(self.sum_squared_errors / self.num_observations))

    def current_r2(self):
        if self.num_observations == 0 or self.sum_squared_total <= 0:
            return 0.0
        return float(1.0 - self.sum_squared_errors / self.sum_squared_total)

    def get_state(self):
        with self.lock:
            progress = (self.current_index / len(self.X_data)
                        if len(self.X_data) > 0 else 1.0)
            return {
                "status": self.status,
                "progress": progress,
                "logs": list(self.logs),
                "alerts": list(self.alerts),
                "rmse": self.current_rmse(),
                "r2": self.current_r2(),
                "instances_processed": int(self.num_observations),
                "support_vectors": int(len(self.model.Z)),
                "recent_pairs": list(self.recent_pairs),
                "is_paused": self.is_paused,
                "final_rmse_paper": self.final_rmse_paper,
                "final_r2_paper": self.final_r2_paper,
                "train_rmse": self.train_rmse,
                "train_r2": self.train_r2,
                "paper_reference_rmse": PAPER_REFERENCE_RMSE,
                "paper_reference_r2": PAPER_REFERENCE_R2,
            }


# =============================================================================
# GLOBAL STATE AND LIVE STREAM SIMULATOR
# =============================================================================
simulations = {}
simulations_lock = threading.Lock()


def run_live_forecast(simulation_id):
    """Background worker: stream the 200 test rows through the frozen QKRR
    weights (the simulation keeps advancing while paused, but no forecast is
    applied, mirroring the classification dashboard's pause semantics).
    """
    with simulations_lock:
        sim = simulations[simulation_id]

    sim.add_log("Starting forecast on the test stream ...")
    total_rows = len(sim.X_data)

    while sim.current_index < total_rows:
        with sim.lock:
            if sim.status != "running":
                break

        start_index = sim.current_index
        end_index = min(start_index + ROWS_PER_TICK, total_rows)
        X_chunk = sim.X_data[start_index:end_index]
        y_chunk = sim.y_data[start_index:end_index]
        sim.current_index = end_index

        if sim.is_paused:
            sim.logs.append(f"[{time.strftime('%H:%M:%S')}] PAUSED - rows "
                            f"{start_index + 1}-{end_index} received, no forecast applied")
            time.sleep(TICK_SECONDS)
            continue

        predictions = sim.model.predict(X_chunk)
        rmse_before_tick = sim.current_rmse()

        for row_index in range(len(X_chunk)):
            x_row = X_chunk[row_index]
            actual = float(y_chunk[row_index])
            predicted = float(np.clip(predictions[row_index],
                                      sim.clip_lo, sim.clip_hi))
            error = actual - predicted

            sim.record_observation(actual, predicted)
            sim.recent_pairs.append({"actual": actual, "predicted": predicted})

            # Anomaly forecast: error unusually large relative to the model's
            # own running error level (relative thresholds, z-scale target).
            if sim.num_observations >= 30 and rmse_before_tick > 0:
                absolute_error = abs(error)
                if absolute_error > 1.75 * rmse_before_tick:
                    severity = "severe"
                elif absolute_error > 1.25 * rmse_before_tick:
                    severity = "moderate"
                else:
                    severity = None

                if severity is not None:
                    top_features = kernel_feature_contributions(
                        sim.model, x_row, sim.feature_names)
                    alert = {
                        "id": str(uuid.uuid4()),
                        "timestamp": time.strftime('%H:%M:%S'),
                        "forecast": round(predicted, 4),
                        "severity": severity,
                        "actual": round(actual, 4),
                        "error": round(error, 4),
                        "top_features": top_features,
                    }
                    sim.alerts.insert(0, alert)
                    if len(sim.alerts) > 50:
                        del sim.alerts[50:]
                    feature_text = ", ".join(
                        f"{item['feature']} ({item['percentage']:.1f}%)"
                        for item in top_features)
                    sim.logs.append(
                        f"[{time.strftime('%H:%M:%S')}] ANOMALY FORECAST: "
                        f"{severity.upper()} | forecast={predicted:.3f} "
                        f"actual={actual:.3f} err={error:.3f}. "
                        f"Drivers: {feature_text}")

        sim.logs.append(
            f"[{time.strftime('%H:%M:%S')}] PROCESSED rows {start_index + 1}-{end_index} | "
            f"RMSE={sim.current_rmse():.4f} R2={sim.current_r2():.4f}")
        time.sleep(TICK_SECONDS)

    with sim.lock:
        paper_rmse, paper_r2 = paper_final_metrics(
            sim.model, sim.X_data, sim.y_data)
        sim.final_rmse_paper = paper_rmse
        sim.final_r2_paper = paper_r2
        sim.add_log(f"Final metrics over {len(sim.y_data)} test rows: "
                    f"RMSE={paper_rmse:.10f}, R2={paper_r2:.10f} "
                    f"(raw forecasts, r2_score)")
        sim.add_log(f"Paper expR1 QKRR reference: RMSE={PAPER_REFERENCE_RMSE:.10f}, "
                    f"R2={PAPER_REFERENCE_R2:.10f}")
        sim.status = "complete"
        sim.add_log(f"Simulation finished. Live cumulative RMSE="
                    f"{sim.current_rmse():.4f}, R2={sim.current_r2():.4f}")

    def cleanup_simulation():
        time.sleep(30)
        with simulations_lock:
            if simulation_id in simulations:
                stale_sim = simulations[simulation_id]
                if stale_sim.status in ["complete", "stopped"]:
                    del simulations[simulation_id]
                    logging.info(f"Cleaned up simulation {simulation_id}")

    cleanup_thread = threading.Thread(target=cleanup_simulation)
    cleanup_thread.daemon = True
    cleanup_thread.start()


# =============================================================================
# FLASK APPLICATION ROUTES
# =============================================================================
app = Flask(__name__)


@app.route('/')
def index():
    return render_template('index.html', physics_note=METHOD_NOTE)


@app.route('/start-simulation', methods=['POST'])
def start_simulation():
    if find_dataset_file() is None:
        return jsonify({"status": "error",
                        "message": f"{TRAIN_FILE} not found in ../data."}), 400

    try:
        (X_train, y_train, X_test, y_test, feature_names,
         clip_lo, clip_hi) = prepare_nslkdd_data()
        model = fit_paper_model(X_train, y_train)
        train_rmse, train_r2 = paper_final_metrics(model, X_train, y_train)
    except Exception as error:
        logging.error(f"Failed to prepare data: {error}")
        return jsonify({"status": "error",
                        "message": f"Failed to prepare data: {error}"}), 400

    simulation_id = str(uuid.uuid4())
    sim_instance = Simulation(model, X_test, y_test, feature_names,
                              clip_lo, clip_hi, train_rmse, train_r2)
    with simulations_lock:
        simulations[simulation_id] = sim_instance

    thread = threading.Thread(target=run_live_forecast,
                              args=(simulation_id,))
    thread.start()
    return jsonify({"status": "success", "simulation_id": simulation_id})


@app.route('/stop-simulation', methods=['POST'])
def stop_simulation():
    data = request.get_json()
    simulation_id = data.get('simulation_id')
    with simulations_lock:
        if simulation_id in simulations:
            sim_instance = simulations[simulation_id]
            with sim_instance.lock:
                if sim_instance.status == "running":
                    sim_instance.status = "stopped"
                    sim_instance.logs.append(
                        f"[{time.strftime('%H:%M:%S')}] Simulation stopped by user.")
    return jsonify({"status": "success"})


@app.route('/pause-simulation', methods=['POST'])
def pause_simulation():
    data = request.get_json()
    simulation_id = data.get('simulation_id')
    with simulations_lock:
        sim_instance = simulations.get(simulation_id)
    if sim_instance is None:
        return jsonify({"status": "error",
                        "message": "Simulation not found"}), 404
    if sim_instance.is_paused:
        sim_instance.resume()
    else:
        sim_instance.pause()
    return jsonify({"status": "success",
                    "is_paused": sim_instance.is_paused,
                    "message": "paused" if sim_instance.is_paused else "resumed"})


@app.route('/simulation-status')
def simulation_status():
    simulation_id = request.args.get('id')
    with simulations_lock:
        if simulation_id in simulations:
            return jsonify(simulations[simulation_id].get_state())

    logging.warning(f"Simulation {simulation_id} not found - "
                    "returning completed status")
    return jsonify({
        "status": "complete",
        "message": "Simulation not found - likely completed or stopped",
        "progress": 1.0, "logs": [], "alerts": [],
        "rmse": 0.0, "r2": 0.0, "instances_processed": 0,
        "support_vectors": 0, "recent_pairs": [], "is_paused": False,
    })


@app.route('/debug-simulations')
def debug_simulations():
    """Debug endpoint listing all active simulations and their states."""
    with simulations_lock:
        return jsonify({
            "active_simulations": len(simulations),
            "simulation_ids": list(simulations.keys()),
            "simulation_states": {
                sim_id: {
                    "status": sim.status,
                    "is_paused": sim.is_paused,
                    "current_index": sim.current_index,
                    "total_rows": len(sim.X_data),
                }
                for sim_id, sim in simulations.items()
            }
        })


# =============================================================================
# SCRIPT ENTRY POINT
# =============================================================================
if __name__ == '__main__':
    if find_dataset_file() is None:
        logging.warning(f"Expected {TRAIN_FILE} in '{DATA_DIRECTORY}'. "
                        f"Place the file there and refresh the page.")
    app.run(debug=True)
