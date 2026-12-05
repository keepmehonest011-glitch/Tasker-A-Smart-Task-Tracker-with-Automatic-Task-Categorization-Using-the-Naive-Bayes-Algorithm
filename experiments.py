"""TaskWise experiments: held-out metrics, training-size comparison, runtime, memory, graphs.

Usage:  python experiments.py [--sizes 50 100 150] [--repeats 30] [--draws 10]
                              [--predict-calls 200] [--rss-runs 5]
All outputs are written to the results/ folder. Nothing here is invented: every
number comes from running the code on data/tasks.csv on this computer.
"""
import argparse
from importlib import metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import sklearn
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split

from naive_bayes_scratch import SimpleMultinomialNB
from taskwise_common import CATEGORIES, build_pipeline, load_dataset, split_dataset

OUT = Path("results")


def stratified_subset(X, y, n, seed):
    """Stratified random subset of the training data (the test set is never touched)."""
    if n >= len(X):
        return X, y
    Xs, _, ys, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=seed)
    return Xs, ys


def scores(y_true, y_pred):
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=CATEGORIES, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred),
            "macro_precision": p, "macro_recall": r, "macro_f1": f1}


def describe(values):
    return {"mean": statistics.fmean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "median": statistics.median(values), "min": min(values), "max": max(values),
            "n": len(values)}


# ---------------------------------------------------------------- memory worker
def rss_worker(size):
    """Run in a fresh process: report the RSS increase while fitting one model."""
    X_train, _, y_train, _ = split_dataset(load_dataset())
    Xs, ys = stratified_subset(X_train, y_train, size, seed=0)
    proc = psutil.Process()
    baseline = proc.memory_info().rss
    state = {"peak": baseline}
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            state["peak"] = max(state["peak"], proc.memory_info().rss)
            time.sleep(0.001)

    thread = threading.Thread(target=sampler)
    thread.start()
    build_pipeline().fit(Xs, ys)
    state["peak"] = max(state["peak"], proc.memory_info().rss)
    stop.set()
    thread.join()
    print(json.dumps({"baseline_mb": baseline / 2**20,
                      "delta_mb": (state["peak"] - baseline) / 2**20}))


def measure_rss(size, runs):
    deltas = []
    for _ in range(runs):
        done = subprocess.run([sys.executable, __file__, "--rss-worker", str(size)],
                              capture_output=True, text=True, check=True)
        deltas.append(json.loads(done.stdout.strip().splitlines()[-1])["delta_mb"])
    return deltas


# ---------------------------------------------------------------- measurements
def time_training(Xs, ys, repeats):
    build_pipeline().fit(Xs, ys)                       # warm-up (not counted)
    times = []
    for _ in range(repeats):
        model = build_pipeline()
        start = time.perf_counter()
        model.fit(Xs, ys)
        times.append((time.perf_counter() - start) * 1000)      # ms
    return times


def time_prediction(model, texts, calls):
    model.predict([texts[0]])                          # warm-up
    times = []
    for i in range(calls):
        start = time.perf_counter()
        model.predict([texts[i % len(texts)]])
        times.append((time.perf_counter() - start) * 1000)      # ms per single task
    return times


def traced_peak_kib(Xs, ys, runs=5):
    peaks = []
    for _ in range(runs):
        model = build_pipeline()
        tracemalloc.start()
        model.fit(Xs, ys)
        peaks.append(tracemalloc.get_traced_memory()[1] / 1024)
        tracemalloc.stop()
    return statistics.median(peaks)


def saved_size_kib(model):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "m.joblib"
        joblib.dump(model, path)
        return os.path.getsize(path) / 1024


def environment():
    info = {"python": platform.python_version(), "platform": platform.platform(),
            "processor": platform.processor(), "logical_cpus": os.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "scikit-learn": sklearn.__version__, "numpy": np.__version__,
            "pandas": pd.__version__, "psutil": psutil.__version__}
    for package in ("flask", "joblib", "scipy"):
        try:
            info[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return info


# ---------------------------------------------------------------- plotting
def line_plot(ax, x, y, err=None, label=None, marker="o"):
    ax.errorbar(x, y, yerr=err, marker=marker, capsize=3, label=label)
    ax.set_xticks(x)
    ax.grid(alpha=0.3)


def make_graphs(curve, cm):
    x = curve["size"].tolist()

    fig, ax = plt.subplots(figsize=(6, 4))
    line_plot(ax, x, curve["accuracy_mean"], curve["accuracy_std"], "Accuracy")
    line_plot(ax, x, curve["macro_f1_mean"], curve["macro_f1_std"], "Macro F1", "s")
    ax.set_xlabel("Training examples"); ax.set_ylabel("Score on held-out test set")
    ax.set_ylim(0, 1.05); ax.legend(); ax.set_title("Performance vs. training size")
    fig.tight_layout(); fig.savefig(OUT / "accuracy_vs_size.png", dpi=200); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    line_plot(axes[0], x, curve["train_ms_mean"], curve["train_ms_std"])
    axes[0].set_ylabel("Training time (ms)"); axes[0].set_title("Training time")
    line_plot(axes[1], x, curve["predict_ms_mean"], curve["predict_ms_std"], marker="s")
    axes[1].set_ylabel("Prediction time per task (ms)"); axes[1].set_title("Prediction time")
    for ax in axes:
        ax.set_xlabel("Training examples")
    fig.tight_layout(); fig.savefig(OUT / "runtime_vs_size.png", dpi=200); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    line_plot(axes[0], x, curve["tracemalloc_peak_kib"])
    axes[0].set_ylabel("Peak Python allocations (KiB)"); axes[0].set_title("tracemalloc peak")
    line_plot(axes[1], x, curve["rss_delta_mb_mean"], curve["rss_delta_mb_std"], marker="s")
    axes[1].set_ylabel("Process RSS increase (MiB)"); axes[1].set_title("psutil RSS increase")
    line_plot(axes[2], x, curve["model_size_kib"], marker="^")
    axes[2].set_ylabel("Saved model size (KiB)"); axes[2].set_title("Joblib file size")
    for ax in axes:
        ax.set_xlabel("Training examples")
    fig.tight_layout(); fig.savefig(OUT / "memory_vs_size.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CATEGORIES)), CATEGORIES, rotation=20)
    ax.set_yticks(range(len(CATEGORIES)), CATEGORIES)
    ax.set_xlabel("Predicted category"); ax.set_ylabel("True category")
    for i in range(len(CATEGORIES)):
        for j in range(len(CATEGORIES)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout(); fig.savefig(OUT / "confusion_matrix.png", dpi=200); plt.close(fig)


# ---------------------------------------------------------------- main
def main(args):
    OUT.mkdir(exist_ok=True)
    df = load_dataset()
    X_train, X_test, y_train, y_test = split_dataset(df)
    X_test_list = X_test.tolist()
    print(f"Dataset: {len(df)} rows | train {len(X_train)} | test {len(X_test)}")

    # 1) Held-out evaluation of the full model
    full = build_pipeline().fit(X_train, y_train)
    pred = full.predict(X_test)
    metrics = scores(y_test, pred)
    cm = confusion_matrix(y_test, pred, labels=CATEGORIES)
    report = classification_report(y_test, pred, labels=CATEGORIES,
                                   output_dict=True, zero_division=0)
    pd.DataFrame(cm, index=CATEGORIES, columns=CATEGORIES).to_csv(OUT / "confusion_matrix.csv")

    # 2) Cross-check against the from-scratch reference implementation
    tokenize = CountVectorizer().build_analyzer()
    scratch = SimpleMultinomialNB().fit([tokenize(t) for t in X_train], y_train.tolist())
    scratch_pred = [scratch.predict_one(tokenize(t)) for t in X_test_list]
    agreement = float(np.mean(np.array(scratch_pred) == pred))

    # 3) Training-size comparison, runtime and memory (same held-out test set)
    sizes = sorted({s for s in args.sizes if s < len(X_train)} | {len(X_train)})
    rows = []
    for size in sizes:
        draws = 1 if size >= len(X_train) else args.draws
        accs, f1s = [], []
        for seed in range(draws):
            Xs, ys = stratified_subset(X_train, y_train, size, seed)
            s = scores(y_test, build_pipeline().fit(Xs, ys).predict(X_test))
            accs.append(s["accuracy"]); f1s.append(s["macro_f1"])
        Xs, ys = stratified_subset(X_train, y_train, size, 0)
        model = build_pipeline().fit(Xs, ys)
        train_t = describe(time_training(Xs, ys, args.repeats))
        pred_t = describe(time_prediction(model, X_test_list, args.predict_calls))
        rss = describe(measure_rss(size, args.rss_runs))
        rows.append({
            "size": size, "draws": draws,
            "accuracy_mean": statistics.fmean(accs),
            "accuracy_std": statistics.stdev(accs) if len(accs) > 1 else 0.0,
            "macro_f1_mean": statistics.fmean(f1s),
            "macro_f1_std": statistics.stdev(f1s) if len(f1s) > 1 else 0.0,
            "train_ms_mean": train_t["mean"], "train_ms_std": train_t["std"],
            "train_ms_median": train_t["median"],
            "predict_ms_mean": pred_t["mean"], "predict_ms_std": pred_t["std"],
            "predict_ms_median": pred_t["median"],
            "tracemalloc_peak_kib": traced_peak_kib(Xs, ys),
            "rss_delta_mb_mean": rss["mean"], "rss_delta_mb_std": rss["std"],
            "model_size_kib": saved_size_kib(model),
            "vocabulary_size": len(model.named_steps["vectorizer"].vocabulary_),
        })
        print(f"  size {size:>4}: acc {rows[-1]['accuracy_mean']:.3f} | "
              f"train {rows[-1]['train_ms_mean']:.2f} ms | "
              f"predict {rows[-1]['predict_ms_mean']:.3f} ms")
    curve = pd.DataFrame(rows)
    curve.to_csv(OUT / "training_size_results.csv", index=False)

    # 4) Save everything
    result = {
        "dataset": {"rows": len(df), "train": len(X_train), "test": len(X_test),
                    "class_counts": df["category"].value_counts().to_dict(),
                    "test_class_counts": y_test.value_counts().to_dict()},
        "held_out_metrics": metrics,
        "per_class_report": {k: v for k, v in report.items() if k in CATEGORIES},
        "scratch_vs_sklearn_agreement": agreement,
        "settings": {"sizes": sizes, "repeats": args.repeats, "draws": args.draws,
                     "predict_calls": args.predict_calls, "rss_runs": args.rss_runs,
                     "random_state": 42, "alpha": 1.0},
        "environment": environment(),
    }
    (OUT / "results.json").write_text(json.dumps(result, indent=2))
    make_graphs(curve, cm)

    summary = [f"# TaskWise results\n", f"Rows {len(df)} | train {len(X_train)} | "
               f"test {len(X_test)}\n", "## Held-out metrics (full training set)\n",
               pd.DataFrame([metrics]).round(4).to_markdown(index=False)
               if _has_tabulate() else str(metrics), "\n## Training-size comparison\n",
               curve.round(4).to_markdown(index=False) if _has_tabulate() else
               curve.round(4).to_string(index=False),
               f"\nScratch vs scikit-learn prediction agreement: {agreement:.4f}\n"]
    (OUT / "summary.md").write_text("\n".join(summary))
    print("\nDone. See the results/ folder (CSV, JSON, PNG graphs, summary.md).")


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 150])
    parser.add_argument("--repeats", type=int, default=30, help="timing repetitions")
    parser.add_argument("--draws", type=int, default=10, help="random subsets per size")
    parser.add_argument("--predict-calls", type=int, default=200)
    parser.add_argument("--rss-runs", type=int, default=5, help="fresh processes per size")
    parser.add_argument("--rss-worker", type=int, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.rss_worker:
        rss_worker(options.rss_worker)
    else:
        main(options)
