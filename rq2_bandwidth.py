"""RQ2 (cross-environment generalization) and Bandwidth analysis.

Reproduces the notebook's RQ2 + Bandwidth sections as a plain script on top of
``src/`` modules. Expects the data-loading pipeline to have produced
``data/processed/<dataset>/packets.csv`` for Qom, Tehran_1 and Iraq:

    python main.py +selected_datasets='[Qom, Tehran_1, Iraq]' \
        +applications='[Duolingo, Google Drive, LinkedIn]'

Usage:

    python rq2_bandwidth.py [--processed-dir data/processed] [--source Qom]

Runs:

  1. 1D-CNN trained on Qom only, evaluated on Qom-test / Tehran_1 / Iraq.
  2. FOAP (stage-1 RF + bilevel + filtering) on the same flows and split.
  3. Bandwidth breakdown of the Qom-trained models by session download speed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: save figures, never block on a GUI

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier

from evaluation.bandwidth import link_speeds, metrics_by_group, speed_brackets
from evaluation.metrics import evaluate_metrics
from models.cnn import predict, train_cnn
from models.foap import FOAP, flow_feature_matrix
from preprocessing.flows import build_flows, flow_sequences
from preprocessing.split import chronological_pcap_split

APPS = ["Duolingo", "Google Drive", "LinkedIn"]
DATASETS = ["Qom", "Tehran_1", "Iraq"]
SEQ_LEN, MIN_PKTS = 32, 4


def load_packets(processed_dir: Path) -> pd.DataFrame:
    """Load the three datasets' packets.csv, keeping only the target apps."""
    frames = []
    for name in DATASETS:
        csv = processed_dir / name / "packets.csv"
        if not csv.exists():
            raise FileNotFoundError(
                f"Missing {csv}; run `python main.py` to load {name} first"
            )
        df = pd.read_csv(csv)
        frames.append(df[df["application"].isin(APPS)].copy())
    packets = pd.concat(frames, ignore_index=True)
    # Capture session = (dataset, capture_timestamp); every app in a session shares it.
    packets["session"] = (
        packets["dataset_name"].astype(str)
        + "|"
        + packets["capture_timestamp"].astype(int).astype(str)
    )
    return packets


def rq2_split(flows: pd.DataFrame, source: str) -> np.ndarray:
    """Chronological pcap split for ``source``; other datasets become 'target' (test-only)."""
    is_source = (flows["dataset_name"] == source).to_numpy()
    return (
        chronological_pcap_split(flows[is_source])
        .reindex(flows.index)
        .fillna("target")
        .to_numpy()
    )


def run_rq2(packets: pd.DataFrame, source: str) -> dict:
    pkt, flows = build_flows(packets, min_pkts=MIN_PKTS)
    X = flow_sequences(pkt, flows.index, seq_len=SEQ_LEN)
    y, class_names = pd.factorize(flows["application"], sort=True)
    class_names = list(class_names)

    split = rq2_split(flows, source)
    dataset = flows["dataset_name"].to_numpy()
    eval_sets = {
        "Qom test (same env)": split == "test",
        "2.1 Tehran 1": dataset == "Tehran_1",
        "2.2 Iraq": dataset == "Iraq",
        "2.3 Tehran 1 + Iraq": np.isin(dataset, ["Tehran_1", "Iraq"]),
    }

    train, val = split == "train", split == "val"
    cnn, history = train_cnn(X[train], y[train], X[val], y[val], class_names, seed=42)
    best = max(history, key=lambda h: h["val_f1_macro"])
    print(f"Best Qom val macro-F1 {best['val_f1_macro']:.3f} at epoch {best['epoch']}")

    majority = np.bincount(y[train], minlength=len(class_names)).argmax()
    cnn_metrics, rows = {}, {}
    for name, mask in eval_sets.items():
        m = evaluate_metrics(
            y_true=y[mask], y_pred=predict(cnn, X[mask]), class_names=class_names
        )
        maj = evaluate_metrics(
            y_true=y[mask],
            y_pred=np.full(mask.sum(), majority),
            class_names=class_names,
        )
        cnn_metrics[name] = m
        rows[name] = {
            "flows": int(mask.sum()),
            "accuracy": m["accuracy"],
            "f1_macro": m["f1_macro"],
            f"majority({class_names[majority]}) f1_macro": maj["f1_macro"],
        }
    summary = pd.DataFrame.from_dict(rows, orient="index")
    summary["f1_macro change vs Qom test"] = (
        summary["f1_macro"] - summary.loc["Qom test (same env)", "f1_macro"]
    )
    print("\n1D-CNN trained on Qom:")
    print(summary.round(3).to_string())
    print("Per-app F1:")
    print(
        pd.DataFrame({name: m["per_class"]["f1"] for name, m in cnn_metrics.items()})
        .round(3)
        .to_string()
    )

    # FOAP on the same flows and split.
    F = flow_feature_matrix(pkt).loc[flows.index].to_numpy()
    start = flows["start_time"].to_numpy()
    trace = flows["session"].to_numpy()

    rf = RandomForestClassifier(
        class_weight="balanced", random_state=42, n_jobs=-1
    ).fit(F[train], y[train])
    foap = FOAP().fit(F[train], y[train], start[train], trace[train])
    print("\nPer-app FOAP models:")
    for app, model in foap.models_.items():
        print(
            f"  {class_names[app]}: {model['n_patterns']} flow patterns, threshold {model['threshold']:.3f}"
        )

    foap_metrics = {
        "FOAP stage 1 (RF)": {},
        "FOAP-F (no filtering)": {},
        "FOAP (full)": {},
    }
    unknown = {"FOAP-F (no filtering)": {}, "FOAP (full)": {}}
    for name, mask in eval_sets.items():
        foap_metrics["FOAP stage 1 (RF)"][name] = evaluate_metrics(
            y_true=y[mask], y_pred=rf.predict(F[mask]), class_names=class_names
        )
        for method, filtering in [
            ("FOAP-F (no filtering)", False),
            ("FOAP (full)", True),
        ]:
            pred = foap.predict(F[mask], start[mask], trace[mask], filtering=filtering)
            foap_metrics[method][name] = evaluate_metrics(
                y_true=y[mask], y_pred=pred, class_names=class_names
            )
            unknown[method][name] = np.mean(pred == -1)

    methods = {"1D-CNN": cnn_metrics, **foap_metrics}
    methods[f"Majority class ({class_names[majority]})"] = {
        name: evaluate_metrics(
            y_true=y[mask],
            y_pred=np.full(mask.sum(), majority),
            class_names=class_names,
        )
        for name, mask in eval_sets.items()
    }
    f1 = pd.DataFrame(
        {m: {n: mm["f1_macro"] for n, mm in s.items()} for m, s in methods.items()}
    ).T
    print("\nMacro-F1 (trained on Qom):")
    print(f1.round(3).to_string())
    print("Share of flows FOAP predicted unknown:")
    print(pd.DataFrame(unknown).T.round(3).to_string())

    return {
        "flows": flows,
        "X": X,
        "y": y,
        "class_names": class_names,
        "split": split,
        "F": F,
        "start": start,
        "trace": trace,
        "cnn": cnn,
        "rf": rf,
        "foap": foap,
        "majority": majority,
        "cnn_metrics": cnn_metrics,
        "foap_metrics": foap_metrics,
    }


def run_bandwidth(ctx: dict, out_dir: Path) -> None:
    flows = ctx["flows"]
    X, y, class_names = ctx["X"], ctx["y"], ctx["class_names"]
    split, F, start, trace = ctx["split"], ctx["F"], ctx["start"], ctx["trace"]
    cnn, rf, foap, majority = ctx["cnn"], ctx["rf"], ctx["foap"], ctx["majority"]

    bw_flows = flows.join(link_speeds(flows["file_source"]))
    bw_flows["bracket"] = speed_brackets(bw_flows["download_speed"])
    held_out = np.isin(
        split, ["test", "target"]
    )  # never trained on, nor used to pick an epoch
    bw_pool = held_out & bw_flows["download_speed"].notna().to_numpy()
    print(
        f"\n{bw_pool.sum():,} held-out flows have a recorded speed; "
        f"{(held_out & ~bw_pool).sum():,} without one are left out"
    )

    pool = bw_flows[bw_pool]
    y_pool = y[bw_pool]
    preds = {
        "1D-CNN": predict(cnn, X[bw_pool]),
        "FOAP stage 1 (RF)": rf.predict(F[bw_pool]),
        "FOAP (full)": foap.predict(F[bw_pool], start[bw_pool], trace[bw_pool]),
        f"Majority class ({class_names[majority]})": np.full(len(y_pool), majority),
    }
    scopes = {
        "All held-out pcaps": np.ones(len(y_pool), dtype=bool),
        "Iraq only (control)": (pool["dataset_name"] == "Iraq").to_numpy(),
    }
    f1_cols = {f"f1_{app}": app for app in class_names}

    for scope, keep in scopes.items():
        brackets = pool["bracket"][keep]
        macro_f1, accuracy = {}, {}
        print(f"\n===== {scope} =====")
        print(
            pool[keep]
            .drop_duplicates("file_source")
            .groupby("bracket", observed=True)["file_source"]
            .nunique()
            .to_string()
        )
        for method, pred in preds.items():
            table = metrics_by_group(
                y_true=y_pool[keep],
                y_pred=pred[keep],
                groups=brackets,
                class_names=class_names,
                pcaps=pool["file_source"][keep],
            )
            macro_f1[method] = table["f1_macro"]
            accuracy[method] = table["accuracy"]
        print("Macro-F1 by download bracket:")
        print(pd.DataFrame(macro_f1).T.round(3).to_string())
        print("Accuracy:")
        print(pd.DataFrame(accuracy).T.round(3).to_string())

    # Save a macro-F1 vs bracket figure for the pooled scope.
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    keep = scopes["All held-out pcaps"]
    brackets = pool["bracket"][keep]
    for method in preds:
        table = metrics_by_group(
            y_true=y_pool[keep],
            y_pred=preds[method][keep],
            groups=brackets,
            class_names=class_names,
            pcaps=pool["file_source"][keep],
        )
        ax.plot(range(len(table)), table["f1_macro"], marker="o", label=method)
    ax.set_xticks(range(len(table)), table.index)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Macro-F1 by session download speed (models trained on Qom)")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    out = out_dir / "bandwidth_macro_f1.png"
    fig.savefig(out, dpi=150)
    print(f"\nSaved figure -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--source", default="Qom")
    ap.add_argument("--out-dir", type=Path, default=Path("output/rq2_bandwidth"))
    args = ap.parse_args()

    packets = load_packets(args.processed_dir)
    print(f"Loaded {len(packets):,} packets from {args.processed_dir}")
    ctx = run_rq2(packets, args.source)
    run_bandwidth(ctx, args.out_dir)


if __name__ == "__main__":
    main()
