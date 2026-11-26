"""Compute the six observed-response endpoints with equal outer-group weights."""

import argparse
import json
from pathlib import Path

import numpy as np

from feng_joint_ood_donor_prior import condition_metrics
from table_retrieval_metrics_20261102 import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--export-predictions", type=Path)
    args = parser.parse_args()

    report = json.loads((args.run / "results.json").read_text(encoding="utf-8"))
    groups = {context: fold["outer_group"] for fold in report["folds"] for context in fold["target_contexts"]}
    contexts = list(groups)
    context_groups = np.array([groups[c] for c in contexts])
    members, counts = np.unique(context_groups, return_counts=True)
    sizes = dict(zip(members, counts))
    weights = np.array([1 / (len(members) * sizes[groups[c]]) for c in contexts])
    truth_rows = []
    predictions = {method: [] for method in ("selected", "legacy", "source_copy")}
    axes = {}
    for context in contexts:
        with np.load(args.run / f"{context}_predictions.npz", allow_pickle=False) as data:
            for axis in ("genes", "perturbations"):
                if axis in axes:
                    np.testing.assert_array_equal(data[axis], axes[axis])
                else:
                    axes[axis] = data[axis]
            truth_rows.append(data["truth"])
            for method in predictions:
                predictions[method].append(data[method])

    truth = np.asarray(truth_rows, dtype=np.float64)
    top_source = []
    for group in context_groups:
        source_rms = np.sqrt(np.mean(truth[context_groups != group] ** 2, axis=0))
        top_source.append(np.argsort(-source_rms, axis=1, kind="stable")[:, :50])
    source_indices = np.stack(top_source)
    metrics = {}
    for method, predictions_rows in predictions.items():
        cube = np.asarray(predictions_rows, dtype=np.float64)
        scored = [
            condition_metrics(t, p, t.mean(axis=0, keepdims=True), 0.25)
            for t, p in zip(truth, cube)
        ]
        macro = {
            key: float(np.dot(weights, [row[key] for row in scored]))
            for key in ("rmse", "pearson", "systema", "deg_auprc")
        }
        macro.update(evaluate(truth, cube, source_indices, weights)["macro"])
        metrics[method] = macro

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if args.export_predictions:
        args.export_predictions.mkdir(parents=True, exist_ok=False)
        for method, rows in predictions.items():
            np.savez_compressed(
                args.export_predictions / f"{method}.npz",
                **axes,
                contexts=np.asarray(contexts),
                predicted_effects=np.stack(rows),
            )


if __name__ == "__main__":
    main()
