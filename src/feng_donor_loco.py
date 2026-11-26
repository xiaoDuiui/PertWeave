"""Frozen nested leave-one-donor-out baseline for Feng targeted screen."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from balanced_loco import _control_design, balanced_tensor
from benchmark import evaluate, load_dataset, validate_dataset, write_csv
from feng_fast_nested_loco import METHODS, _ridge_predictions, _score, _weights


def donor_mapping(metadata: Path, contexts: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with metadata.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if not row["experiment_description"].startswith("TargetedScreen"):
                continue
            for full_line in row["lines_used"].split(";"):
                if not full_line.startswith("HPSI") or "_" not in full_line:
                    continue
                short_line = full_line.split("-")[-1]
                donor = full_line.rsplit("_", 1)[0]
                previous = mapping.setdefault(short_line, donor)
                if previous != donor:
                    raise ValueError(f"ambiguous donor for {short_line}")
    missing = sorted(set(contexts) - set(mapping))
    if missing:
        raise ValueError(f"contexts without donor metadata: {missing}")
    return {context: mapping[context] for context in contexts}


def donor_loco(dataset, metadata: Path, alphas: list[float], effect_threshold: float = 0.25):
    validate_dataset(dataset)
    contexts, _, tensor = balanced_tensor(dataset)
    mapping = donor_mapping(metadata, contexts)
    donors: dict[str, list[int]] = defaultdict(list)
    for index, context in enumerate(contexts):
        donors[mapping[context]].append(index)
    donor_names = sorted(donors)
    if len(donor_names) < 3:
        raise ValueError("nested donor LOCO needs at least 3 donors")
    control_lookup = {
        str(context): np.asarray(dataset.controls[index], dtype=np.float64)
        for index, context in enumerate(dataset.control_contexts)
    }
    results = []
    tuning = []
    for outer_donor in donor_names:
        outer_targets = donors[outer_donor]
        outer_train = [index for index in range(len(contexts)) if index not in outer_targets]
        source_donors = [name for name in donor_names if name != outer_donor]
        scores = {method: {alpha: [] for alpha in alphas} for method in METHODS}
        for inner_donor in source_donors:
            inner_targets = donors[inner_donor]
            inner_train = [index for index in outer_train if index not in inner_targets]
            design, penalty = _control_design(dataset, contexts, inner_train)
            source = tensor[inner_train]
            for alpha in alphas:
                line_scores = {method: [] for method in METHODS}
                for target in inner_targets:
                    weights = _weights(design, penalty, inner_train, target, alpha)
                    predictions = _ridge_predictions(source, weights)
                    for method in METHODS:
                        line_scores[method].append(_score(tensor[target], predictions[method], "systema_pearson_delta"))
                for method in METHODS:
                    scores[method][alpha].append(tuple(np.mean(line_scores[method], axis=0)))
        selected = {}
        for method in METHODS:
            rows = []
            for alpha in alphas:
                values = scores[method][alpha]
                row = {
                    "outer_target_donor": outer_donor,
                    "method": method,
                    "alpha": alpha,
                    "rmse": float(np.mean([value[1] for value in values])),
                    "systema_pearson_delta": float(np.mean([value[0] for value in values])),
                }
                rows.append(row)
                tuning.append(row)
            winner = sorted(rows, key=lambda row: (-row["systema_pearson_delta"], row["rmse"], row["alpha"]))[0]
            selected[method] = (winner["alpha"], winner["systema_pearson_delta"])
        design, penalty = _control_design(dataset, contexts, outer_train)
        source = tensor[outer_train]
        source_copy = source.mean(axis=0)
        train_mean = source.mean(axis=(0, 1))
        for target in outer_targets:
            target_name = contexts[target]
            target_control = control_lookup[target_name]
            similarities = [
                float(np.corrcoef(target_control, control_lookup[contexts[index]])[0, 1])
                for index in outer_train
            ]
            nearest = int(np.argmax(similarities))
            predictions = {
                "zero": np.zeros_like(source_copy),
                "train_mean": np.repeat(train_mean[None, :], len(source_copy), axis=0),
                "source_copy_mean": source_copy,
                "source_copy_nearest": source[nearest],
            }
            for method in METHODS:
                alpha, _ = selected[method]
                weights = _weights(design, penalty, outer_train, target, alpha)
                predictions[method] = _ridge_predictions(source, weights)[method]
            for method, prediction in predictions.items():
                alpha, score = selected.get(method, ("", ""))
                results.append({
                    "split": f"level2_donor_loco_{outer_donor}",
                    "target_donor": outer_donor,
                    "target_context": target_name,
                    "method": method,
                    "selected_alpha": alpha,
                    "inner_selection_score": score,
                    **evaluate(tensor[target], prediction, np.repeat(target_name, tensor.shape[1]), effect_threshold),
                })
        print(f"completed {len(results) // 6} lines, {outer_donor}", flush=True)
    return results, tuning


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--alphas", default="0.0001,0.001,0.01,0.1,1,10,100,1000")
    parser.add_argument("--effect-threshold", type=float, default=0.25)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tuning-output", required=True)
    args = parser.parse_args()
    results, tuning = donor_loco(
        load_dataset(args.input),
        args.metadata,
        [float(value) for value in args.alphas.split(",") if value],
        args.effect_threshold,
    )
    write_csv(results, args.output)
    write_csv(tuning, args.tuning_output)
    print(f"saved {args.output} {args.tuning_output}")


if __name__ == "__main__":
    main()
