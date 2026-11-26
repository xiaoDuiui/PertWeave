"""Paper-matched MLP and context-transported MLP for 30% double-unseen transfer.

Requires PyTorch.  The pooled comparator follows Molina--Zhang: DepMap PCA50,
two ReLU layers of width 256, MSE, Adam, 400 epochs, cosine LR, and no target
response.  Our matched extension fits one response-aligned source decoder per
source context and transports their predictions with target-control coordinates.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from balanced_loco import balanced_tensor
from benchmark import load_dataset
from depmap_response_aligned_loco import pca_coordinates
from innovation2_double_unseen_matched import (
    context_predict,
    metrics,
    select_context_alpha,
)
from innovation2_prior_feasibility import load_prior


class ResponseMLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.network(x)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def fit_predict(x_train, y_train, x_test, args, seed, device):
    seed_all(seed)
    model = ResponseMLP(x_train.shape[1], y_train.shape[1], args.hidden_dim).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    tx = torch.as_tensor(x_train, dtype=torch.float32, device=device)
    ty = torch.as_tensor(y_train, dtype=torch.float32, device=device)
    vx = torch.as_tensor(x_test, dtype=torch.float32, device=device)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(args.epochs):
        order = torch.randperm(len(tx), generator=generator)
        model.train()
        for start in range(0, len(order), args.batch_size):
            batch = order[start : start + args.batch_size].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.mean((model(tx[batch]) - ty[batch]) ** 2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
    model.eval()
    with torch.inference_mode():
        predictions = []
        for start in range(0, len(vx), args.batch_size * 4):
            predictions.append(model(vx[start : start + args.batch_size * 4]).cpu().numpy())
    return np.concatenate(predictions)


def run(args):
    dataset = load_dataset(args.panel)
    contexts, perturbations, full_tensor = balanced_tensor(dataset)
    prior_names, prior_values = load_prior(args.depmap)
    lookup = {name: index for index, name in enumerate(prior_names)}
    selected = np.asarray([index for index, name in enumerate(perturbations) if name.upper() in lookup])
    names = [perturbations[index] for index in selected]
    descriptors = np.stack([prior_values[lookup[name.upper()]] for name in names])
    tensor = full_tensor[:, selected]
    rng = np.random.default_rng(args.split_seed)
    permutation = rng.permutation(len(names))
    n_test = int(round(args.holdout_fraction * len(names)))
    test, train = np.sort(permutation[:n_test]), np.sort(permutation[n_test:])
    x_train, x_test = pca_coordinates(descriptors[train], descriptors[test], args.rank, args.pca_seed)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")

    all_seed_predictions = {
        "pooled_mlp": [],
        "source_specific_mean_mlp": [],
        "context_mapped_mlp": [],
        "wrong_context_mean_mlp": [],
        "shuffled_prior_context_mlp": [],
    }
    shuffle = np.random.default_rng(args.split_seed + 9001).permutation(len(test))
    for run_seed in range(args.model_seeds):
        per_context = {name: [] for name in all_seed_predictions}
        for target in range(len(contexts)):
            sources = [index for index in range(len(contexts)) if index != target]
            # Exact repeated-source training observations used by the published comparator.
            pooled_x = np.tile(x_train, (len(sources), 1))
            pooled_y = tensor[sources][:, train].reshape(-1, tensor.shape[-1])
            pooled = fit_predict(
                pooled_x, pooled_y, x_test, args,
                args.seed + 10000 * run_seed + 1000 * target, device,
            )
            source_predictions = []
            for local, source in enumerate(sources):
                source_predictions.append(
                    fit_predict(
                        x_train, tensor[source, train], x_test, args,
                        args.seed + 10000 * run_seed + 1000 * target + 100 * (local + 1), device,
                    )
                )
            context_alpha, _ = select_context_alpha(
                dataset, contexts, tensor, sources, train, args.context_alphas
            )
            mapped = context_predict(
                dataset, contexts, sources, target, np.asarray(source_predictions), context_alpha
            )
            source_predictions = np.asarray(source_predictions)
            source_mean = source_predictions.mean(axis=0)
            wrong_context = np.mean(
                [
                    context_predict(
                        dataset,
                        contexts,
                        sources,
                        wrong_target,
                        source_predictions,
                        context_alpha,
                    )
                    for wrong_target in sources
                ],
                axis=0,
            )
            shuffled_prior = context_predict(
                dataset,
                contexts,
                sources,
                target,
                source_predictions[:, shuffle],
                context_alpha,
            )
            per_context["pooled_mlp"].append(pooled)
            per_context["source_specific_mean_mlp"].append(source_mean)
            per_context["context_mapped_mlp"].append(mapped)
            per_context["wrong_context_mean_mlp"].append(wrong_context)
            per_context["shuffled_prior_context_mlp"].append(shuffled_prior)
            print("seed", run_seed, contexts[target], "context_alpha", context_alpha, flush=True)
        for name, values in per_context.items():
            all_seed_predictions[name].append(values)

    predictions = {
        name: np.mean(np.asarray(values), axis=0)
        for name, values in all_seed_predictions.items()
    }
    seed_predictions = {
        name: np.asarray(values, dtype=np.float32)
        for name, values in all_seed_predictions.items()
    }
    rows = []
    for target, context in enumerate(contexts):
        truth = tensor[target, test]
        reference = tensor[target].mean(axis=0, keepdims=True)
        for method, values in predictions.items():
            result = metrics(truth, values[target], reference)
            result.pop("condition_perturbed_reference")
            rows.append({"target_context": context, "method": method, **result})
    macro = {
        method: {
            metric: float(np.mean([row[metric] for row in rows if row["method"] == method]))
            for metric in ("perturbed_reference_pearson", "standard_pearson", "rmse")
        }
        for method in predictions
    }
    seed_rows = []
    for run_seed in range(args.model_seeds):
        for target, context in enumerate(contexts):
            truth = tensor[target, test]
            reference = tensor[target].mean(axis=0, keepdims=True)
            for method, values in seed_predictions.items():
                result = metrics(truth, values[run_seed, target], reference)
                result.pop("condition_perturbed_reference")
                seed_rows.append({
                    "model_seed_index": run_seed,
                    "target_context": context,
                    "method": method,
                    **result,
                })
    seed_macro = []
    for run_seed in range(args.model_seeds):
        for method in seed_predictions:
            subset = [
                row for row in seed_rows
                if row["model_seed_index"] == run_seed and row["method"] == method
            ]
            seed_macro.append({
                "model_seed_index": run_seed,
                "method": method,
                **{
                    metric: float(np.mean([row[metric] for row in subset]))
                    for metric in ("perturbed_reference_pearson", "standard_pearson", "rmse")
                },
            })
    report = {
        "status": "paper_matched_double_unseen_mlp",
        "n_train": len(train), "n_test": len(test), "split_seed": args.split_seed,
        "rank": args.rank, "hidden_dim": args.hidden_dim, "epochs": args.epochs,
        "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
        "model_seeds": args.model_seeds,
        "leakage_contract": "Held-out perturbations are absent from all source responses; target responses are evaluation-only; context alpha uses source-only training perturbations.",
        "rows": rows, "macro": macro,
        "seed_rows": seed_rows,
        "seed_macro": seed_macro,
        "decision": {
            "context_mapping_improves_mlp": macro["context_mapped_mlp"]["perturbed_reference_pearson"] > macro["pooled_mlp"]["perturbed_reference_pearson"],
            "context_mapped_mlp_exceeds_published_mlp_macro_0_21925": macro["context_mapped_mlp"]["perturbed_reference_pearson"] > 0.21925,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(
        args.predictions, contexts=np.asarray(contexts), perturbations=np.asarray([names[index] for index in test]),
        genes=np.asarray(dataset.genes), truth=np.asarray([tensor[index, test] for index in range(len(contexts))], dtype=np.float32),
        pooled_mlp=predictions["pooled_mlp"].astype(np.float32),
        source_specific_mean_mlp=predictions["source_specific_mean_mlp"].astype(np.float32),
        contextual_mlp=predictions["context_mapped_mlp"].astype(np.float32),
        wrong_context_mean_mlp=predictions["wrong_context_mean_mlp"].astype(np.float32),
        shuffled_prior_context_mlp=predictions["shuffled_prior_context_mlp"].astype(np.float32),
        pooled_mlp_by_seed=seed_predictions["pooled_mlp"],
        source_specific_mean_mlp_by_seed=seed_predictions["source_specific_mean_mlp"],
        contextual_mlp_by_seed=seed_predictions["context_mapped_mlp"],
        wrong_context_mean_mlp_by_seed=seed_predictions["wrong_context_mean_mlp"],
        shuffled_prior_context_mlp_by_seed=seed_predictions["shuffled_prior_context_mlp"],
    )
    print(json.dumps(report["macro"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--depmap", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--holdout-fraction", type=float, default=0.30)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--pca-seed", type=int, default=42)
    parser.add_argument("--rank", type=int, default=50)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--context-alphas", type=lambda value: [float(item) for item in value.split(",")], default=[0.0001, 0.01, 1.0, 100.0])
    parser.add_argument("--model-seeds", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260926)
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
