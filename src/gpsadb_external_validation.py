"""Prepare and evaluate a leakage-free GPSAdb bulk RNA-seq validation panel.

The script intentionally separates four stages:

1. ``manifest`` selects a deterministic, model-covered pilot before counts are read.
2. ``extract`` verifies official Zenodo archives and extracts only selected datasets.
3. ``deseq`` estimates treat-versus-control log2 fold changes independently per study.
4. ``evaluate`` aligns those effects to frozen model outputs without refitting/calibration.

GPSAdb is treated as an independent bulk target truth.  It is never pooled with the
single-cell training panel, and no GPSAdb response is used to select model settings.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score


CONTEXT_MAP = {"Hep G2": "HepG2", "K-562": "K562"}
ARCHIVE_PATTERN = re.compile(r"counts-(D\d+)-(D\d+)\.zip$")


def _dataset_number(value: str) -> int:
    match = re.fullmatch(r"D(\d+)", str(value))
    if match is None:
        raise ValueError(f"invalid GPSAdb dataset identifier: {value}")
    return int(match.group(1))


def _read_prediction_axes(path: Path) -> tuple[set[str], list[str]]:
    with np.load(path, allow_pickle=False) as archive:
        return set(map(str, archive["perturbations"])), list(map(str, archive["genes"]))


def _record_files(record_path: Path) -> list[dict[str, object]]:
    record = json.loads(record_path.read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []
    for item in record["files"]:
        match = ARCHIVE_PATTERN.search(item["key"])
        if match is None:
            continue
        rows.append(
            {
                "archive": item["key"],
                "first": _dataset_number(match.group(1)),
                "last": _dataset_number(match.group(2)),
                "url": item["links"]["self"],
                "size": int(item["size"]),
            }
        )
    return rows


def archive_for_dataset(dataset: str, record_files: list[dict[str, object]]) -> dict[str, object]:
    number = _dataset_number(dataset)
    hits = [row for row in record_files if int(row["first"]) <= number <= int(row["last"])]
    if len(hits) != 1:
        raise ValueError(f"expected one archive for {dataset}, found {len(hits)}")
    return hits[0]


def _load_expected_hashes(path: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, filename = line.split(maxsplit=1)
        hashes[filename.strip()] = digest
    return hashes


def sha256(path: Path, chunk_size: int = 2**20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _download_range(
    url: str,
    target: Path,
    start: int,
    stop: int,
    retries: int,
) -> Path:
    import requests

    expected_size = stop - start + 1
    for attempt in range(retries + 1):
        current = target.stat().st_size if target.exists() else 0
        if current == expected_size:
            return target
        if current > expected_size:
            raise ValueError(f"oversized partial download: {target}")
        headers = {"Range": f"bytes={start + current}-{stop}"}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as response:
                if response.status_code != 206:
                    raise RuntimeError(f"range request returned HTTP {response.status_code}")
                with target.open("ab") as handle:
                    for chunk in response.iter_content(chunk_size=2**20):
                        if chunk:
                            handle.write(chunk)
            if target.stat().st_size == expected_size:
                return target
        except Exception:
            if attempt == retries:
                raise
            time.sleep(min(2**attempt, 30))
    raise RuntimeError(f"failed to download {target}")


def download_archives(args: argparse.Namespace) -> None:
    manifest = pd.read_csv(args.manifest)
    files = {str(row["archive"]): row for row in _record_files(args.record)}
    expected_hashes = _load_expected_hashes(args.sha256s)
    args.output.mkdir(parents=True, exist_ok=True)
    for archive_name in sorted(manifest["archive"].unique()):
        if archive_name not in files:
            raise ValueError(f"archive absent from official record: {archive_name}")
        info = files[archive_name]
        target = args.output / archive_name
        expected_hash = expected_hashes[archive_name]
        if target.exists() and target.stat().st_size == int(info["size"]):
            if sha256(target) == expected_hash:
                print(f"{archive_name}: already complete and verified", flush=True)
                continue
        chunk_dir = args.output / f".{archive_name}.parts"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        size = int(info["size"])
        edges = np.linspace(0, size, args.connections + 1, dtype=np.int64)
        tasks = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.connections) as pool:
            for index in range(args.connections):
                start, stop = int(edges[index]), int(edges[index + 1]) - 1
                part = chunk_dir / f"part-{index:02d}"
                tasks.append(pool.submit(_download_range, str(info["url"]), part, start, stop, args.retries))
            for future in concurrent.futures.as_completed(tasks):
                part = future.result()
                print(f"{archive_name}: completed {part.name}", flush=True)
        assembled = args.output / f".{archive_name}.assembling"
        with assembled.open("wb") as destination:
            for index in range(args.connections):
                part = chunk_dir / f"part-{index:02d}"
                with part.open("rb") as source:
                    while chunk := source.read(2**20):
                        destination.write(chunk)
        if assembled.stat().st_size != size:
            raise ValueError(f"assembled size mismatch for {archive_name}")
        observed_hash = sha256(assembled)
        if observed_hash != expected_hash:
            raise ValueError(f"SHA-256 mismatch for {archive_name}: {observed_hash}")
        os.replace(assembled, target)
        print(f"{archive_name}: assembled and SHA-256 verified", flush=True)


def build_manifest(args: argparse.Namespace) -> None:
    model_perturbations, model_genes = _read_prediction_axes(args.predictions)
    record_files = _record_files(args.record)
    rows: list[pd.DataFrame] = []
    for modality, candidate_path in (
        ("shRNA", args.shrna_candidates),
        ("knockout", args.knockout_candidates),
    ):
        candidates = pd.read_csv(candidate_path)
        candidates = candidates[
            candidates["pbgene"].astype(str).isin(model_perturbations)
            & candidates["CellLineName"].isin(CONTEXT_MAP)
            & candidates["nSample"].ge(args.min_samples)
        ].copy()
        by_context = {
            context: set(candidates.loc[candidates["CellLineName"].eq(context), "pbgene"].astype(str))
            for context in CONTEXT_MAP
        }
        common = sorted(set.intersection(*by_context.values()))
        # Prefer pairs stored earliest in the official archive sequence.  This keeps
        # the pilot download small and is independent of expression/DE outcomes.
        pair_order = []
        for gene in common:
            maximum_dataset_id = max(
                _dataset_number(value)
                for value in candidates.loc[candidates["pbgene"].astype(str).eq(gene), "Dataset"]
            )
            pair_order.append((maximum_dataset_id, gene))
        requested = len(common) if args.all_common else args.genes_per_modality
        selected_genes = [gene for _, gene in sorted(pair_order)[:requested]]
        if len(selected_genes) != requested:
            raise ValueError(
                f"{modality}: requested {requested} paired genes, found {len(selected_genes)}"
            )
        selected = candidates[candidates["pbgene"].astype(str).isin(selected_genes)].copy()
        # A gene/context can theoretically have more than one study.  The lowest stable
        # Dataset ID is chosen without inspecting its response matrix or DE result.
        selected["dataset_number"] = selected["Dataset"].map(_dataset_number)
        selected = (
            selected.sort_values(["pbgene", "CellLineName", "dataset_number"])
            .groupby(["pbgene", "CellLineName"], as_index=False)
            .first()
        )
        selected["pilot_modality"] = modality
        rows.append(selected)
    manifest = pd.concat(rows, ignore_index=True)
    manifest["model_context"] = manifest["CellLineName"].map(CONTEXT_MAP)
    manifest["archive"] = manifest["Dataset"].map(
        lambda value: str(archive_for_dataset(value, record_files)["archive"])
    )
    manifest["archive_url"] = manifest["Dataset"].map(
        lambda value: str(archive_for_dataset(value, record_files)["url"])
    )
    if args.all_common:
        manifest["selection_rule"] = (
            "all model-covered genes shared by Hep G2 and K-562 within modality; "
            "lowest Dataset ID per gene/context; no count, PC1, DEG, or response inspection"
        )
        manifest_stem = "formal_manifest"
        status = "formal_manifest_frozen_before_count_inspection"
    else:
        manifest["selection_rule"] = (
            "model-covered genes shared by Hep G2 and K-562, ordered by the later paired "
            "Dataset ID to minimize pilot archive downloads; lowest Dataset ID per "
            "gene/context; no count, PC1, DEG, or response inspection"
        )
        manifest_stem = "pilot_manifest"
        status = "pilot_manifest_frozen_before_count_inspection"
    keep = [
        "Dataset",
        "pbgene",
        "pb_ENSEMBL",
        "CellLineName",
        "model_context",
        "method",
        "nSample",
        "PC1",
        "geneNum",
        "archive",
        "archive_url",
        "selection_rule",
    ]
    manifest = manifest[keep].sort_values(["method", "pbgene", "CellLineName", "Dataset"])
    args.output.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.output / f"{manifest_stem}.csv", index=False)
    payload = {
        "status": status,
        "n_datasets": int(len(manifest)),
        "n_model_genes": len(model_genes),
        "modalities": manifest.groupby("method")["Dataset"].count().to_dict(),
        "contexts": manifest.groupby("model_context")["Dataset"].count().to_dict(),
        "archives": sorted(manifest["archive"].unique().tolist()),
        "selection_uses_target_response": False,
    }
    (args.output / f"{manifest_stem}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


def extract_selected(args: argparse.Namespace) -> None:
    manifest = pd.read_csv(args.manifest)
    expected_hashes = _load_expected_hashes(args.sha256s)
    args.output.mkdir(parents=True, exist_ok=True)
    audit_rows: list[dict[str, object]] = []
    for archive_name, frame in manifest.groupby("archive"):
        archive_path = args.archives / archive_name
        if not archive_path.exists():
            raise FileNotFoundError(f"missing official archive: {archive_path}")
        observed = sha256(archive_path)
        expected = expected_hashes.get(archive_name)
        if expected is None or observed.lower() != expected.lower():
            raise ValueError(f"SHA-256 mismatch for {archive_name}: {observed} != {expected}")
        with zipfile.ZipFile(archive_path) as archive:
            names = set(archive.namelist())
            for dataset in frame["Dataset"].astype(str):
                dataset_dir = args.output / dataset
                dataset_dir.mkdir(parents=True, exist_ok=True)
                for suffix in ("expression.csv", "metadata.csv"):
                    basename = f"{dataset}_{suffix}"
                    hits = [name for name in names if Path(name).name == basename]
                    if len(hits) != 1:
                        raise ValueError(f"{archive_name}: expected one {basename}, found {len(hits)}")
                    target = dataset_dir / basename
                    with archive.open(hits[0]) as source, target.open("wb") as destination:
                        while chunk := source.read(2**20):
                            destination.write(chunk)
                audit_rows.append(
                    {
                        "Dataset": dataset,
                        "archive": archive_name,
                        "archive_sha256": observed,
                        "expression": str(dataset_dir / f"{dataset}_expression.csv"),
                        "metadata": str(dataset_dir / f"{dataset}_metadata.csv"),
                    }
                )
    pd.DataFrame(audit_rows).sort_values("Dataset").to_csv(args.output / "extraction_audit.csv", index=False)
    print(f"verified and extracted {len(audit_rows)} datasets to {args.output}")


def _load_gene_map(metadata_zip: Path) -> pd.DataFrame:
    with zipfile.ZipFile(metadata_zip) as archive:
        genes = pd.read_csv(archive.open("gene_annotation_table.csv"), dtype=str)
    genes["gene_id"] = genes["gene_id"].str.replace(r"\.\d+$", "", regex=True)
    genes = genes.dropna(subset=["gene_id", "gene_name"]).drop_duplicates("gene_id")
    return genes[["gene_id", "gene_name", "gene_biotype"]]


def _load_dataset(dataset_dir: Path, dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    expression = pd.read_csv(dataset_dir / f"{dataset}_expression.csv")
    metadata = pd.read_csv(dataset_dir / f"{dataset}_metadata.csv")
    if "sample" not in metadata or "group" not in metadata:
        raise ValueError(f"{dataset}: metadata must contain sample and group")
    groups = metadata["group"].astype(str).str.lower()
    if set(groups) != {"control", "treat"}:
        raise ValueError(f"{dataset}: expected control/treat groups, observed {sorted(set(groups))}")
    sample_names = metadata["sample"].astype(str).tolist()
    missing = sorted(set(sample_names) - set(expression.columns))
    if missing:
        raise ValueError(f"{dataset}: metadata samples absent from matrix: {missing}")
    gene_column = expression.columns[0]
    counts = expression.set_index(gene_column)[sample_names].T
    counts.index = sample_names
    counts = counts.apply(pd.to_numeric, errors="raise")
    if (counts.to_numpy() < 0).any() or not np.allclose(counts.to_numpy(), np.rint(counts.to_numpy())):
        raise ValueError(f"{dataset}: counts must be non-negative integers")
    counts = counts.astype(np.int64)
    counts.columns = counts.columns.astype(str).str.replace(r"\.\d+$", "", regex=True)
    if counts.columns.duplicated().any():
        counts = counts.T.groupby(level=0).sum().T
    metadata = metadata.set_index("sample").loc[sample_names].copy()
    metadata["group"] = pd.Categorical(groups.to_numpy(), categories=["control", "treat"])
    return counts, metadata


def _run_deseq2(counts: pd.DataFrame, metadata: pd.DataFrame, n_cpus: int) -> tuple[pd.DataFrame, np.ndarray]:
    try:
        from pydeseq2.dds import DeseqDataSet
        from pydeseq2.ds import DeseqStats
    except ImportError as exc:
        raise RuntimeError(
            "PyDESeq2 is required. Add the project-local package directory to PYTHONPATH."
        ) from exc
    keep = counts.sum(axis=0).ge(10)
    filtered = counts.loc[:, keep]
    dds = DeseqDataSet(
        counts=filtered,
        metadata=metadata[["group"]],
        design="~group",
        refit_cooks=True,
        n_cpus=n_cpus,
        quiet=True,
    )
    dds.deseq2()
    stats = DeseqStats(dds, contrast=["group", "treat", "control"], n_cpus=n_cpus, quiet=True)
    stats.summary()
    result = stats.results_df.reset_index().rename(columns={"index": "gene_id"})
    size_factors = np.asarray(dds.obs["size_factors"], dtype=float)
    return result, size_factors


def _process_deseq_record(
    row: dict[str, object],
    extracted: Path,
    output: Path,
    gene_map: pd.DataFrame,
    n_cpus: int,
) -> dict[str, object]:
    dataset = str(row["Dataset"])
    counts, metadata = _load_dataset(extracted / dataset, dataset)
    result, size_factors = _run_deseq2(counts, metadata, n_cpus)
    result["gene_id"] = result["gene_id"].astype(str).str.replace(r"\.\d+$", "", regex=True)
    result = result.merge(gene_map, on="gene_id", how="left", validate="one_to_one")
    result.insert(0, "Dataset", dataset)
    result.insert(1, "pbgene", str(row["pbgene"]))
    result.insert(2, "model_context", str(row["model_context"]))
    result.insert(3, "method", str(row["method"]))
    result.to_csv(output / f"{dataset}_deseq2.csv.gz", index=False, compression="gzip")
    groups = metadata["group"].astype(str).to_numpy()
    library_sizes = counts.sum(axis=1).to_numpy(dtype=float)
    target_rows = result[result["gene_name"].eq(str(row["pbgene"]))]
    print(f"{dataset}: {len(counts)} samples, {len(result)} tested genes", flush=True)
    return {
        "Dataset": dataset,
        "pbgene": row["pbgene"],
        "model_context": row["model_context"],
        "method": row["method"],
        "n_samples": len(counts),
        "n_control": int(np.sum(groups == "control")),
        "n_treat": int(np.sum(groups == "treat")),
        "n_input_genes": counts.shape[1],
        "n_tested_genes": len(result),
        "min_library_size": float(library_sizes.min()),
        "max_library_size": float(library_sizes.max()),
        "min_size_factor": float(size_factors.min()),
        "max_size_factor": float(size_factors.max()),
        "target_log2_fold_change": (
            float(target_rows.iloc[0]["log2FoldChange"]) if len(target_rows) == 1 else math.nan
        ),
        "target_padj": float(target_rows.iloc[0]["padj"]) if len(target_rows) == 1 else math.nan,
    }


def _process_deseq_chunk(
    records: list[dict[str, object]],
    extracted: Path,
    metadata_zip: Path,
    output: Path,
    n_cpus: int,
) -> list[dict[str, object]]:
    gene_map = _load_gene_map(metadata_zip)
    return [
        _process_deseq_record(row, extracted, output, gene_map, n_cpus)
        for row in records
    ]


def deseq_panel(args: argparse.Namespace) -> None:
    manifest = pd.read_csv(args.manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    records = manifest.to_dict(orient="records")
    if args.dataset_workers == 1:
        gene_map = _load_gene_map(args.metadata_zip)
        qc_rows = [
            _process_deseq_record(row, args.extracted, args.output, gene_map, args.n_cpus)
            for row in records
        ]
    else:
        chunks = [records[index :: args.dataset_workers] for index in range(args.dataset_workers)]
        qc_rows = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.dataset_workers) as pool:
            futures = [
                pool.submit(
                    _process_deseq_chunk,
                    chunk,
                    args.extracted,
                    args.metadata_zip,
                    args.output,
                    args.n_cpus,
                )
                for chunk in chunks
                if chunk
            ]
            for future in concurrent.futures.as_completed(futures):
                qc_rows.extend(future.result())
    qc = pd.DataFrame(qc_rows).sort_values(["method", "model_context", "pbgene"])
    qc.to_csv(args.output / "dataset_qc.csv", index=False)
    print(f"completed DESeq2 for {len(qc)} datasets")


def _safe_corr(x: np.ndarray, y: np.ndarray, rank: bool = False) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return math.nan
    return float(spearmanr(x, y).statistic if rank else pearsonr(x, y).statistic)


def _zscore(values: np.ndarray) -> np.ndarray:
    std = float(np.std(values))
    return np.zeros_like(values) if std == 0 else (values - float(np.mean(values))) / std


def _condition_metrics(truth: np.ndarray, prediction: np.ndarray, top_k: int) -> dict[str, float]:
    top_k = min(top_k, len(truth))
    observed_top = np.argsort(np.abs(truth))[-top_k:]
    labels = np.zeros(len(truth), dtype=int)
    labels[observed_top] = 1
    denominator = np.linalg.norm(truth) * np.linalg.norm(prediction)
    return {
        "pearson": _safe_corr(truth, prediction),
        "spearman": _safe_corr(truth, prediction, rank=True),
        "cosine": float(np.dot(truth, prediction) / denominator) if denominator > 0 else math.nan,
        "standardized_rmse": float(np.sqrt(np.mean((_zscore(truth) - _zscore(prediction)) ** 2))),
        "topk_sign_accuracy": float(np.mean(np.sign(truth[observed_top]) == np.sign(prediction[observed_top]))),
        "topk_auprc": float(average_precision_score(labels, np.abs(prediction))),
    }


def _prediction_cube(path: Path) -> tuple[list[str], list[str], list[str], np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        key = "predicted_effects" if "predicted_effects" in archive.files else "full"
        return (
            list(map(str, archive["contexts"])),
            list(map(str, archive["perturbations"])),
            list(map(str, archive["genes"])),
            np.asarray(archive[key], dtype=float),
        )


def _source_effect_lookup(path: Path, expected_genes: list[str]) -> dict[tuple[str, str], np.ndarray]:
    """Load the balanced single-cell panel as a context/perturbation lookup."""
    with np.load(path, allow_pickle=False) as archive:
        genes = list(map(str, archive["genes"]))
        if genes != expected_genes:
            raise ValueError("source-effect panel and frozen predictions have different gene axes")
        effects = np.asarray(archive["effects"], dtype=float)
        contexts = list(map(str, archive["contexts"]))
        perturbations = list(map(str, archive["perturbations"]))
    lookup: dict[tuple[str, str], np.ndarray] = {}
    for context, perturbation, effect in zip(contexts, perturbations, effects):
        key = (context, perturbation)
        if key in lookup:
            raise ValueError(f"duplicate source-effect row: {key}")
        lookup[key] = effect
    return lookup


def _zscore_rows(values: np.ndarray) -> np.ndarray:
    """Standardize each response vector without using another condition."""
    values = np.asarray(values, dtype=float)
    means = np.nanmean(values, axis=1, keepdims=True)
    standard_deviations = np.nanstd(values, axis=1, keepdims=True)
    standard_deviations[standard_deviations == 0] = 1.0
    return (values - means) / standard_deviations


def _reference_centered_scores(
    truth: np.ndarray,
    prediction: np.ndarray,
    strata: list[tuple[str, str]],
) -> np.ndarray:
    """Compute a scale-normalized Systema-style reference-centred correlation.

    Bulk log2 fold changes and single-cell log-expression differences do not share
    a calibrated scale.  We therefore standardize each response vector before
    subtracting the stratum-specific mean truth.  This is deliberately named a
    Systema-style sensitivity metric rather than the official Systema estimator.
    """
    truth_z = _zscore_rows(truth)
    prediction_z = _zscore_rows(prediction)
    scores = np.full(len(truth_z), np.nan, dtype=float)
    for stratum in sorted(set(strata)):
        indices = np.asarray([index for index, value in enumerate(strata) if value == stratum])
        stratum_truth = truth_z[indices]
        counts = np.sum(np.isfinite(stratum_truth), axis=0)
        reference = np.full(stratum_truth.shape[1], np.nan, dtype=float)
        available = counts > 0
        reference[available] = np.nansum(stratum_truth[:, available], axis=0) / counts[available]
        for index in indices:
            keep = np.isfinite(truth_z[index]) & np.isfinite(prediction_z[index]) & np.isfinite(reference)
            scores[index] = _safe_corr(
                prediction_z[index, keep] - reference[keep],
                truth_z[index, keep] - reference[keep],
            )
    return scores


def _retrieval_metrics(score_matrix: np.ndarray) -> dict[str, float]:
    """Return top-k accuracy and reciprocal rank for a paired score matrix."""
    score_matrix = np.asarray(score_matrix, dtype=float)
    if score_matrix.ndim != 2 or score_matrix.shape[0] != score_matrix.shape[1]:
        raise ValueError("retrieval score matrix must be square")
    ranks = []
    for index in range(len(score_matrix)):
        order = np.argsort(-score_matrix[index], kind="stable")
        ranks.append(int(np.flatnonzero(order == index)[0]) + 1)
    ranks_array = np.asarray(ranks, dtype=int)
    return {
        "n_candidates": int(len(ranks_array)),
        "top1_accuracy": float(np.mean(ranks_array <= 1)),
        "top5_accuracy": float(np.mean(ranks_array <= min(5, len(ranks_array)))),
        "mean_reciprocal_rank": float(np.mean(1.0 / ranks_array)),
        "median_rank": float(np.median(ranks_array)),
    }


def _pairwise_response_correlation(truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Correlate every observed response with every candidate prediction."""
    truth_z = _zscore_rows(truth)
    prediction_z = _zscore_rows(prediction)
    n_genes = truth_z.shape[1]
    return truth_z @ prediction_z.T / n_genes


def _paired_block_bootstrap(
    metrics: pd.DataFrame,
    primary_model: str,
    comparators: list[str],
    metric_names: list[str],
    replicates: int,
    seed: int,
    joint_gene_resampling: bool = False,
) -> pd.DataFrame:
    """Bootstrap perturbation genes while retaining both paired cell contexts."""
    random = np.random.default_rng(seed)
    output: list[dict[str, object]] = []
    scopes: list[tuple[str, pd.DataFrame]] = [
        (str(modality), frame.copy()) for modality, frame in metrics.groupby("method")
    ]
    scopes.append(("macro_stratified", metrics.copy()))
    for scope_name, scope in scopes:
        modalities = sorted(scope["method"].unique())
        for comparator in comparators:
            for metric in metric_names:
                gene_blocks: dict[str, np.ndarray] = {}
                labelled_blocks = {}
                for modality in modalities:
                    subset = scope[scope["method"].eq(modality)]
                    pivot = subset.pivot_table(
                        index="pbgene", columns="model", values=metric, aggfunc="mean"
                    ).dropna(subset=[primary_model, comparator])
                    gene_blocks[modality] = (
                        pivot[primary_model].to_numpy(dtype=float)
                        - pivot[comparator].to_numpy(dtype=float)
                    )
                    labelled_blocks[modality] = pd.Series(gene_blocks[modality],index=pivot.index)
                if any(len(values) == 0 for values in gene_blocks.values()):
                    continue
                estimate = float(np.mean([values.mean() for values in gene_blocks.values()]))
                samples = np.empty(replicates, dtype=float)
                joint = pd.DataFrame(labelled_blocks).to_numpy(dtype=float).T
                for replicate in range(replicates):
                    if joint_gene_resampling and len(modalities)>1:
                        # Preserve a gene's outcomes across modalities and contexts.
                        draw=random.integers(0,joint.shape[1],size=joint.shape[1])
                        samples[replicate]=float(np.mean(np.nanmean(joint[:,draw],axis=1)))
                        continue
                    modality_means = []
                    for values in gene_blocks.values():
                        indices = random.integers(0, len(values), size=len(values))
                        modality_means.append(float(np.mean(values[indices])))
                    samples[replicate] = float(np.mean(modality_means))
                lower, upper = np.quantile(samples, [0.025, 0.975])
                p_value = min(
                    1.0,
                    2 * min(
                        (np.sum(samples <= 0) + 1) / (replicates + 1),
                        (np.sum(samples >= 0) + 1) / (replicates + 1),
                    ),
                )
                output.append(
                    {
                        "scope": scope_name,
                        "primary_model": primary_model,
                        "comparator": comparator,
                        "metric": metric,
                        "difference_primary_minus_comparator": estimate,
                        "ci_lower": float(lower),
                        "ci_upper": float(upper),
                        "empirical_two_sided_p": float(p_value),
                        "bootstrap_replicates": replicates,
                        "n_perturbation_blocks": int(joint.shape[1] if joint_gene_resampling else sum(map(len, gene_blocks.values()))),
                    }
                )
    return pd.DataFrame(output)


def evaluate_panel(args: argparse.Namespace) -> None:
    manifest = pd.read_csv(args.manifest)
    models: dict[str, tuple[list[str], list[str], list[str], np.ndarray]] = {}
    for item in args.predictions:
        name, raw_path = item.split("=", 1)
        models[name] = _prediction_cube(Path(raw_path))
    reference_genes = next(iter(models.values()))[2]
    if any(model[2] != reference_genes for model in models.values()):
        raise ValueError("frozen prediction archives have different gene axes")
    rows: list[dict[str, object]] = []
    aligned_truth: dict[str, np.ndarray] = {}
    for record in manifest.to_dict(orient="records"):
        dataset = str(record["Dataset"])
        result = pd.read_csv(args.deseq / f"{dataset}_deseq2.csv.gz")
        gene_result = (
            result.dropna(subset=["gene_name", "log2FoldChange"])
            .sort_values("baseMean", ascending=False)
            .drop_duplicates("gene_name")
            .set_index("gene_name")
        )
        overlap = [gene for gene in reference_genes if gene in gene_result.index]
        if len(overlap) < args.min_overlap:
            raise ValueError(f"{dataset}: only {len(overlap)} of {len(reference_genes)} model genes overlap")
        truth = gene_result.loc[overlap, "log2FoldChange"].to_numpy(dtype=float)
        aligned_truth[dataset] = truth
        for model_name, (contexts, perturbations, genes, cube) in models.items():
            try:
                context_index = contexts.index(str(record["model_context"]))
                perturbation_index = perturbations.index(str(record["pbgene"]))
            except ValueError as exc:
                raise ValueError(f"{dataset}: frozen {model_name} lacks context or perturbation") from exc
            gene_lookup = {gene: index for index, gene in enumerate(genes)}
            prediction = cube[context_index, perturbation_index, [gene_lookup[gene] for gene in overlap]]
            rows.append(
                {
                    "Dataset": dataset,
                    "pbgene": record["pbgene"],
                    "model_context": record["model_context"],
                    "method": record["method"],
                    "model": model_name,
                    "n_overlap_genes": len(overlap),
                    **_condition_metrics(truth, prediction, args.top_k),
                }
            )
    metrics = pd.DataFrame(rows)
    if args.qc is not None:
        qc = pd.read_csv(args.qc)[
            ["Dataset", "target_log2_fold_change", "target_padj"]
        ]
        metrics = metrics.merge(qc, on="Dataset", how="left", validate="many_to_one")
        metrics["rna_target_engaged"] = (
            metrics["target_log2_fold_change"].lt(0) & metrics["target_padj"].lt(0.1)
        )
    args.output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.output / "condition_metrics.csv", index=False)
    macro = (
        metrics.groupby(["model", "method", "model_context"], as_index=False)
        .agg(
            n_datasets=("Dataset", "count"),
            pearson=("pearson", "mean"),
            spearman=("spearman", "mean"),
            cosine=("cosine", "mean"),
            standardized_rmse=("standardized_rmse", "mean"),
            topk_sign_accuracy=("topk_sign_accuracy", "mean"),
            topk_auprc=("topk_auprc", "mean"),
        )
    )
    macro.to_csv(args.output / "stratum_metrics.csv", index=False)
    overall = (
        metrics.groupby("model", as_index=False)
        .agg(
            n_datasets=("Dataset", "count"),
            pearson=("pearson", "mean"),
            spearman=("spearman", "mean"),
            cosine=("cosine", "mean"),
            standardized_rmse=("standardized_rmse", "mean"),
            topk_sign_accuracy=("topk_sign_accuracy", "mean"),
            topk_auprc=("topk_auprc", "mean"),
        )
    )
    overall.to_csv(args.output / "overall_metrics.csv", index=False)
    if "rna_target_engaged" in metrics:
        engaged = (
            metrics[metrics["rna_target_engaged"]]
            .groupby("model", as_index=False)
            .agg(
                n_datasets=("Dataset", "count"),
                pearson=("pearson", "mean"),
                spearman=("spearman", "mean"),
                cosine=("cosine", "mean"),
                standardized_rmse=("standardized_rmse", "mean"),
                topk_sign_accuracy=("topk_sign_accuracy", "mean"),
                topk_auprc=("topk_auprc", "mean"),
            )
        )
        engaged.to_csv(args.output / "rna_target_engaged_sensitivity.csv", index=False)
    contract = {
        "status": "pilot_external_bulk_evaluation_complete",
        "target_responses_used_for_training_or_selection": False,
        "target_scale_calibration": False,
        "primary_interpretation": "shape/rank agreement; raw RMSE is not compared across assay types",
        "pilot_is_inferential": False,
        "n_datasets": int(metrics["Dataset"].nunique()),
        "n_models": int(metrics["model"].nunique()),
        "n_rna_target_engaged_datasets": (
            int(metrics.loc[metrics["rna_target_engaged"], "Dataset"].nunique())
            if "rna_target_engaged" in metrics
            else None
        ),
    }
    (args.output / "evaluation_contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    print(overall.to_string(index=False))


def formal_evaluate_panel(args: argparse.Namespace) -> None:
    """Run the frozen full-panel analysis with paired inference and retrieval."""
    manifest = pd.read_csv(args.manifest).reset_index(drop=True)
    if manifest["Dataset"].duplicated().any():
        raise ValueError("formal manifest contains duplicate Dataset identifiers")
    pair_counts = manifest.groupby(["method", "pbgene"])["model_context"].agg(
        ["count", "nunique"]
    )
    if not ((pair_counts["count"] == 2) & (pair_counts["nunique"] == 2)).all():
        raise ValueError("every formal perturbation block must contain both contexts exactly once")
    models: dict[str, tuple[list[str], list[str], list[str], np.ndarray]] = {}
    for item in args.predictions:
        name, raw_path = item.split("=", 1)
        models[name] = _prediction_cube(Path(raw_path))
    if args.primary_model not in models:
        raise ValueError(f"primary model {args.primary_model!r} is absent from --predictions")
    missing_comparators = sorted(set(args.comparators) - set(models))
    if missing_comparators:
        raise ValueError(f"comparators absent from --predictions: {missing_comparators}")
    reference_genes = next(iter(models.values()))[2]
    prediction_protocol = None
    protocol_path = getattr(args, 'prediction_protocol', None)
    if protocol_path is not None:
        prediction_protocol = json.loads(Path(protocol_path).read_text(encoding='utf-8'))
        joint_ood=prediction_protocol.get('generalization_regime','joint')!='context_only'
        if prediction_protocol.get('target_context_responses_used_for_fit') is not False:
            raise ValueError('OOD evaluation requires explicit target-context response exclusion')
        if joint_ood and prediction_protocol.get('source_test_responses_used_for_fit') is not False:
            raise ValueError('joint OOD requires source-test response exclusion')
        held = set(prediction_protocol['held_out_genes'])
        if joint_ood and held & set(prediction_protocol['training_perturbations']):
            raise ValueError('joint-OOD training and test perturbations overlap')
        if not set(manifest.pbgene.astype(str)) <= held:
            raise ValueError('evaluation manifest includes perturbations outside the held-out protocol')
        for fold in prediction_protocol['folds']:
            if fold['target'] in fold['sources']:
                raise ValueError('target context present in response-training sources')
        if joint_ood and args.source_effects is not None:
            raise ValueError('true held-out source responses cannot define source Top-k in joint OOD')
    if any(model[2] != reference_genes for model in models.values()):
        raise ValueError("frozen prediction archives have different gene axes")
    gene_lookup = {gene: index for index, gene in enumerate(reference_genes)}
    n_conditions, n_genes = len(manifest), len(reference_genes)
    truth_matrix = np.full((n_conditions, n_genes), np.nan, dtype=float)
    predictions = {
        model_name: np.full((n_conditions, n_genes), np.nan, dtype=float)
        for model_name in models
    }
    overlap_counts = np.zeros(n_conditions, dtype=int)
    for row_index, record in enumerate(manifest.to_dict(orient="records")):
        dataset = str(record["Dataset"])
        result = pd.read_csv(args.deseq / f"{dataset}_deseq2.csv.gz")
        if prediction_protocol is not None:
            # Strict-OOD archives use uppercase symbols on their gene axes.
            result['gene_name'] = result['gene_name'].str.upper()
        gene_result = (
            result.dropna(subset=["gene_name", "log2FoldChange"])
            .sort_values("baseMean", ascending=False)
            .drop_duplicates("gene_name")
            .set_index("gene_name")
        )
        overlap = [gene for gene in reference_genes if gene in gene_result.index]
        if len(overlap) < args.min_overlap:
            raise ValueError(f"{dataset}: only {len(overlap)} of {n_genes} model genes overlap")
        overlap_indices = np.asarray([gene_lookup[gene] for gene in overlap], dtype=int)
        truth_matrix[row_index, overlap_indices] = gene_result.loc[
            overlap, "log2FoldChange"
        ].to_numpy(dtype=float)
        overlap_counts[row_index] = len(overlap)
        for model_name, (contexts, perturbations, _, cube) in models.items():
            try:
                context_index = contexts.index(str(record["model_context"]))
                perturbation_index = perturbations.index(str(record["pbgene"]))
            except ValueError as exc:
                raise ValueError(
                    f"{dataset}: frozen {model_name} lacks context or perturbation"
                ) from exc
            predictions[model_name][row_index] = cube[context_index, perturbation_index]

    strata = list(zip(manifest["method"].astype(str), manifest["model_context"].astype(str)))
    reference_scores = {
        model_name: _reference_centered_scores(truth_matrix, matrix, strata)
        for model_name, matrix in predictions.items()
    }
    rows: list[dict[str, object]] = []
    for row_index, record in enumerate(manifest.to_dict(orient="records")):
        keep = np.isfinite(truth_matrix[row_index])
        truth = truth_matrix[row_index, keep]
        for model_name, matrix in predictions.items():
            prediction = matrix[row_index, keep]
            for top_k in args.top_ks:
                rows.append(
                    {
                        "Dataset": str(record["Dataset"]),
                        "pbgene": str(record["pbgene"]),
                        "model_context": str(record["model_context"]),
                        "method": str(record["method"]),
                        "model": model_name,
                        "top_k": int(top_k),
                        "n_overlap_genes": int(overlap_counts[row_index]),
                        "reference_centered_pearson": float(reference_scores[model_name][row_index]),
                        **_condition_metrics(truth, prediction, int(top_k)),
                    }
                )
    metrics = pd.DataFrame(rows)
    if args.qc is not None:
        qc = pd.read_csv(args.qc)[
            ["Dataset", "target_log2_fold_change", "target_padj"]
        ]
        metrics = metrics.merge(qc, on="Dataset", how="left", validate="many_to_one")
        metrics["rna_target_engaged"] = (
            metrics["target_log2_fold_change"].lt(0)
            & metrics["target_padj"].lt(0.1)
        )
    args.output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.output / "condition_metrics_topk.csv", index=False)

    metric_names = [
        "reference_centered_pearson",
        "pearson",
        "spearman",
        "cosine",
        "standardized_rmse",
        "topk_sign_accuracy",
        "topk_auprc",
    ]
    aggregate = (
        metrics.groupby(["model", "method", "model_context", "top_k"], as_index=False)
        .agg(n_datasets=("Dataset", "count"), **{name: (name, "mean") for name in metric_names})
    )
    aggregate.to_csv(args.output / "stratum_metrics_topk.csv", index=False)
    study_mean = (
        metrics.groupby(["model", "top_k"], as_index=False)
        .agg(n_datasets=("Dataset", "count"), **{name: (name, "mean") for name in metric_names})
    )
    study_mean.to_csv(args.output / "overall_study_mean_topk.csv", index=False)
    stratum_macro = (
        aggregate.groupby(["model", "top_k"], as_index=False)
        .agg(n_strata=("method", "count"), **{name: (name, "mean") for name in metric_names})
    )
    stratum_macro.to_csv(args.output / "overall_stratum_macro_topk.csv", index=False)

    primary_metrics = metrics[metrics["top_k"].eq(args.bootstrap_top_k)].copy()
    if primary_metrics.empty:
        raise ValueError(
            f"bootstrap top-k {args.bootstrap_top_k} is absent from --top-ks {args.top_ks}"
        )
    bootstrap = _paired_block_bootstrap(
        primary_metrics,
        args.primary_model,
        args.comparators,
        metric_names,
        args.bootstrap_replicates,
        args.bootstrap_seed,
        joint_gene_resampling=prediction_protocol is not None,
    )
    bootstrap.to_csv(args.output / "paired_perturbation_block_bootstrap.csv", index=False)

    retrieval_rows: list[dict[str, object]] = []
    for (modality, context), frame in manifest.groupby(["method", "model_context"]):
        indices = frame.index.to_numpy(dtype=int)
        common = np.all(np.isfinite(truth_matrix[indices]), axis=0)
        if int(common.sum()) < args.min_overlap:
            raise ValueError(
                f"{modality}/{context}: only {int(common.sum())} genes shared by all studies"
            )
        truth = truth_matrix[indices][:, common]
        for model_name, matrix in predictions.items():
            score_matrix = _pairwise_response_correlation(truth, matrix[indices][:, common])
            retrieval_rows.append(
                {
                    "model": model_name,
                    "method": modality,
                    "model_context": context,
                    "n_common_genes": int(common.sum()),
                    **_retrieval_metrics(score_matrix),
                }
            )
    retrieval = pd.DataFrame(retrieval_rows)
    retrieval.to_csv(args.output / "perturbation_retrieval.csv", index=False)

    if args.source_effects is not None:
        source_lookup = _source_effect_lookup(args.source_effects, reference_genes)
        source_contexts = sorted({context for context, _ in source_lookup})
        source_rows: list[dict[str, object]] = []
        for row_index, record in enumerate(manifest.to_dict(orient="records")):
            target_context = str(record["model_context"])
            perturbation = str(record["pbgene"])
            vectors = [
                source_lookup[(context, perturbation)]
                for context in source_contexts
                if context != target_context and (context, perturbation) in source_lookup
            ]
            if len(vectors) != 3:
                raise ValueError(
                    f"{perturbation}/{target_context}: expected three source response vectors, "
                    f"found {len(vectors)}"
                )
            source_score = np.mean(np.abs(np.stack(vectors)), axis=0)
            for top_k in args.source_top_ks:
                selected = np.argsort(-source_score, kind="stable")[: int(top_k)]
                selected = selected[np.isfinite(truth_matrix[row_index, selected])]
                truth = truth_matrix[row_index, selected]
                for model_name, matrix in predictions.items():
                    prediction = matrix[row_index, selected]
                    denominator = np.linalg.norm(truth) * np.linalg.norm(prediction)
                    source_rows.append(
                        {
                            "Dataset": str(record["Dataset"]),
                            "pbgene": perturbation,
                            "model_context": target_context,
                            "method": str(record["method"]),
                            "model": model_name,
                            "source_top_k": int(top_k),
                            "n_evaluated_genes": int(len(selected)),
                            "pearson": _safe_corr(truth, prediction),
                            "spearman": _safe_corr(truth, prediction, rank=True),
                            "cosine": (
                                float(np.dot(truth, prediction) / denominator)
                                if denominator > 0
                                else math.nan
                            ),
                            "standardized_rmse": float(
                                np.sqrt(np.mean((_zscore(truth) - _zscore(prediction)) ** 2))
                            ),
                            "sign_accuracy": float(
                                np.mean(np.sign(truth) == np.sign(prediction))
                            ),
                        }
                    )
        source_metrics = pd.DataFrame(source_rows)
        source_metrics.to_csv(args.output / "source_selected_condition_metrics.csv", index=False)
        source_metric_names = [
            "pearson",
            "spearman",
            "cosine",
            "standardized_rmse",
            "sign_accuracy",
        ]
        source_strata = (
            source_metrics.groupby(
                ["model", "method", "model_context", "source_top_k"], as_index=False
            )
            .agg(
                n_datasets=("Dataset", "count"),
                **{name: (name, "mean") for name in source_metric_names},
            )
        )
        source_strata.to_csv(args.output / "source_selected_stratum_metrics.csv", index=False)
        source_macro = (
            source_strata.groupby(["model", "source_top_k"], as_index=False)
            .agg(
                n_strata=("method", "count"),
                **{name: (name, "mean") for name in source_metric_names},
            )
        )
        source_macro.to_csv(args.output / "source_selected_stratum_macro.csv", index=False)
        source_bootstrap_frames = []
        for top_k in args.source_top_ks:
            frame = _paired_block_bootstrap(
                source_metrics[source_metrics["source_top_k"].eq(int(top_k))],
                args.primary_model,
                args.comparators,
                source_metric_names,
                args.bootstrap_replicates,
                args.bootstrap_seed + int(top_k),
            )
            frame.insert(0, "source_top_k", int(top_k))
            source_bootstrap_frames.append(frame)
        pd.concat(source_bootstrap_frames, ignore_index=True).to_csv(
            args.output / "source_selected_paired_bootstrap.csv", index=False
        )

    if "rna_target_engaged" in metrics:
        sensitivity = (
            metrics[metrics["rna_target_engaged"]]
            .groupby(["model", "method", "model_context", "top_k"], as_index=False)
            .agg(n_datasets=("Dataset", "count"), **{name: (name, "mean") for name in metric_names})
        )
        sensitivity.to_csv(args.output / "rna_target_engaged_sensitivity_topk.csv", index=False)

    contract = {
        "status": "formal_external_bulk_evaluation_complete",
        "n_datasets": int(manifest["Dataset"].nunique()),
        "n_perturbations": int(manifest["pbgene"].nunique()),
        "n_models": len(models),
        "modalities_are_primary_strata": True,
        "target_responses_used_for_training_or_selection": False,
        "target_scale_calibration": False,
        "raw_rmse_reported": False,
        "reference_centered_metric": (
            "Systema-style sensitivity after within-condition standardization; not official Systema"
        ),
        "bootstrap_unit": "perturbation gene with both contexts retained",
        "bootstrap_replicates": args.bootstrap_replicates,
        "bootstrap_seed": args.bootstrap_seed,
        "top_ks": args.top_ks,
        "source_selected_top_ks": (
            args.source_top_ks if args.source_effects is not None else None
        ),
        "source_selection_uses_external_target_response": False,
        "primary_interpretation": prediction_protocol['task'] if prediction_protocol is not None else (
            "independent cross-assay validation in model-covered HepG2/K562 contexts; "
            "not unseen-context or joint-OOD validation"
        ),
    }
    if prediction_protocol is not None:
        contract['prediction_protocol'] = str(protocol_path)
        contract['source_test_perturbation_responses_used_for_training'] = prediction_protocol['source_test_responses_used_for_fit']
        contract['generalization_regime'] = prediction_protocol.get('generalization_regime','joint')
        contract['target_context_response_training'] = False
        contract['bootstrap_unit'] = 'unique perturbation gene; all contexts and all assay modalities retained jointly; conditional on observed controls'
        contract['context_novelty_scope'] = 'each scored cell line excluded from this fold response fitting; this is not a claim of a cell identity absent from the full benchmark repository'
    (args.output / "formal_evaluation_contract.json").write_text(
        json.dumps(contract, indent=2), encoding="utf-8"
    )
    print(
        stratum_macro[stratum_macro["top_k"].eq(args.bootstrap_top_k)].to_string(index=False)
    )


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    subparsers = root.add_subparsers(dest="command", required=True)

    manifest = subparsers.add_parser("manifest")
    manifest.add_argument("--shrna-candidates", required=True, type=Path)
    manifest.add_argument("--knockout-candidates", required=True, type=Path)
    manifest.add_argument("--predictions", required=True, type=Path)
    manifest.add_argument("--record", required=True, type=Path)
    manifest.add_argument("--output", required=True, type=Path)
    manifest.add_argument("--genes-per-modality", type=int, default=5)
    manifest.add_argument(
        "--all-common",
        action="store_true",
        help="Select every model-covered gene paired across HepG2 and K562 within each modality.",
    )
    manifest.add_argument("--min-samples", type=int, default=4)
    manifest.set_defaults(func=build_manifest)

    extract = subparsers.add_parser("extract")
    extract.add_argument("--manifest", required=True, type=Path)
    extract.add_argument("--archives", required=True, type=Path)
    extract.add_argument("--sha256s", required=True, type=Path)
    extract.add_argument("--output", required=True, type=Path)
    extract.set_defaults(func=extract_selected)

    download = subparsers.add_parser("download")
    download.add_argument("--manifest", required=True, type=Path)
    download.add_argument("--record", required=True, type=Path)
    download.add_argument("--sha256s", required=True, type=Path)
    download.add_argument("--output", required=True, type=Path)
    download.add_argument("--connections", type=int, default=8)
    download.add_argument("--retries", type=int, default=5)
    download.set_defaults(func=download_archives)

    deseq = subparsers.add_parser("deseq")
    deseq.add_argument("--manifest", required=True, type=Path)
    deseq.add_argument("--extracted", required=True, type=Path)
    deseq.add_argument("--metadata-zip", required=True, type=Path)
    deseq.add_argument("--output", required=True, type=Path)
    deseq.add_argument("--n-cpus", type=int, default=1)
    deseq.add_argument(
        "--dataset-workers",
        type=int,
        default=1,
        help="Number of independent studies processed concurrently.",
    )
    deseq.set_defaults(func=deseq_panel)

    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--manifest", required=True, type=Path)
    evaluate.add_argument("--deseq", required=True, type=Path)
    evaluate.add_argument("--qc", type=Path)
    evaluate.add_argument("--predictions", required=True, action="append")
    evaluate.add_argument("--output", required=True, type=Path)
    evaluate.add_argument("--top-k", type=int, default=100)
    evaluate.add_argument("--min-overlap", type=int, default=1500)
    evaluate.set_defaults(func=evaluate_panel)

    formal_evaluate = subparsers.add_parser("formal-evaluate")
    formal_evaluate.add_argument("--manifest", required=True, type=Path)
    formal_evaluate.add_argument("--deseq", required=True, type=Path)
    formal_evaluate.add_argument("--qc", type=Path)
    formal_evaluate.add_argument("--predictions", required=True, action="append")
    formal_evaluate.add_argument("--output", required=True, type=Path)
    formal_evaluate.add_argument("--top-ks", type=int, nargs="+", default=[50, 100, 200])
    formal_evaluate.add_argument("--source-effects", type=Path)
    formal_evaluate.add_argument("--prediction-protocol", type=Path,
        help='Verify explicit perturbation/context training exclusion for strict joint-OOD predictions.')
    formal_evaluate.add_argument(
        "--source-top-ks", type=int, nargs="+", default=[20, 50, 100, 200]
    )
    formal_evaluate.add_argument("--bootstrap-top-k", type=int, default=100)
    formal_evaluate.add_argument("--min-overlap", type=int, default=1500)
    formal_evaluate.add_argument("--bootstrap-replicates", type=int, default=20000)
    formal_evaluate.add_argument("--bootstrap-seed", type=int, default=20261029)
    formal_evaluate.add_argument("--primary-model", default="proposed")
    formal_evaluate.add_argument("--comparators", nargs="+", default=["ridge", "source_copy"])
    formal_evaluate.set_defaults(func=formal_evaluate_panel)
    return root


def main() -> None:
    args = parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
