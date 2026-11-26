"""Stream a normalized AnnData file into lean condition-level first moments."""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--perturbation-key", default="perturbation")
    parser.add_argument("--chunk-size", type=int, default=4096)
    args = parser.parse_args()

    data = ad.read_h5ad(args.input, backed="r")
    labels = data.obs[args.perturbation_key].astype(str).to_numpy()
    groups = np.asarray(sorted(np.unique(labels)), dtype=str)
    group_to_index = {name: index for index, name in enumerate(groups)}
    sums = np.zeros((len(groups), data.n_vars), dtype=np.float64)
    counts = np.zeros(len(groups), dtype=np.int64)

    for start in range(0, data.n_obs, args.chunk_size):
        stop = min(start + args.chunk_size, data.n_obs)
        matrix = data.X[start:stop]
        matrix = sp.csr_matrix(matrix) if not sp.issparse(matrix) else matrix.tocsr()
        chunk_labels = labels[start:stop]
        for group in np.unique(chunk_labels):
            index = group_to_index[group]
            subset = matrix[chunk_labels == group]
            sums[index] += np.asarray(subset.sum(axis=0)).ravel()
            counts[index] += subset.shape[0]
        if start == 0 or stop == data.n_obs or (start // args.chunk_size) % 25 == 0:
            print(f"rows {start}:{stop}/{data.n_obs}", flush=True)

    genes = np.asarray(data.var_names.astype(str), dtype=str)
    data.file.close()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        groups=groups,
        genes=genes,
        sums=sums,
        counts=counts,
        input_scale=np.asarray("log1p_normalized"),
    )
    print(f"saved {output} groups={len(groups)} genes={len(genes)}", flush=True)


if __name__ == "__main__":
    main()
