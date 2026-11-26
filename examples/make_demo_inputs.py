"""Write a small synthetic balanced input panel and genetic descriptors."""

from pathlib import Path
import argparse
import json

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(2601)
    contexts = np.array(["HepG2", "Jurkat", "K562", "RPE1"])
    perturbations = np.array([f"PERT{i:03}" for i in range(48)])
    genes = np.array([f"GENE{i:03}" for i in range(128)])
    descriptors = rng.normal(size=(len(perturbations), 12))
    coordinates = rng.normal(size=(len(contexts), 2))
    controls = 3 + coordinates @ rng.normal(scale=0.20, size=(2, len(genes)))
    shared = descriptors @ rng.normal(scale=0.08, size=(12, len(genes)))
    slopes = np.einsum("pd,dkg->pkg", descriptors, rng.normal(scale=0.03, size=(12, 2, len(genes))))
    effects = shared + np.einsum("ck,pkg->cpg", coordinates, slopes)
    effects += rng.normal(scale=0.03, size=effects.shape)
    np.savez_compressed(
        args.output / "panel.npz",
        effects=effects.reshape(-1, len(genes)),
        contexts=np.repeat(contexts, len(perturbations)),
        perturbations=np.tile(perturbations, len(contexts)),
        genes=genes,
        controls=controls,
        control_contexts=contexts,
    )
    np.savez_compressed(
        args.output / "descriptors.npz", perturbations=perturbations, profiles=descriptors
    )
    (args.output / "perturbations.json").write_text(
        json.dumps({"common_perturbations": perturbations.tolist()}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
