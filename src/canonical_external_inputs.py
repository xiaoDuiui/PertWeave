"""Canonicalize identifiers without changing values for new external experiments."""
from dataclasses import replace
import numpy as np
from benchmark import load_dataset as load_original


def load_dataset(path):
    data=load_original(path)
    genes=np.char.upper(data.genes.astype(str))
    perts=np.char.upper(data.perturbations.astype(str))
    if len(set(genes))!=len(genes):
        raise ValueError("Case normalization collides on the gene axis")
    return replace(data,genes=genes,perturbations=perts)
