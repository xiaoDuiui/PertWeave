# Benchmark reproduction

Commands below use PowerShell from the repository directory, with `$py` set as in the [installation guide](../README.md). Use a new output directory for each run.

## Input files

- **Response panel** (`.npz`). `effects` has one row per condition and one column per gene. `contexts` and `perturbations` identify the rows, and `genes` identifies the columns. `controls` contains one unperturbed profile per context in the same gene order. `control_contexts` identifies the control rows. Each context needs exactly one response for each retained perturbation.
- **Descriptor panel** (`.npz`). `perturbations` identifies rows of `profiles`, a perturbation-by-feature matrix. In the paper the features are DepMap CRISPR gene-effect profiles across reference models. The matching and extraction utility reads `CRISPRGeneEffect.csv`. Use the frozen input or verify the downloaded CSV against the source fingerprint below for numerical reproduction.
- **Feng metadata**. Use `00_raw_data_id_mapping.csv` from the authors’ data release. The workflow uses its targeted-screen clone labels to assign all clones from a given donor to the same outer fold.
- **GPSAdb metadata and targets**. [The 162-contrast index](../config/gpsadb_contrasts.csv) records public contrast IDs and their archive locations. Obtain the accompanying metadata ZIP and checksum list from the [versioned GPSAdb archive](https://doi.org/10.5281/zenodo.23585244). The processed outcome files used for scoring are generated separately.

## Prepare the response panels

### Four CRISPRi cell lines

The frozen benchmark used the [scPertEval normalized complete AnnData files](https://github.com/Virtual-Cell-Research-Community/scPertEval/blob/main/docs/user-guide/datasets.md). Download `replogle22k562_processed_complete.h5ad`, `replogle22rpe1_processed_complete.h5ad`, `nadig25hepg2_processed_complete.h5ad` and `nadig25jurkat_processed_complete.h5ad`. The originating screens are documented in [Replogle et al. data](https://doi.org/10.6084/m9.figshare.20029387) and [GEO GSE264667](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264667).

```powershell
$screen = @{
  K562 = "replogle22k562"
  RPE1 = "replogle22rpe1"
  HepG2 = "nadig25hepg2"
  Jurkat = "nadig25jurkat"
}
foreach ($context in @("K562", "RPE1", "HepG2", "Jurkat")) {
  & $py src/h5ad_to_moments.py --input "data/$($screen[$context])_processed_complete.h5ad" --output "data/moments/$($context.ToLowerInvariant()).npz"
}
& $py src/benchmark.py from-moments --moments K562=data/moments/k562.npz RPE1=data/moments/rpe1.npz HepG2=data/moments/hepg2.npz Jurkat=data/moments/jurkat.npz --control control --input-scale log1p_mean_delta --min-cells 30 --clip 5 --top-control-genes 2000 --strict-shared --output data/primary.npz
```

The panel contains 1,264 shared interventions across four contexts and 2,000 genes. The matched comparison uses the 1,206 perturbations listed in `config/primary_perturbations.json`. The frozen input-file SHA-256 is `b293d2401f27371bc4e3e07cfea478f1c55c8d28304c77b3145b55bab552329c`. For an array-by-array comparison with the frozen archive, use `src/audit_effect_panel_reconstruction.py`. That audit expects lowercase moment filenames.

### Feng targeted iPSC screen

Obtain `TargetedScreen_LFC_byGene-perLine.tsv.gz` and `00_raw_data_id_mapping.csv` from the [Feng processed-data record](https://doi.org/10.6084/m9.figshare.26819743). The [targeted count matrices](https://doi.org/10.6084/m9.figshare.27989294) are a separate input for single-cell model adaptations.

```powershell
& $py src/audit_feng2026_lfc.py --input data/TargetedScreen_LFC_byGene-perLine.tsv.gz --output data/feng_lfc_audit.json
& $py src/convert_feng2026_lfc.py --input data/TargetedScreen_LFC_byGene-perLine.tsv.gz --audit data/feng_lfc_audit.json --output data/feng.npz --manifest data/feng_manifest.json --n-genes 2000
```

The balanced panel contains 19 clones, 10 donors and 279 interventions before descriptor matching. The observed benchmark keeps 272 interventions after matching.

### Extract descriptors

Obtain the gene-effect file from the [DepMap data portal](https://depmap.org/portal/data_page/). The source CSV used for the frozen profiles has SHA-256 `e610a4cefb13a82b5b256b47eb08b63ff14843f8dbd0fb164bc0a32688e5b89e`. Its release quarter could not be verified from the local export. A newer release may change coverage and therefore the joint split.

```powershell
& $py src/extract_depmap_profiles.py --csv data/CRISPRGeneEffect.csv --panels data/primary.npz data/feng.npz --output data/descriptors.npz --report data/descriptor_report.json
```

## Run the workflows

### Source-observed four-context benchmark

For the paper’s five frozen bilinear fits with nested refinement, use the corresponding per-seed transport configurations.

```powershell
foreach ($seed in 20260924..20260928) {
  & $py src/source_response_manifold_filter_loco.py --panel data/primary.npz --common-perturbations config/primary_perturbations.json --selection "config/primary_transport_${seed}.json" --seed $seed --response-ranks 32,64,128 --protected-top-k 0,20,50,100,200 --shrinkages 0,0.05,0.1,0.25 --deg-tolerance 0 --output "runs/primary_${seed}/metrics.json" --predictions "runs/primary_${seed}/predictions.npz"
}
```

The full-model key is `manifold_filtered`. For the nested transport-family check, run the command from the README with the real panel, omitting the demo perturbation manifest and the reduced bootstrap count.

### Joint perturbation–context holdout

Split seed 42 reserves 30% of the descriptor-covered interventions, 362 held out and 844 retained in the frozen panel. Every held-out intervention is excluded from all source-response training sets. The completion run uses three initializations. To examine alternative partitions, repeat with split seeds 7, 19, 73 and 101 in fresh output directories. The robustness runs used model seed 20261002 and one initialization per partition. Check the resulting test identifiers against [the five frozen partitions](../config/primary_joint_holdouts.json).

```powershell
& $py src/innovation2_double_unseen_mlp.py --panel data/primary.npz --depmap data/descriptors.npz --output runs/joint42/completion.json --predictions runs/joint42/completion.npz --split-seed 42 --model-seeds 3 --seed 20260926 --device cuda
& $py src/apply_response_manifold_joint_ood.py --panel data/primary.npz --descriptors data/descriptors.npz --predictions runs/joint42/completion.npz --output runs/joint42/refinement.json --predictions-output runs/joint42/refined.npz
```

Use the `per_seed` records for the paper’s mean and sample standard deviation across fits. The `ensemble` record scores the averaged prediction tensor. Use `--device cpu` where CUDA is unavailable. Exact floating-point replay depends on the PyTorch build and hardware.

### Feng leave-one-donor-out

```powershell
foreach ($seed in 20261101..20261105) {
  & $py src/response_supervised_transport_search.py --dataset feng --panel data/feng.npz --descriptors data/descriptors.npz --donor-metadata data/00_raw_data_id_mapping.csv --seed $seed --output "runs/feng_${seed}"
  & $py src/score_observed.py --run "runs/feng_${seed}" --output "runs/feng_${seed}/six_endpoints.json"
}
```

Use `six_endpoints.json` for the donor-macro endpoints. It averages clones within donor, then donors equally. The search script’s `results.json` also keeps the clone-weighted summary and the per-fold transport choices. `selected` is PertWeave and `source_copy` is direct source transfer.

### GPSAdb cross-assay evaluation

The observed-response run fits on the CRISPRi source panel. The bulk outcomes enter only at scoring. Recreate the bulk contrasts in a separate environment because the frozen PyDESeq2 version requires NumPy 2. Place the ZIP archives named in the contrast index under `data/gpsadb/archives`.

```powershell
& $py src/response_supervised_transport_search.py --dataset primary --panel data/primary.npz --primary-all-output --seed 20261101 --output runs/gpsadb_observed
& $py src/score_observed.py --run runs/gpsadb_observed --output runs/gpsadb_observed/six_endpoints.json --export-predictions runs/gpsadb_predictions
python -m venv .venv-bulk
$bulk = ".\.venv-bulk\Scripts\python.exe"
& $bulk -m pip install -r requirements-bulk.txt
& $bulk src/gpsadb_external_validation.py extract --manifest config/gpsadb_contrasts.csv --archives data/gpsadb/archives --sha256s data/gpsadb/SHA256SUMS --output data/gpsadb/extracted
& $bulk src/gpsadb_external_validation.py deseq --manifest config/gpsadb_contrasts.csv --extracted data/gpsadb/extracted --metadata-zip data/gpsadb/GPSAdb-2026.10.22-metadata.zip --output data/gpsadb/deseq2
& $bulk src/gpsadb_external_validation.py formal-evaluate --manifest config/gpsadb_contrasts.csv --deseq data/gpsadb/deseq2 --predictions proposed=runs/gpsadb_predictions/selected.npz --predictions source_copy=runs/gpsadb_predictions/source_copy.npz --source-effects data/primary.npz --primary-model proposed --comparators source_copy --bootstrap-seed 20261103 --output runs/gpsadb_scores
```

For the separate strict joint-holdout prediction, run the following command. Use the emitted `evaluation_manifest.csv` and `protocol.json` in the scorer’s `--manifest` and `--prediction-protocol` arguments, and substitute the new predictions. The strict prediction workflow uses the contrast identifiers to define held-out perturbations.

```powershell
& $py src/gpsadb_strict_joint_ood.py --panel data/primary.npz --descriptors data/descriptors.npz --manifest config/gpsadb_contrasts.csv --output runs/gpsadb_joint
```

## Scope and verification

Model outputs are condition-level transcriptional effects in the selected gene panel. The package contains the PertWeave benchmark workflows, core ablation implementation and source-copy reference. The independent deep-model configurations, their checkpoints, frozen input objects and final figure assets require separate archiving to reproduce the entire manuscript.

The release was checked on Python 3.11 with NumPy 1.26.4, SciPy 1.17.1, pandas 2.3.3, scikit-learn 1.8.0 and PyTorch 2.11.0. Run the unit checks with `python -m pip install pytest` and `python -m pytest -q tests` inside the environment.
