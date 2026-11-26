# PertWeave

**Predicting transcriptional responses to genetic perturbations in unseen cellular contexts**

PertWeave predicts condition-level changes in gene expression relative to matched controls. It uses perturbation responses measured in source contexts and control expression from the target context. If a perturbation has no measured source response, its functional descriptors are used to estimate source responses before adapting them to the target.

1. **Shared–specific response decomposition (SSRD)** separates the across-source mean from context-dependent departures.
2. **Perturbation-aware bilinear transport (PBT)** estimates a target departure by combining coordinates derived from controls with perturbation-specific slopes.
3. **Effect-preserving adaptive refinement (EPAR)** uses source-only validation to select the transport estimate and regularizes the response while retaining selected strong effects.

The evaluation workflows cover leave-one-context-out prediction on four CRISPRi screens, joint perturbation–context holdout, leave-one-donor-out prediction in Feng iPSCs and cross-assay evaluation against a fixed GPSAdb contrast panel. Target perturbed profiles enter evaluation only.

## Install

Use Python 3.11. On Windows PowerShell, create a virtual environment and invoke its Python directly.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
```

On Linux or macOS, run `python3.11 -m venv .venv`, then use `./.venv/bin/python` in the commands below. CPU execution is sufficient for the example. Install the PyTorch build appropriate for your GPU if running larger completion experiments with CUDA.

## Run an example

The example creates synthetic data and runs the same observed-response implementation used for benchmark inputs.

```powershell
& $py examples/make_demo_inputs.py --output data/demo
& $py src/response_supervised_transport_search.py --dataset primary --panel data/demo/panel.npz --common-perturbations data/demo/perturbations.json --bootstrap 100 --output runs/demo_observed
& $py src/score_observed.py --run runs/demo_observed --output runs/demo_observed/six_endpoints.json
```

`results.json` records the source-only choices and outer-fold metrics. `six_endpoints.json` reports RMSE, Pearson, Systema, DEG AUPRC, Source Top-50 Pearson and AP100. The synthetic example checks that the workflow runs.

## Reproduce the benchmark workflows

See [data preparation and experiment commands](docs/reproduction.md) for exact input schemas, data sources, seed settings and the source/target split for each workflow.

- `src/` — model, preprocessing, evaluation and ablation code.
- `config/` — matched primary perturbation identifiers, frozen transport settings and the public GPSAdb contrast index.
- `examples/` — synthetic data generator.
- `tests/` — checks for the joint split and protected refinement.

Public data are obtained from their own repositories. Benchmark matrices, trained weights, prediction archives and third-party model code are separate inputs. Reproducing all paper tables and figures also requires the matched comparator runs and their evaluation outputs. The [reproduction guide](docs/reproduction.md) identifies what each available command produces.

## Citation and license

Cite the PertWeave manuscript when using this work. Bibliographic details will be added when available. Third-party resources retain their original terms. The license for the PertWeave source code is pending author confirmation.
