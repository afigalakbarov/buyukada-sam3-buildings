# Zero-shot building outline extraction with SAM 3 from off-nadir WorldView-2 imagery (Büyükada, Istanbul)

This repository contains the code, parameter files and result tables that accompany the manuscript

> Alakbarov, A., Bayburt, S., Büyükdemircioğlu, M., Hofmann, P., Büyüksalih, G., [Cem SURNAME] (2026). *Zero-Shot Building Outline Extraction with SAM 3 from Off-Nadir WorldView-2 Imagery: Tiling, Post-Processing Trade-Offs and Displacement-Aware Evaluation on Büyükada Island, Istanbul.* Manuscript submitted for publication.

The workflow applies the text-prompted Segment Anything Model 3 (SAM 3) without fine-tuning to a pan-sharpened WorldView-2 scene (0.5 m, 29.5° off-nadir) and evaluates every processing stage against municipal reference footprints on a common 1 m grid.

## Workflow

| Step | Script | Output |
|---|---|---|
| Environment check | `extraction/00_env_check.py` | `versions.txt`, `pip_freeze.txt` |
| Tiling: 1,008 px macro-tiles (25% overlap) and 252 px micro-tiles (50% overlap) | `extraction/01_tile.py` | tile folders and tile index |
| SAM 3 inference, prompt "house", confidence threshold 0.55 | `extraction/02_sam3_batch.py` | raw masks as polygons (GeoPackage) |
| Merging: score-ordered non-maximum suppression (IoU ≥ 0.5) and dissolve (intersection ≥ 30% of the smaller polygon) | `extraction/03_merge_nms.py` | Stage 2 and Stage 3 |
| Object-level shadow filter (shadow fraction ≥ 0.60); evaluated in the ablation, not used in the final product | `extraction/04_shadow_filter.py` | Stage 4 |
| Regularization with Building-Regulariser 0.2.4 | `extraction/05_regularize.py` | Stage 5 (2.0 m, orthogonal) and the final product (1.0 m, 45° edges allowed) |
| Accuracy assessment: pixel, boundary and object level | `evaluation/06_evaluate.py`, `evaluation/evalcore.py` | `eval_*_summary.json`, `eval_*_objects.csv` |
| Extended analyses: displacement-aware evaluation, stratified detection rates, spatial block bootstrap, sensitivity analyses, Random Forest baseline, figures | `evaluation/extended/` | tables and figures of the manuscript |

`extraction/run_all.bat` runs all steps in order on Windows; the same commands can be run one by one on any system. Regularization parameters of every run are stored in `config/` (`r_noshadow_t1_allow45_params.json` = final product).

## Installation

Python 3.13 and a CUDA-capable GPU (tested on an NVIDIA GeForce RTX 3050 Laptop GPU with 4 GB memory under Windows 11). Install PyTorch with CUDA support first (see pytorch.org), then:

```
pip install -r requirements.txt
```

The SAM 3 weights (`facebook/sam3`) are downloaded from Hugging Face on first use. The model is gated: request access on its Hugging Face page and log in with `huggingface-cli login`. Never store the access token in this repository. Exact package versions of the published run are listed in `environment/versions.txt` and `environment/pip_freeze.txt`.

## Data

The input data are not included in this repository:

- WorldView-2 scene of 14 April 2023 (commercial licence; available from the vendor).
- Building footprints and airborne LiDAR data of the Istanbul Metropolitan Municipality (available from the municipality on request).
- Shadow mask derived with the Shadow Detection Index (Shahi et al., 2014) from the WorldView-2 reflectance bands.

To run the workflow, place the RGB image (`Buyukada_8bit_RGB.tif`, 8-bit, EPSG:32635), the shadow mask and the reference footprints in `extraction/`, or adapt the file names at the top of `run_all.bat`.

## Results

`results/` contains the metrics reported in the manuscript (JSON), the processing logs of the SAM 3 runs and the extracted building outlines of the final product (`results/outlines/buyukada_sam3_building_outlines.gpkg`, 2,415 polygons, EPSG:32635); see `results/README.md`.

## Citation

If you use this code, please cite the article above and this software (see `CITATION.cff`; Zenodo DOI: [to be added after the first release]).

## License

The code is released under the MIT License (see `LICENSE`). The SAM 3 model weights are distributed by Meta under their own licence terms.
