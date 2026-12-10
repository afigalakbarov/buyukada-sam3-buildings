# Results

## metrics/

| File | Content | Manuscript |
|---|---|---|
| `final_metrics_bina_verisi.json` | Pixel, boundary and object-level metrics of Stages 2–5 against the IMM building layer (2,922 buildings) | Table 1 |
| `ablation_all_refs.json` | Stage metrics against both reference layers (2021 building layer and 2017 layer) | Table 1 note |
| `bootstrap_ci_B200.json` | Spatial block bootstrap (200 m blocks, 2,000 replicates): confidence intervals of F1 and of differences between stages | Table 1, Section 5.1 |
| `son_kosum_final.json` | Final product and regularization variants without shadow filtering, with bootstrap intervals | Tables 1 and 6 |
| `final_product_eval.json` | Displacement tiers, offset regression, stratified detection rates and slope zones for the final product | Tables 2 and 3 |
| `son_kosum_sweep.json` | Confidence threshold 0.30–0.60 | Table 4 |
| `son_kosum_prompts.json` | Prompt comparison on 156 micro-tiles | Table 5 |
| `son_kosum_reg.json` | Regularization tolerance after shadow filtering | Table 6 |
| `rf_baseline.json` | Random Forest baseline | Table 1 |
| `NUMBERS_son_kosum.json` | Summary of the above as used in the manuscript text | Sections 5.1–5.4 |
| `eval_stage5_summary.json` | Output of `evaluation/06_evaluate.py` for Stage 5 | – |

## outlines/

`buyukada_sam3_building_outlines.gpkg`: building outlines of the final product (Stage 3 + regularization with a 1.0 m tolerance and 45° edges, no shadow filter; 2,415 polygons, WGS 84 / UTM zone 35N, EPSG:32635), extracted from the WorldView-2 scene of 14 April 2023.

## logs/

Processing logs of the SAM 3 runs (one row per tile: number of masks, processing time).
