@echo off
REM Buyukada SAM 3 workflow: all steps in order (see README.md).
REM Place the input files in this folder or adapt the file names below.
set IMG=Buyukada_8bit_RGB.tif
set MASK=SDI_shadow_mask.tif
set REF=reference_footprints.shp
set PROMPT=house
set CONF=0.55
set ORIGIN=677462.85 4527471.191

python 00_env_check.py
python 01_tile.py --image %IMG% --outdir tiles_macro --tile 1008 --overlap 252 --prefix macro
python 01_tile.py --image %IMG% --outdir tiles_micro --tile 252 --overlap 126 --prefix micro

REM Stage 1: full scene in a single pass
python 02_sam3_batch.py --full %IMG% --prompt %PROMPT% --conf %CONF% --out stage1_full.gpkg

REM Stages 2 and 3: macro-tiles, then macro- and micro-tiles merged
python 02_sam3_batch.py --tiles tiles_macro --prompt %PROMPT% --conf %CONF% --out stage2_raw_macro.gpkg
python 02_sam3_batch.py --tiles tiles_micro --prompt %PROMPT% --conf %CONF% --out stage3_raw_micro.gpkg
python 03_merge_nms.py --inputs stage2_raw_macro.gpkg --out stage2_macro_merged.gpkg --iou 0.5 --dissolve 0.3
python 03_merge_nms.py --inputs stage2_raw_macro.gpkg stage3_raw_micro.gpkg --out stage3_merged.gpkg --iou 0.5 --dissolve 0.3

REM Stage 4: object-level shadow filter (ablation only)
python 04_shadow_filter.py --in stage3_merged.gpkg --mask %MASK% --threshold 0.60 --out stage4_shadow_filtered.gpkg

REM Stage 5: original regularization (2.0 m tolerance, orthogonal edges)
python 05_regularize.py --in stage4_shadow_filtered.gpkg --out stage5_regularized.gpkg --simplify_tolerance 2.0 --min_area 15

REM Final product: Stage 3 + regularization (1.0 m tolerance, 45-degree edges allowed), no shadow filter
python 05_regularize.py --in stage3_merged.gpkg --out final_product.gpkg --simplify_tolerance 1.0 --allow45 --min_area 15

REM Accuracy assessment of every stage
for %%S in (stage1_full stage2_macro_merged stage3_merged stage4_shadow_filtered stage5_regularized final_product) do python ..\evaluation\06_evaluate.py --pred %%S.gpkg --ref %REF% --grid_origin %ORIGIN% --cell 1.0 --out eval_%%S
echo DONE
