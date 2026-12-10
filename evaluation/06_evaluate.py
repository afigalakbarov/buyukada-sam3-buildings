"""06_evaluate.py - Dogruluk: piksel (sabit grid), sinir F-skoru (BF), nesne duzeyi (IoU + centroid toleransi), kayma analizi, bootstrap GA.
Hesap cekirdegi evalcore.py (saf numpy/scipy; sentetik testi test_evalcore.py).
Kullanim:
  python 06_evaluate.py --pred stage5_regularized.gpkg --ref ref_ibb_buyukada_32635.shp --grid_origin 677462.85 4527471.191 --cell 1.0 --out eval_stage5
  Secenekler: --aoi altalan.gpkg (sadece bu alan) | --height_field H_DSM (kayma vs yukseklik) | --bf_tol 1 2 3 5 (px) | --bootstrap 500 | --min_ref_area 15
Ciktilar: <out>_summary.json, <out>_objects.csv (bina bazli eslesme/ofset), konsol ozeti.
"""
import argparse, json, os, sys
import numpy as np, geopandas as gpd, pandas as pd
from rasterio import features
from rasterio.transform import from_origin
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalcore as ec

ap = argparse.ArgumentParser()
ap.add_argument("--pred", required=True); ap.add_argument("--ref", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--grid_origin", type=float, nargs=2, required=True, help="grid sol-ust kose x y (goruntu origin'i)")
ap.add_argument("--cell", type=float, default=1.0)
ap.add_argument("--aoi", default=None); ap.add_argument("--height_field", default=None)
ap.add_argument("--bf_tol", type=float, nargs="+", default=[1, 2, 3, 5])
ap.add_argument("--obj_iou", type=float, default=0.5); ap.add_argument("--centroid_tol", type=float, default=2.5)
ap.add_argument("--off_nadir", type=float, default=29.5); ap.add_argument("--bootstrap", type=int, default=0)
ap.add_argument("--min_ref_area", type=float, default=0.0, help="bu alandan kucuk referans binalari disla (m2)")
a = ap.parse_args()

P = gpd.read_file(a.pred); R = gpd.read_file(a.ref)
if R.crs != P.crs and P.crs is not None:
    R = R.to_crs(P.crs)
if a.aoi:
    A = gpd.read_file(a.aoi)
    if A.crs != P.crs:
        A = A.to_crs(P.crs)
    A = A.union_all() if hasattr(A, "union_all") else A.unary_union
    P = P[P.intersects(A)].copy(); R = R[R.intersects(A)].copy()
for D in (P, R):
    D["geometry"] = D.geometry.buffer(0)
P = P[P.geometry.notna() & ~P.geometry.is_empty].reset_index(drop=True)
R = R[R.geometry.notna() & ~R.geometry.is_empty].reset_index(drop=True)
if a.min_ref_area > 0:
    R = R[R.area >= a.min_ref_area].reset_index(drop=True)
nP, nR = len(P), len(R)

# ---- sabit grid (goruntu origin'ine hizali) ----
b = np.array([P.total_bounds, R.total_bounds]); xmin, ymin = b[:, 0].min(), b[:, 1].min(); xmax, ymax = b[:, 2].max(), b[:, 3].max()
ox, oy = a.grid_origin; c = a.cell
gx0 = ox + np.floor((xmin - ox) / c) * c - c; gy1 = oy - np.floor((oy - ymax) / c) * c + c
W = int(np.ceil((xmax - gx0) / c)) + 2; H = int(np.ceil((gy1 - ymin) / c)) + 2
tr = from_origin(gx0, gy1, c, c)
pred_lab = features.rasterize(((geom, i + 1) for i, geom in enumerate(P.geometry)), out_shape=(H, W), transform=tr, fill=0, dtype="int32", all_touched=False)
ref_lab = features.rasterize(((geom, j + 1) for j, geom in enumerate(R.geometry)), out_shape=(H, W), transform=tr, fill=0, dtype="int32", all_touched=False)

pix = ec.pixel_metrics(pred_lab > 0, ref_lab > 0)
bf = ec.boundary_f(pred_lab > 0, ref_lab > 0, a.bf_tol)
areaP, areaR, pairs, _, _ = ec.object_overlaps(pred_lab, ref_lab)
matches = ec.greedy_match(pairs)
obj = {f"iou_ge_{a.obj_iou:g}": ec.object_metrics(matches, nP, nR, a.obj_iou), "iou_ge_0.3": ec.object_metrics(matches, nP, nR, 0.3)}
obj.update(ec.split_merge_counts(pairs, 0.1, areaP, areaR))
cP = np.array([[g.centroid.x, g.centroid.y] for g in P.geometry]) if nP else np.zeros((0, 2))
cR = np.array([[g.centroid.x, g.centroid.y] for g in R.geometry]) if nR else np.zeros((0, 2))
obj[f"centroid_le_{a.centroid_tol:g}m"] = ec.centroid_match(cP, cR, a.centroid_tol)
heights = None
if a.height_field and a.height_field in R.columns:
    heights = pd.to_numeric(R[a.height_field], errors="coerce").to_numpy(dtype=float).copy()
    heights[heights <= -900] = np.nan
rows, disp = ec.displacement_stats(matches, cP, cR, heights, a.off_nadir, min_iou=0.0)
pd.DataFrame(rows).to_csv(a.out + "_objects.csv", index=False)
boot = {}
if a.bootstrap:
    boot = dict(obj_f1_ci95=ec.bootstrap_object_f1(matches, nP, nR, a.obj_iou, a.bootstrap))
summary = dict(pred=a.pred, ref=a.ref, aoi=a.aoi, n_pred=nP, n_ref=nR, area_pred_m2=round(float(P.area.sum()), 1), area_ref_m2=round(float(R.area.sum()), 1),
               grid=dict(cell=c, origin=[float(gx0), float(gy1)], size=[W, H]), pixel=pix, boundary=bf, object=obj, displacement=disp, bootstrap=boot)
json.dump(summary, open(a.out + "_summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2, ensure_ascii=False))
