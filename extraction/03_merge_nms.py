"""03_merge_nms.py - Karo ciktilarini birlestirir: skor tabanli NMS (IoU >= esik) + kalan ortusmeleri (ayni bina, karo kenari) birlestirme.
Kullanim:
  python 03_merge_nms.py --inputs stage2_raw_macro.gpkg --out stage2_macro_merged.gpkg --iou 0.5
  python 03_merge_nms.py --inputs stage2_raw_macro.gpkg stage3_raw_micro.gpkg --out stage3_merged.gpkg --iou 0.5 --dissolve 0.3
"""
import argparse, numpy as np, geopandas as gpd, pandas as pd
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", nargs="+", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--iou", type=float, default=0.5, help="NMS: bu IoU ve uzeri ortusen dusuk skorlu poligon silinir")
ap.add_argument("--dissolve", type=float, default=0.3, help="kalan ortusme: kesisim/kucuk alan bu orani asarsa birlestir (0 = kapali)")
ap.add_argument("--min_area", type=float, default=0.0)
a = ap.parse_args()


def to_multi(g):
    if isinstance(g, Polygon):
        return MultiPolygon([g])
    if isinstance(g, MultiPolygon):
        return g
    polys = [p for p in getattr(g, "geoms", []) if isinstance(p, Polygon)]
    return MultiPolygon(polys) if polys else None


parts = [gpd.read_file(f) for f in a.inputs]; crs = parts[0].crs
gdf = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=crs)
gdf["geometry"] = gdf.geometry.buffer(0)
gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy(); gdf["area"] = gdf.area
if a.min_area > 0:
    gdf = gdf[gdf.area >= a.min_area]
if "score" not in gdf.columns:
    gdf["score"] = 1.0
if "scale" not in gdf.columns:
    gdf["scale"] = "?"
gdf = gdf.sort_values("score", ascending=False).reset_index(drop=True)
print(f"girdi: {len(gdf)} poligon ({', '.join(a.inputs)})")

# ---- NMS ----
sidx = gdf.sindex; keep = np.ones(len(gdf), bool); geoms = gdf.geometry.values; areas = gdf.area.values
for i in range(len(gdf)):
    if not keep[i]:
        continue
    for j in sidx.query(geoms[i], predicate="intersects"):
        j = int(j)
        if j <= i or not keep[j]:
            continue
        inter = geoms[i].intersection(geoms[j]).area
        if inter <= 0:
            continue
        if inter / (areas[i] + areas[j] - inter) >= a.iou:
            keep[j] = False
g = gdf[keep].reset_index(drop=True)
print(f"NMS (IoU >= {a.iou}) sonrasi: {len(g)}")

# ---- kalan ortusmeleri birlestir (union-find) ----
if a.dissolve > 0:
    sidx = g.sindex; geoms = g.geometry.values; areas = g.area.values; parent = list(range(len(g)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    for i in range(len(g)):
        for j in sidx.query(geoms[i], predicate="intersects"):
            j = int(j)
            if j <= i:
                continue
            inter = geoms[i].intersection(geoms[j]).area
            if inter > 0 and inter / min(areas[i], areas[j]) >= a.dissolve:
                parent[find(j)] = find(i)
    groups = {}
    for i in range(len(g)):
        groups.setdefault(find(i), []).append(i)
    recs = []
    for idx in groups.values():
        sub = g.iloc[idx]
        geom = to_multi(unary_union(sub.geometry.values).buffer(0))
        if geom is None or geom.is_empty:
            continue
        recs.append(dict(score=float(sub.score.max()), n_merged=len(idx), scales=",".join(sorted(set(sub["scale"].astype(str)))), geometry=geom))
    g = gpd.GeoDataFrame(recs, geometry="geometry", crs=crs)
    print(f"ortusme birlestirme (kesisim/kucuk alan >= {a.dissolve}) sonrasi: {len(g)}")
else:
    g["geometry"] = [to_multi(x) for x in g.geometry]

g["area"] = g.area
g.to_file(a.out, driver="GPKG")
print(f"-> {a.out} | {len(g)} poligon | toplam alan {g.area.sum():.0f} m2")
