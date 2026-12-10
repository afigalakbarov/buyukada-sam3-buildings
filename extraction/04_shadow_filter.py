"""04_shadow_filter.py - Nesne tabanli golge filtresi: poligonun golge maskesiyle kesisen alan orani >= esik ise poligon SILINIR (makale: 0.60).
Kullanim:
  python 04_shadow_filter.py --in stage3_merged.gpkg --mask SVM_SDI_Maske.tif --threshold 0.60 --out stage4_shadow_filtered.gpkg
  Duyarlilik: --threshold 0.4 / 0.5 / 0.7 / 0.8 ile tekrar calistir (cikti adini degistir).
Cikti: kalanlar (<esik) --out, silinenler (>=esik) *_removed.gpkg; her poligona shadow_frac yazilir.
"""
import argparse, numpy as np, rasterio, geopandas as gpd
from rasterio import features
from rasterio.windows import from_bounds

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--mask", required=True)
ap.add_argument("--threshold", type=float, default=0.60); ap.add_argument("--out", required=True)
ap.add_argument("--removed_out", default=None)
a = ap.parse_args()

g = gpd.read_file(a.inp); fr = []
with rasterio.open(a.mask) as src:
    if g.crs is not None and src.crs is not None and g.crs != src.crs:
        g = g.to_crs(src.crs)
    nodata = src.nodata
    for geom in g.geometry:
        try:
            win = from_bounds(*geom.bounds, transform=src.transform).round_offsets().round_lengths()
            if win.width < 1 or win.height < 1:
                fr.append(0.0); continue
            m = src.read(1, window=win, boundless=True, fill_value=0); tr = src.window_transform(win)
            inside = features.geometry_mask([geom], out_shape=m.shape, transform=tr, invert=True)
            n = int(inside.sum())
            if n == 0:
                fr.append(0.0); continue
            vals = m[inside]
            if nodata is not None:
                vals = np.where(vals == nodata, 0, vals)
            fr.append(float((vals > 0).sum() / n))
        except Exception as e:
            print("uyari:", e); fr.append(0.0)
g["shadow_frac"] = fr
rem = g[g.shadow_frac >= a.threshold]; keep = g[g.shadow_frac < a.threshold]
print(f"girdi {len(g)} | silinen (shadow_frac >= {a.threshold}): {len(rem)} ({rem.area.sum():.0f} m2) | kalan: {len(keep)} ({keep.area.sum():.0f} m2)")
print("shadow_frac dagilimi (p10/p50/p90): %.2f / %.2f / %.2f" % tuple(np.percentile(fr, [10, 50, 90])) if fr else "")
keep.to_file(a.out, driver="GPKG")
rem.to_file(a.removed_out or a.out.replace(".gpkg", "_removed.gpkg"), driver="GPKG")
