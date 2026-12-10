"""05_regularize.py - DPIRD-DMA Building-Regulariser ile geometrik duzenleme + minimum alan filtresi.
  pip install buildingregulariser
Kullanim:
  python 05_regularize.py --in stage4_shadow_filtered.gpkg --out stage5_regularized.gpkg --simplify_tolerance 2.0 --min_area 15
  Duyarlilik: --simplify_tolerance 1.0 / 1.5 / 3.0 ; --allow45 ; --min_area 10 / 25
Parametreler kutuphanenin kendi adlariyla *_params.json dosyasina yazilir (makaleye bu adlarla girecek).
Oncesi/sonrasi geometri istatistikleri (vertex sayisi, alan degisimi) ayni json icinde 'stats' altinda.
"""
import argparse, json, time, numpy as np, geopandas as gpd
from shapely.geometry import MultiPolygon, Polygon
from buildingregulariser import regularize_geodataframe

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--simplify_tolerance", type=float, default=2.0); ap.add_argument("--parallel_threshold", type=float, default=1.0)
ap.add_argument("--allow45", action="store_true"); ap.add_argument("--allow_circles", action="store_true")
ap.add_argument("--diagonal_threshold_reduction", type=float, default=15.0); ap.add_argument("--neighbor_alignment", action="store_true")
ap.add_argument("--min_area", type=float, default=15.0)
a = ap.parse_args(); t0 = time.time()


if __name__ == "__main__":
    def nverts(geom):
        polys = [geom] if isinstance(geom, Polygon) else list(getattr(geom, "geoms", []))
        return sum(len(p.exterior.coords) - 1 + sum(len(r.coords) - 1 for r in p.interiors) for p in polys if isinstance(p, Polygon))


    g = gpd.read_file(a.inp); n0 = len(g)
    g = g[g.geometry.notna() & ~g.geometry.is_empty].copy()
    # Building-Regulariser Polygon bekler: cok parcali geometrileri parcalara ayir (her parca ayri satir)
    g = g.explode(index_parts=False).reset_index(drop=True)
    g = g[g.geometry.geom_type == "Polygon"].copy()
    v_before = np.array([nverts(x) for x in g.geometry]); a_before = g.area.values
    params = dict(parallel_threshold=a.parallel_threshold, simplify=True, simplify_tolerance=a.simplify_tolerance,
                  allow_45_degree=a.allow45, diagonal_threshold_reduction=a.diagonal_threshold_reduction,
                  allow_circles=a.allow_circles, circle_threshold=0.9, neighbor_alignment=a.neighbor_alignment,
                  include_metadata=True, num_cores=0)
    r = regularize_geodataframe(g, **params)
    r = r[r.geometry.notna() & ~r.geometry.is_empty].copy(); r["geometry"] = r.geometry.buffer(0)
    r["area"] = r.area; r["n_vertices"] = [nverts(x) for x in r.geometry]
    n_before_filter = len(r)
    r = r[r.area >= a.min_area].copy()
    r.to_file(a.out, driver="GPKG")
    stats = dict(n_in=n0, n_after_explode=len(g), n_regularized=n_before_filter, n_out=len(r), min_area=a.min_area,
                 vertices_median_before=float(np.median(v_before)) if len(v_before) else None,
                 vertices_median_after=float(np.median(r.n_vertices)) if len(r) else None,
                 area_total_before=round(float(a_before.sum()), 1), area_total_after=round(float(r.area.sum()), 1))
    meta = dict(input=a.inp, output=a.out, params=params, seconds=round(time.time() - t0, 1), stats=stats)
    json.dump(meta, open(a.out.replace(".gpkg", "_params.json"), "w"), indent=2)
    print(json.dumps(meta, indent=2))
