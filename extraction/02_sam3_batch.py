"""02_sam3_batch.py - SAM 3 (segment-geospatial SamGeo3, Meta backend) ile metin prompt'u, karo karo.
Her maske poligon olarak kaydedilir: score, tile, scale, area_px oznitelikleriyle (GeoPackage).
Kullanim (once 2-3 karoyla deneme):
  python 02_sam3_batch.py --tiles tiles_macro --prompt house --conf 0.55 --out test_macro.gpkg --limit 3
  python 02_sam3_batch.py --tiles tiles_macro --prompt house --conf 0.55 --out stage2_raw_macro.gpkg
  python 02_sam3_batch.py --tiles tiles_micro --prompt house --conf 0.55 --out stage3_raw_micro.gpkg
Stage 1 (tum goruntu tek seferde; goruntu once uzun kenari --full_size piksele kucultulur, modelin kendi 1008 px girisiyle ayni):
  python 02_sam3_batch.py --full Buyukada_8bit_RGB.tif --prompt house --conf 0.55 --out stage1_full.gpkg
"""
import argparse, os, glob, time, csv
import numpy as np, rasterio, geopandas as gpd
from rasterio import features
from rasterio.transform import Affine
from shapely.geometry import shape, MultiPolygon, Polygon
from shapely.ops import unary_union

ap = argparse.ArgumentParser()
ap.add_argument("--tiles", help="karo klasoru (01_tile.py ciktisi)")
ap.add_argument("--full", help="tek goruntu (Stage 1)")
ap.add_argument("--full_size", type=int, default=1008, help="Stage 1: uzun kenar bu piksele kucultulur")
ap.add_argument("--prompt", default="house")
ap.add_argument("--conf", type=float, default=0.55)
ap.add_argument("--model_id", default="facebook/sam3", help="facebook/sam3 (makale) | facebook/sam3.1")
ap.add_argument("--backend", default="meta")
ap.add_argument("--min_size", type=int, default=0, help="min maske boyutu (px, karo olceginde)")
ap.add_argument("--out", required=True)
ap.add_argument("--limit", type=int, default=0, help="deneme icin ilk N karo")
ap.add_argument("--checkpoint_every", type=int, default=200)
a = ap.parse_args()
if not a.tiles and not a.full:
    ap.error("--tiles veya --full verilmeli")

from samgeo import SamGeo3  # noqa: E402

t0 = time.time()
sam = SamGeo3(backend=a.backend, model_id=a.model_id, confidence_threshold=a.conf)
print(f"model yuklendi ({time.time()-t0:.0f} s): {a.model_id}, backend={a.backend}, conf={a.conf}, prompt='{a.prompt}'")


def to_multi(g):
    if isinstance(g, Polygon):
        return MultiPolygon([g])
    if isinstance(g, MultiPolygon):
        return g
    polys = [p for p in getattr(g, "geoms", []) if isinstance(p, Polygon)]
    return MultiPolygon(polys) if polys else None


def read_full(path, max_side):
    """Tum goruntuyu okur, uzun kenari max_side olacak sekilde kucultur; olcekli transform dondurur."""
    import cv2
    with rasterio.open(path) as src:
        arr = src.read([1, 2, 3]); tr = src.transform; crs = src.crs; H, W = src.height, src.width
    img = np.ascontiguousarray(np.transpose(arr, (1, 2, 0)).astype(np.uint8))
    f = max_side / max(H, W)
    if f < 1:
        newW, newH = int(round(W * f)), int(round(H * f))
        img = cv2.resize(img, (newW, newH), interpolation=cv2.INTER_AREA)
        tr = tr * Affine.scale(W / newW, H / newH)
    return img, tr, crs


def read_tile(path):
    with rasterio.open(path) as src:
        arr = src.read([1, 2, 3]); tr = src.transform; crs = src.crs
    return np.ascontiguousarray(np.transpose(arr, (1, 2, 0)).astype(np.uint8)), tr, crs


if a.full:
    jobs = [("full", a.full)]
else:
    paths = sorted(glob.glob(os.path.join(a.tiles, "*.tif")))
    scale = os.path.basename(os.path.normpath(a.tiles)).replace("tiles_", "")
    if a.limit:
        paths = paths[: a.limit]
    jobs = [(scale, p) for p in paths]
print(f"{len(jobs)} goruntu islenecek")

recs = []; crs = None
log = open(a.out.replace(".gpkg", "_log.csv"), "w", newline=""); lw = csv.writer(log); lw.writerow(["tile", "n_masks", "seconds"])


def flush():
    if recs:
        gpd.GeoDataFrame(recs, geometry="geometry", crs=crs).to_file(a.out, driver="GPKG")


for k, (scale, p) in enumerate(jobs):
    ts = time.time()
    img, tr, c = read_full(p, a.full_size) if scale == "full" else read_tile(p)
    crs = crs or c; H, W = img.shape[:2]
    masks, scores = [], []
    try:
        sam.set_image(img)
        sam.generate_masks(a.prompt, min_size=a.min_size, quiet=True)
        masks = sam.masks or []; scores = sam.scores or []
    except Exception as e:
        print(f"HATA {os.path.basename(p)}: {e}")
    n = 0
    for m, s in zip(masks, scores):
        m = np.squeeze(np.asarray(m))
        if m.ndim > 2:
            m = m[0]
        if m.shape != (H, W):
            import cv2
            m = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
        mb = (m > 0).astype(np.uint8)
        if mb.sum() == 0:
            continue
        polys = [shape(g) for g, v in features.shapes(mb, mask=mb.astype(bool), transform=tr)]
        geom = to_multi(unary_union(polys).buffer(0))
        if geom is None or geom.is_empty:
            continue
        recs.append(dict(tile=os.path.basename(p), scale=scale, score=float(s), area_px=int(mb.sum()), n_parts=len(polys), geometry=geom)); n += 1
    lw.writerow([os.path.basename(p), n, round(time.time() - ts, 2)]); log.flush()
    sam.masks = sam.boxes = sam.scores = None
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    if (k + 1) % 20 == 0:
        print(f"  {k+1}/{len(jobs)} karo | toplam poligon {len(recs)} | {time.time()-t0:.0f} s")
    if (k + 1) % a.checkpoint_every == 0:
        flush()
flush(); log.close()
print(f"BITTI: {len(recs)} poligon -> {a.out} | sure {time.time()-t0:.0f} s | log: {a.out.replace('.gpkg', '_log.csv')}")
