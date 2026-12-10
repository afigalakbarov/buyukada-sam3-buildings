"""evalcore.py - Dogruluk hesaplarinin saf numpy/scipy cekirdegi (geopandas/shapely GEREKTIRMEZ).
06_evaluate.py bu modulu kullanir; ayni fonksiyonlar sentetik veriyle test edilebilir (test_evalcore.py).
Butun girdiler ayni grid uzerindeki rasterlerdir:
  pred_lab / ref_lab : int32 etiket rasterleri (0 = arka plan, 1..N = nesne id)
"""
import numpy as np
from scipy import ndimage


def pixel_metrics(pred, ref):
    pred = pred.astype(bool); ref = ref.astype(bool)
    tp = int((pred & ref).sum()); fp = int((pred & ~ref).sum()); fn = int((~pred & ref).sum())
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0; iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return dict(TP=tp, FP=fp, FN=fn, precision=round(p, 4), recall=round(r, 4), f1=round(f1, 4), iou=round(iou, 4))


def _boundary(m):
    m = m.astype(bool)
    return m & ~ndimage.binary_erosion(m, iterations=1, border_value=0)


def boundary_f(pred, ref, tolerances=(1, 2, 3, 5)):
    """Boundary F-score (Csurka et al. 2013 tarzi): sinir pikselleri, tolerans piksel cinsinden."""
    bp = _boundary(pred); br = _boundary(ref)
    dp = ndimage.distance_transform_edt(~bp); dr = ndimage.distance_transform_edt(~br)
    out = {}
    for t in tolerances:
        pb = float((dr[bp] <= t).mean()) if bp.any() else 0.0   # tahmin siniri referans sinirina yakin mi
        rb = float((dp[br] <= t).mean()) if br.any() else 0.0   # referans siniri tahmin sinirina yakin mi
        f = 2 * pb * rb / (pb + rb) if pb + rb else 0.0
        out[f"tol_{t:g}px"] = dict(boundary_precision=round(pb, 4), boundary_recall=round(rb, 4), BF=round(f, 4))
    return out


def object_overlaps(pred_lab, ref_lab):
    """Etiket rasterlerinden cift bazli kesisim alanlari. Donus: areaP[1..N], areaR[1..M], pairs listesi (iou, i, j, inter) azalan iou."""
    pred_lab = np.asarray(pred_lab).astype(np.int64); ref_lab = np.asarray(ref_lab).astype(np.int64)
    nP = int(pred_lab.max()); nR = int(ref_lab.max())
    areaP = np.bincount(pred_lab.ravel(), minlength=nP + 1); areaR = np.bincount(ref_lab.ravel(), minlength=nR + 1)
    both = (pred_lab > 0) & (ref_lab > 0)
    key = pred_lab[both] * (nR + 1) + ref_lab[both]
    cnt = np.bincount(key)
    ks = np.nonzero(cnt)[0]
    pairs = []
    for k in ks:
        i = int(k // (nR + 1)); j = int(k % (nR + 1)); inter = int(cnt[k])
        u = areaP[i] + areaR[j] - inter
        pairs.append((inter / u if u else 0.0, i, j, inter))
    pairs.sort(reverse=True)
    return areaP, areaR, pairs, nP, nR


def greedy_match(pairs):
    """Bire-bir eslestirme: en yuksek IoU'dan baslayarak, kullanilmis tahmin/referans atlanir."""
    usedP = set(); usedR = set(); m = []
    for iou, i, j, inter in pairs:
        if i in usedP or j in usedR:
            continue
        usedP.add(i); usedR.add(j); m.append((i, j, iou, inter))
    return m


def object_metrics(matches, nP, nR, min_iou=0.5):
    tp = sum(1 for _, _, iou, _ in matches if iou >= min_iou); fp = nP - tp; fn = nR - tp
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return dict(TP=tp, FP=fp, FN=fn, precision=round(p, 4), recall=round(r, 4), f1=round(2 * p * r / (p + r), 4) if p + r else 0.0)


def split_merge_counts(pairs, min_inter_frac=0.1, areaP=None, areaR=None):
    """Bir referansa >=2 tahmin (split) / bir tahmine >=2 referans (merge) sayilari; kucuk dokunmalar min_inter_frac ile elenir."""
    fromP = {}; fromR = {}
    for iou, i, j, inter in pairs:
        if areaP is not None and inter < min_inter_frac * min(areaP[i], areaR[j]):
            continue
        fromP[i] = fromP.get(i, 0) + 1; fromR[j] = fromR.get(j, 0) + 1
    return dict(merged_predictions=sum(1 for v in fromP.values() if v >= 2), split_references=sum(1 for v in fromR.values() if v >= 2))


def centroid_match(cP, cR, tol):
    """Her tahminin en yakin referans centroid'i <= tol ise TP (kayma etkisinden bagimsiz tespit)."""
    from scipy.spatial import cKDTree
    if len(cP) == 0 or len(cR) == 0:
        return dict(TP=0, FP=len(cP), FN=len(cR), precision=0.0, recall=0.0)
    d, j = cKDTree(cR).query(cP, k=1); hit = d <= tol
    tp = len(set(j[hit].tolist())); fp = int((~hit).sum()); fn = len(cR) - tp
    return dict(TP=tp, FP=fp, FN=fn, precision=round(float(hit.mean()), 4), recall=round(tp / len(cR), 4))


def displacement_stats(matches, cP, cR, heights=None, off_nadir_deg=29.5, min_iou=0.0):
    """Eslesen ciftlerde centroid ofseti (tahmin - referans); yukseklik verilirse beklenen kayma ile karsilastirir.
    cP, cR: (N,2)/(M,2) dizileri, 1-tabanli id -> satir id-1."""
    rows = []
    for i, j, iou, inter in matches:
        if iou < min_iou:
            continue
        dx = float(cP[i - 1, 0] - cR[j - 1, 0]); dy = float(cP[i - 1, 1] - cR[j - 1, 1])
        row = dict(pred_id=i, ref_id=j, iou=round(iou, 3), dx=round(dx, 2), dy=round(dy, 2), dist=round(float(np.hypot(dx, dy)), 2),
                   azimuth=round(float((np.degrees(np.arctan2(dx, dy)) + 360) % 360), 1))
        if heights is not None:
            h = float(heights[j - 1]); row["height"] = h; row["d_expected"] = round(h * np.tan(np.radians(off_nadir_deg)), 2)
        rows.append(row)
    summ = {}
    if rows:
        dx = np.array([r["dx"] for r in rows]); dy = np.array([r["dy"] for r in rows]); dist = np.array([r["dist"] for r in rows])
        summ = dict(n=len(rows), mean_dx=round(float(dx.mean()), 2), mean_dy=round(float(dy.mean()), 2), median_dist=round(float(np.median(dist)), 2),
                    mean_vector_azimuth_deg=round(float((np.degrees(np.arctan2(dx.mean(), dy.mean())) + 360) % 360), 1),
                    mean_vector_length=round(float(np.hypot(dx.mean(), dy.mean())), 2))
        if heights is not None:
            h = np.array([r["height"] for r in rows]); ok = np.isfinite(h) & (h > 0)
            if ok.sum() > 2:
                summ["corr_dist_height"] = round(float(np.corrcoef(dist[ok], h[ok])[0, 1]), 3)
                summ["median_d_expected"] = round(float(np.median(h[ok] * np.tan(np.radians(off_nadir_deg)))), 2)
                # kayma vektorunun beklenen yondeki bileseni (regresyon egimi: dist_along ~ k * h); k~tan(off_nadir) ise saf relief displacement
                az = np.radians(summ["mean_vector_azimuth_deg"]); along = dx * np.sin(az) + dy * np.cos(az)
                k = float(np.polyfit(h[ok], along[ok], 1)[0]); summ["slope_along_vs_height"] = round(k, 3); summ["tan_off_nadir"] = round(float(np.tan(np.radians(off_nadir_deg))), 3)
    return rows, summ


def bootstrap_object_f1(matches, nP, nR, min_iou=0.5, n_boot=500, seed=0):
    """Referans nesneleri yerine koymali ornekleyerek nesne F1 icin %95 GA."""
    rng = np.random.default_rng(seed)
    mref = {j: iou for i, j, iou, _ in matches}
    tp_full = sum(1 for v in mref.values() if v >= min_iou); fp = nP - tp_full
    vals = []
    for _ in range(n_boot):
        s = rng.integers(1, nR + 1, nR)
        tp = sum(1 for j in s if mref.get(int(j), 0.0) >= min_iou); fn = nR - tp
        p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
        vals.append(2 * p * r / (p + r) if p + r else 0.0)
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def label_centroids(lab, origin, cell):
    """Etiket rasterinden nesne centroidleri (harita koordinati). origin=(x_sol, y_ust)."""
    n = int(lab.max())
    if n == 0:
        return np.zeros((0, 2))
    cm = ndimage.center_of_mass(lab > 0, lab, index=np.arange(1, n + 1))
    cm = np.array(cm, dtype=float)  # (row, col)
    x = origin[0] + (cm[:, 1] + 0.5) * cell; y = origin[1] - (cm[:, 0] + 0.5) * cell
    return np.column_stack([x, y])
