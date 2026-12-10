"""test_evalcore.py - evalcore fonksiyonlarini sentetik veriyle dogrular (geopandas gerekmez).
Senaryo: 1 m grid, 12x12 m binalar; tahmin = referans + yukseklige bagli kayma (h*tan29.5 yonu 140 derece) + 3 FP + 4 FN."""
import numpy as np, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalcore as ec

H, W = 400, 400; origin = (1000.0, 2000.0); cell = 1.0
rng = np.random.default_rng(1)
ref = np.zeros((H, W), np.int32); pred = np.zeros((H, W), np.int32)
heights = []; rid = 0; pid = 0
tan = np.tan(np.radians(29.5)); az = np.radians(140.0)
for r0 in range(20, 380, 40):
    for c0 in range(20, 380, 40):
        rid += 1; ref[r0:r0 + 12, c0:c0 + 12] = rid
        h = float(rng.uniform(3, 15)); heights.append(h)
        if rid % 20 == 0:        # 4 FN (hic tahmin yok)
            continue
        d = h * tan; dx = d * np.sin(az); dy = d * np.cos(az)   # harita kaymasi (dogu, kuzey)
        pr0 = int(round(r0 - dy)); pc0 = int(round(c0 + dx)); pid += 1
        pred[pr0:pr0 + 12, pc0:pc0 + 12] = pid
for k in range(3):                # 3 FP
    pid += 1; pred[5 + k * 3:5 + k * 3 + 6, 380:388] = pid
nR = rid; nP = pid
print("nR", nR, "nP", nP)
pix = ec.pixel_metrics(pred > 0, ref > 0); print("pixel:", pix)
assert pix["TP"] + pix["FN"] == nR * 144, "referans alani tutmuyor"
bf = ec.boundary_f(pred > 0, ref > 0, (1, 2, 3, 5)); print("BF:", json.dumps(bf))
assert bf["tol_5px"]["BF"] > bf["tol_1px"]["BF"]
areaP, areaR, pairs, nP2, nR2 = ec.object_overlaps(pred, ref)
assert nP2 == nP and nR2 == nR and all(areaR[1:] == 144)
m = ec.greedy_match(pairs)
om5 = ec.object_metrics(m, nP, nR, 0.5); om3 = ec.object_metrics(m, nP, nR, 0.3); print("obj iou>=0.5:", om5, "| iou>=0.3:", om3)
assert om5["FP"] >= 3 and om5["FN"] >= 4
print("split/merge:", ec.split_merge_counts(pairs, 0.1, areaP, areaR))
cP = ec.label_centroids(pred, origin, cell); cR = ec.label_centroids(ref, origin, cell)
cm = ec.centroid_match(cP, cR, tol=8.0); print("centroid<=8m:", cm)
assert cm["TP"] == nR - 4 and cm["FP"] == 3
rows, summ = ec.displacement_stats(m, cP, cR, np.array(heights), 29.5, min_iou=0.0); print("displacement:", summ)
assert abs(summ["mean_vector_azimuth_deg"] - 140) < 5, "kayma yonu 140 derece olmali"
assert abs(summ["slope_along_vs_height"] - tan) < 0.08, "kayma/yukseklik egimi tan(29.5) olmali"
assert summ["corr_dist_height"] > 0.9
ci = ec.bootstrap_object_f1(m, nP, nR, 0.5, 300); print("bootstrap F1 CI95:", ci)
assert ci[0] <= om5["f1"] <= ci[1] or abs(ci[0] - om5["f1"]) < 0.05
print("TEST OK")
