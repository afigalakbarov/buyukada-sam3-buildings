"""01_tile.py - Görüntüyü bindirmeli karolara böler (georeferans korunur).
Kullanım:
  python 01_tile.py --image Buyukada_8bit_RGB.tif --outdir tiles_macro --tile 1008 --overlap 252 --prefix macro
  python 01_tile.py --image Buyukada_8bit_RGB.tif --outdir tiles_micro --tile 252  --overlap 126 --prefix micro
Çıktı: outdir/<prefix>_r<row>_c<col>.tif (uint8 RGB) + outdir/tiles_<prefix>.gpkg (karo indeksi)
"""
import argparse, os, math
import numpy as np, rasterio
from rasterio.windows import Window
import geopandas as gpd
from shapely.geometry import box
ap=argparse.ArgumentParser(); ap.add_argument("--image",required=True); ap.add_argument("--outdir",required=True)
ap.add_argument("--tile",type=int,default=1008); ap.add_argument("--overlap",type=int,default=252); ap.add_argument("--prefix",default="macro")
ap.add_argument("--skip_empty",type=float,default=0.98,help="karonun bu orandan fazlasi nodata/0 ise atla")
a=ap.parse_args(); os.makedirs(a.outdir,exist_ok=True)
step=a.tile-a.overlap; recs=[]
with rasterio.open(a.image) as src:
    W,H=src.width,src.height; nx=max(1,math.ceil((W-a.overlap)/step)); ny=max(1,math.ceil((H-a.overlap)/step))
    print(f"{a.image}: {W}x{H} px, crs={src.crs}, res={src.res} -> {nx}x{ny}={nx*ny} karo ({a.tile}px, bindirme {a.overlap}px)")
    for ty in range(ny):
        for tx in range(nx):
            x0=min(tx*step, max(0,W-a.tile)); y0=min(ty*step, max(0,H-a.tile)); w=min(a.tile,W-x0); h=min(a.tile,H-y0)
            win=Window(x0,y0,w,h); data=src.read([1,2,3],window=win)
            if (data.max(axis=0)==0).mean()>a.skip_empty: continue
            tr=src.window_transform(win); name=f"{a.prefix}_r{ty:03d}_c{tx:03d}.tif"; path=os.path.join(a.outdir,name)
            prof=src.profile.copy(); prof.update(count=3,dtype="uint8",width=w,height=h,transform=tr,compress="deflate",nodata=None)
            prof.pop("photometric",None)
            with rasterio.open(path,"w",**prof) as dst: dst.write(data.astype(np.uint8))
            b=rasterio.windows.bounds(win,src.transform); recs.append(dict(tile=name,prefix=a.prefix,row=ty,col=tx,x0=x0,y0=y0,w=w,h=h,geometry=box(*b)))
    gdf=gpd.GeoDataFrame(recs,crs=src.crs); gdf.to_file(os.path.join(a.outdir,f"tiles_{a.prefix}.gpkg"),driver="GPKG")
print(f"{len(recs)} karo yazildi -> {a.outdir}")
