# -*- coding: utf-8 -*-
import cv2, numpy as np, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from regions import REGIONS
COL = {"我":"#3b82f6","上家":"#22c55e","下家":"#f59e0b","对家":"#a855f7","中间":"#eab308","牌墙":"#64748b"}
def col_of(name):
    for k,v in COL.items():
        if name.startswith(k): return tuple(int(v[i:i+2],16) for i in (5,3,1))
    return (200,200,200)
def render(img, alpha=0.30, label=True):
    h,w=img.shape[:2]; out=img.copy(); layer=img.copy()
    for name,poly in REGIONS.items():
        pts=np.array([[int(x*w),int(y*h)] for x,y in poly],np.int32)
        c=col_of(name); cv2.fillPoly(layer,[pts],c)
        if label:
            cx,cy=int(np.mean([p[0] for p in poly])*w),int(np.mean([p[1] for p in poly])*h)
            cv2.putText(out,name,(cx-40,cy),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2,cv2.LINE_AA)
    out=cv2.addWeighted(layer,alpha,out,1-alpha,0)
    for name,poly in REGIONS.items():
        pts=np.array([[int(x*w),int(y*h)] for x,y in poly],np.int32)
        cv2.polylines(out,[pts],True,col_of(name),2)
    return out
if __name__=="__main__":
    for t in ("80.5","74.7","61.0","82.9"):
        img=cv2.imread(f"outputs/region_design/full_{t}.jpg")
        cv2.imwrite(f"outputs/region_design/overlay_{t}.jpg",render(img),[cv2.IMWRITE_JPEG_QUALITY,88])
    print("done")
