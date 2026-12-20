import cv2, numpy as np, os, json
cap=cv2.VideoCapture(r"data/uploads/麻将素材1.mp4"); fps=cap.get(cv2.CAP_PROP_FPS)
times=[40.0,52.3,62.0,68.0,70.5,72.3,76.0,80.5,82.9,86.0,88.5,90.5]
out="outputs/template_lab/probe"
thumb=200; tiles=[]; meta=[]
for t in times:
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(round(t*fps))); ok,img=cap.read()
    if not ok: continue
    band=img[620:860,40:1880]
    gray=cv2.cvtColor(band,cv2.COLOR_BGR2GRAY)
    _,th=cv2.threshold(gray,165,255,cv2.THRESH_BINARY)
    th=cv2.morphologyEx(th,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    cnts,_=cv2.findContours(th,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    boxes=[]
    for c in cnts:
        x,y,w,h=cv2.boundingRect(c)
        if 70<=w<=170 and 90<=h<=230 and w*h>12000:
            boxes.append((x+40,y+620,w,h))
    boxes.sort()
    for (x,y,w,h) in boxes:
        crop=img[y:y+h,x:x+w]
        idx=len(tiles); tiles.append((t,idx,crop,w,h))
        meta.append({"i":idx,"t":t,"x":x,"y":y,"w":w,"h":h})
json.dump(meta,open("outputs/template_lab/probe/hand_boxes.json","w"),ensure_ascii=False,indent=0)
print("total hand tiles:",len(tiles))
import collections
print(collections.Counter(t for t,_,_,_,_ in tiles))
# contact sheets 6 per row, tile height 200
per=12; W=200; H=300
for s in range(0,len(tiles),per):
    chunk=tiles[s:s+per]; rows=(len(chunk)+5)//6
    sheet=np.full((rows*H,6*W,3),30,np.uint8)
    for k,(t,idx,c,w,h) in enumerate(chunk):
        sc=min((W-8)/w,(H-36)/h); r=cv2.resize(c,(int(w*sc),int(h*sc)))
        y0=(k//6)*H+30; x0=(k%6)*W+4; sheet[y0:y0+r.shape[0],x0:x0+r.shape[1]]=r
        cv2.putText(sheet,f"{idx}@{t:.0f}s",((k%6)*W+6,(k//6)*H+20),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,255),1,cv2.LINE_AA)
    cv2.imwrite(f"outputs/template_lab/probe/hand_sheet_{s//per+1}.jpg",sheet,[cv2.IMWRITE_JPEG_QUALITY,88])
    print("sheet",s//per+1,len(chunk))
