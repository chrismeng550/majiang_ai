import cv2, json, sys, numpy as np
from PIL import Image, ImageDraw, ImageFont
log=sys.argv[1]; times=[float(x) for x in sys.argv[2].split(",")]
crop=[int(v) for v in sys.argv[3].split(",")]; out=sys.argv[4]; scale=float(sys.argv[5]) if len(sys.argv)>5 else 1.6
rows=[json.loads(l) for l in open(log,encoding="utf-8") if l.strip()]
cap=cv2.VideoCapture(r"data/uploads/麻将素材1.mp4"); fps=cap.get(cv2.CAP_PROP_FPS)
font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 20)
x0,y0,x1,y1=crop
tiles=[]
for t in times:
    r=min(rows,key=lambda r:abs(r["t"]-t))
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(round(r["t"]*fps))); ok,img=cap.read()
    c=img[y0:y1,x0:x1]; c=cv2.resize(c,(int((x1-x0)*scale),int((y1-y0)*scale)))
    im=Image.fromarray(cv2.cvtColor(c,cv2.COLOR_BGR2RGB)); d=ImageDraw.Draw(im)
    for tg in r.get("targets",[]):
        b=tg["bbox"]; bx=[(b[0]-x0)*scale,(b[1]-y0)*scale,(b[2]-x0)*scale,(b[3]-y0)*scale]
        col=(255,220,0) if tg.get("confirmed") else (0,220,255)
        d.rectangle(bx,outline=col,width=3)
        lbl=f"T{tg['track_id']} {tg['tile']} {tg.get('motion_state','')}"
        d.text((bx[0]+3,max(0,bx[1]-22)),lbl,font=font,fill=col)
    d.rectangle([0,0,im.width,26],fill=(15,15,15))
    d.text((6,2),f"t={r['t']:.3f}s frame={r['frame']} targets={len(r.get('targets',[]))} raw={len(r.get('raw_dets',[]))}",font=font,fill=(255,255,120))
    tiles.append(im)
cols=1 if len(tiles)<=2 else 2
W=tiles[0].width; H=tiles[0].height; rws=(len(tiles)+cols-1)//cols
sheet=Image.new("RGB",(W*cols,H*rws),(15,15,15))
for k,im in enumerate(tiles): sheet.paste(im,((k%cols)*W,(k//cols)*H))
sheet.save(out,quality=90); print("saved",out,sheet.size)
