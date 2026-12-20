import cv2, numpy as np, sys
from PIL import Image, ImageDraw, ImageFont
cap=cv2.VideoCapture(r"data/uploads/麻将素材1.mp4"); fps=cap.get(cv2.CAP_PROP_FPS)
ts=[float(x) for x in sys.argv[2].split(",")]
x0,y0,x1,y1=[int(v) for v in sys.argv[3].split(",")]
out=sys.argv[1]; cols=int(sys.argv[4]) if len(sys.argv)>4 else 3
f=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 18)
TW=480; TH=int(TW*(y1-y0)/(x1-x0))+26
tiles=[]
for t in ts:
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(round(t*fps))); ok,img=cap.read()
    c=img[y0:y1,x0:x1]; c=cv2.resize(c,(TW,TH-26))
    im=Image.fromarray(cv2.cvtColor(c,cv2.COLOR_BGR2RGB)); d=ImageDraw.Draw(im)
    d.rectangle([0,TH-26,TW,TH],fill=(20,20,20)); d.text((6,TH-25),f"t={t:.2f}s",font=f,fill=(255,255,120))
    tiles.append(im)
rows=(len(tiles)+cols-1)//cols
sheet=Image.new("RGB",(TW*cols,TH*rows),(15,15,15))
for k,im in enumerate(tiles): sheet.paste(im,((k%cols)*TW,(k//cols)*TH))
sheet.save(out,quality=88); print("saved",out,sheet.size)
