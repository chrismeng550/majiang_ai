import cv2, json, sqlite3, numpy as np
from PIL import Image, ImageDraw, ImageFont
con = sqlite3.connect("file:data/learning/corrections.db?mode=ro", uri=True); con.row_factory = sqlite3.Row
rows=[dict(r) for r in con.execute("select * from corrections order by t, id")]
groups=[]
for r in rows:
    b=json.loads(r["bbox"]) if r["bbox"] else None
    placed=False
    for g in groups:
        h=g[0]; hb=json.loads(h["bbox"]) if h["bbox"] else None
        if (r["kind"]==h["kind"] and r["predicted"]==h["predicted"] and r["corrected"]==h["corrected"]
            and r["zone"]==h["zone"] and abs(r["t"]-h["t"])<=1.2
            and ((b is None and hb is None) or (b and hb and abs(sum(b[0:2])/2-sum(hb[0:2])/2)<15 and abs(sum(b[2:4])/2-sum(hb[2:4])/2)<15))):
            g.append(r); placed=True; break
    if not placed: groups.append([r])
cases=[]
for i,g in enumerate(groups):
    r=g[0]; b=json.loads(r["bbox"]) if r["bbox"] else None
    cases.append({"idx":i+1,"t":min(x["t"] for x in g),"ts":sorted(x["t"] for x in g),"kind":r["kind"],"zone":r["zone"],"prev":r["prev_zone"],
                  "pred":r["predicted"],"corr":r["corrected"],"note":r["note"],"bbox":b})
json.dump(cases, open("outputs/failure_audit_20261220/cases.json","w",encoding="utf-8"), ensure_ascii=False, indent=1)
cap=cv2.VideoCapture(r"data/uploads/麻将素材1.mp4"); fps=cap.get(cv2.CAP_PROP_FPS)
def grab(t):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t*fps))); ok,img=cap.read(); return img if ok else None
f1=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 19); f2=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 19)
TW,TH=560,350; COLS=2; ROWS=2
tiles=[]
for c in cases:
    img=grab(c["t"]); b=c["bbox"] or [0,0,1920,1080]
    if c["kind"]=="hand": x0,y0,x1,y1=560,560,1420,900
    else:
        pad=55; x0,y0,x1,y1=max(0,b[0]-pad),max(0,b[1]-pad),min(1920,b[2]+pad),min(1080,b[3]+pad)
    crop=img[int(y0):int(y1),int(x0):int(x1)].copy()
    if b and c["kind"]!="hand":
        cv2.rectangle(crop,(int(b[0]-x0),int(b[1]-y0)),(int(b[2]-x0),int(b[3]-y0)),(0,255,255),2)
    h,w=crop.shape[:2]; s=min((TW-8)/w,(TH-70)/h); crop=cv2.resize(crop,(int(w*s),int(h*s)))
    tile=Image.new("RGB",(TW,TH),(28,28,28))
    tile.paste(Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)),(0,0))
    d=ImageDraw.Draw(tile)
    d.text((8,TH-64),f"#{c['idx']}  t={c['t']:.2f}s  {c['kind']}  归属:{c['prev'] or '-'}→{c['zone'] or '-'}",font=f1,fill=(255,255,255))
    d.text((8,TH-38),f"预测:{c['pred'] or '无'} → 人工真值:{c['corr'] or '无(误检)'}",font=f2,fill=(130,255,190))
    d.text((8,TH-15),f"备注:{c['note']}",font=f2,fill=(200,200,200))
    tiles.append(tile)
per=COLS*ROWS
for s in range(0,len(tiles),per):
    chunk=tiles[s:s+per]
    W,H=TW*COLS,TH*ROWS
    sheet=Image.new("RGB",(W,H),(20,20,20))
    for k,t in enumerate(chunk):
        sheet.paste(t,((k%COLS)*TW,(k//COLS)*TH))
    sheet.save(f"outputs/failure_audit_20261220/frames/sheet_{s//per+1}.jpg",quality=90)
    print("sheet",s//per+1,"cases",s+1,"-",s+len(chunk))
