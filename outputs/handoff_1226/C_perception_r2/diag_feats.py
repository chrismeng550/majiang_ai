# -*- coding: utf-8 -*-
import numpy as np, json
from pathlib import Path
OUT = Path(r"D:\AI-Projects\mahjong_ai_v1\outputs/handoff_1226/C_perception_r2")
d = np.load(OUT / "dataset.npz", allow_pickle=True)
X = d["X"].astype(np.float32); y = d["y"].astype(np.int32); fold = d["fold"].astype(np.int32)
meta = json.loads(str(d["meta"]))
srcs = np.array([m["src"] for m in meta])
names = [f"cls_{i}" for i in range(34)] + ["face_fraction","green_ratio","aspect","sharpness","brightness","contrast"]

def auc(scores, labels):
    order=np.argsort(scores); s=np.asarray(scores)[order]; r=np.empty(len(s),float)
    i=0
    while i<len(s):
        j=i
        while j+1<len(s) and s[j+1]==s[i]: j+=1
        r[i:j+1]=(i+j)/2.0+1; i=j+1
    ranks=np.empty(len(s)); ranks[order]=r
    pos=labels==1; npos=int(pos.sum()); nneg=int((~pos).sum())
    return (ranks[pos].sum()-npos*(npos+1)/2)/(npos*nneg)

# 单特征 AUC
print("=== 单特征 AUC（>0.5 表示该值越大越像牌） ===")
singles=[]
for k in range(X.shape[1]):
    a=auc(X[:,k],y); singles.append((names[k],round(a,3)))
singles.sort(key=lambda t:-abs(t[1]-0.5))
for n,a in singles[:12]:
    print(f"  {n:14s} AUC={a}")

def train_lr(Xtr,ytr,l2=1e-3,iters=3000,lr=0.2):
    mu=Xtr.mean(0);sd=Xtr.std(0);sd[sd<1e-6]=1
    Z=np.hstack([(Xtr-mu)/sd,np.ones((len(Xtr),1),np.float32)]);w=np.zeros(Z.shape[1],np.float32)
    n=len(ytr);pos=int(ytr.sum());neg=n-pos
    cw=np.where(ytr==1,n/(2*max(pos,1)),n/(2*max(neg,1))).astype(np.float32)
    for _ in range(iters):
        p=1/(1+np.exp(-np.clip(Z@w,-30,30)));g=(Z.T@(p-ytr))/n+l2*w;g[-1]-=l2*w[-1];w-=lr*g
    return w,mu,sd
def pred(Xe,w,mu,sd):
    Z=np.hstack([(Xe-mu)/sd,np.ones((len(Xe),1),np.float32)]);return 1/(1+np.exp(-np.clip(Z@w,-30,30)))

def cv_auc(cols):
    oof=np.zeros(len(y))
    for f in (0,1):
        tr=fold!=f;te=fold==f
        w,mu,sd=train_lr(X[np.ix_(tr,cols)],y[tr]);oof[te]=pred(X[np.ix_(te,cols)],w,mu,sd)
    return round(auc(oof,y),4)

print("\n=== 特征子集 2 折 CV AUC ===")
print("  仅手工6特征      :", cv_auc(list(range(34,40))))
print("  仅34维softmax     :", cv_auc(list(range(34))))
print("  全部40维          :", cv_auc(list(range(40))))
print("  手工+max_prob+熵 :", cv_auc(list(range(34,40))))  # 占位

# 伪负 vs 学习负 的分布对比（学习负是真非牌，看它们与正样本是否分得开）
print("\n=== 按来源的样本数与平均特征 ===")
for s in ("gt","pseudo","learning"):
    m=srcs==s
    if m.sum()==0: continue
    print(f"  {s:9s} n={int(m.sum()):4d}  face_frac={X[m,34].mean():.3f} sharp={X[m,37].mean()*1000:.0f} bright={X[m,38].mean()*255:.0f} contrast={X[m,39].mean()*255:.0f} green={X[m,35].mean():.3f} aspect={X[m,36].mean():.2f}")
# learning 负样本单独 vs gt 正样本 AUC（学习负是确证非牌）
mask=(srcs=="learning")|(srcs=="gt")
if (srcs=='learning').sum()>0:
    print("\n  仅[GT正 vs 学习确证非牌] AUC:", round(auc(X[mask,34],y[mask]),3), "(face_fraction)")
    print("  仅[GT正 vs 学习确证非牌] 手工CV AUC:", cv_auc(list(range(34,40))) if False else "n/a")
