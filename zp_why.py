"""After the tests: why are some pairs low? Mean heart rate and skin level (per-person z) in no-stress and stress parts. Changes nothing."""
import numpy as np, zp_labels as L, glob, os
def m(sig,tr,seg=False):
    R=[]
    for k,t in tr.items():
        z=np.load(f"cache/zp/{sig}/{k}.npz"); S=z["S"]; q=np.repeat(z["q"]>0.5,20); r=[]
        for v in (0,1):
            g=np.zeros(S.shape[1],bool)
            for a,b,y in t:
                if y==v: g[int(a*4):int(b*4)]=True
            r+= [np.nanmean(np.where(g&q[:len(g)],S[c],np.nan)) for c in (0,1)]+[np.nanmean(np.where(g,S[2],np.nan)), q[:len(g)][g].mean() if g.any() else np.nan]
        R.append(r)
    R=np.array(R,float); d=R[:,4:7]-R[:,:3]
    print(f"{sig:14s} people {len(R):3d} | stress minus no-stress (z): heart rate {np.nanmean(d[:,0]):+.2f} (up in {int((d[:,0]>0).sum())}/{int(np.isfinite(d[:,0]).sum())}) | beat change {np.nanmean(d[:,1]):+.2f} | skin level {np.nanmean(d[:,2]):+.2f} (up in {int((d[:,2]>0).sum())}) | heart usable {np.nanmean(R[:,3]):.2f}/{np.nanmean(R[:,7]):.2f}")
for s,t in (("wesadw",L.TRACK["wesad"]()),("stresspredict",L.sp_track()),("stresspredict",L.sp_log_track()),("campanella",L.campanella()),("affective",L.affective()),("exam",L.TRACK["exam"]())): m(s,{k:v for k,v in t.items() if v})
t=L.campanella(); print("campanella, mean per part over people (part, label, heart z, skin z):")
P=[[ (np.nanmean(np.where(np.repeat(z['q']>0.5,20),z['S'][0],np.nan)[int(a*4):int(b*4)]), np.nanmean(z['S'][2][int(a*4):int(b*4)])) for a,b,y in t[k]] for k in t for z in [np.load(f"cache/zp/campanella/{k}.npz")]]
P=np.nanmean(np.array(P),0); one=next(iter(t.values()))
for (a,b,y),(h,s) in zip(one,P): print(f"  {a/60:5.1f}-{b/60:5.1f} min {'stress' if y else 'rest  '} heart {h:+.2f} skin {s:+.2f}")
