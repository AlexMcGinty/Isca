import numpy as np, sys
NL=[40,60,80,160,320,640]; REF=1280
def load(s,n):
    d=np.loadtxt(f'{s}_{n}.txt'); return d[:,0],d[:,1]
def rms_on(pc,tc,pr,tr,ps=1e6):
    # coarse full levels; ref interpolated in ln p; mass weight ~ dp of coarse grid
    m=pc>pr[0]
    ti=np.interp(np.log(pc[m]),np.log(pr),tr)
    w=np.gradient(pc[m]); d=tc[m]-ti
    return np.sqrt(np.sum(w*d**2)/np.sum(w)), np.max(np.abs(d)), pc[m][np.argmax(np.abs(d))]/1e5
print('self-convergence vs own L%d: mass-weighted rms / max |dT| [K] (p of max, bar)'%REF)
for s in ['centred','dda','toon89']:
    pr,tr=load(s,REF)
    row=[]
    for n in NL:
        pc,tc=load(s,n); r,mx,pm=rms_on(pc,tc,pr,tr); row.append(f'{r:7.2f}/{mx:6.1f}({pm:5.2f})')
    print(f'{s:8s}',' '.join(row))
print('L40 - L60 (L60 interp to L40), like the 3D E3:')
for s in ['centred','dda','toon89']:
    p6,t6=load(s,60); p4,t4=load(s,40); r,mx,pm=rms_on(p4,t4,p6,t6); print(f'  {s:8s} rms {r:6.2f}  max {mx:6.1f} at {pm:.3f} bar')
print('limits: dda - centred, toon89 - dda at L%d (rms/max):'%REF)
for a,b in [('dda','centred'),('toon89','dda')]:
    pa,ta=load(a,REF); pb,tb=load(b,REF); r,mx,pm=rms_on(pa,ta,pb,tb); print(f'  {a}-{b}: {r:.2f} / {mx:.1f} at {pm:.3f} bar')
