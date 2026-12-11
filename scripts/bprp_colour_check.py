import sys, numpy as np
from paths import p; import dr4lib as L
d=np.load(p('sed','decaps_phot.npz'),allow_pickle=True); print(list(d.keys()))
w=d['wm']
for key in [k for k in d.keys() if k.startswith('tot') or k.startswith('don')]:
    f=d[key]
    if f.shape!=w.shape: continue
    m={b: -2.5*np.log10(L.bandmean(w,f,b)[0]/L.ZP[b]['clam']) + L.ZP[b]['vega'] for b in ('G','BP','RP')}
    print(key, 'model BP-RP = %.3f  G-BP %.3f G-RP %.3f'%(m['BP']-m['RP'], m['G']-m['BP'], m['G']-m['RP']))
for b in ('G','BP','RP'):
    z=np.load(p('gaia','gaia_%s_dr4.npz'%b)); print(b, list(z.keys())[:12], len(z['phase']))
Z={b:np.load(p('gaia','gaia_%s_dr4.npz'%b)) for b in ('G','BP','RP')}
for b in Z: print(b,'norm',Z[b]['norm'],'flux med',np.median(Z[b]['flux']))
bp,rp=Z['BP'],Z['RP']
# match by bjd within 1 min
ib=[];ir=[]
for i,t in enumerate(bp['bjd']):
    j=np.argmin(abs(rp['bjd']-t))
    if abs(rp['bjd'][j]-t)<1/1440.: ib.append(i); ir.append(j)
ib,ir=np.array(ib),np.array(ir)
fb=bp['flux'][ib]*bp['norm']; fr=rp['flux'][ir]*rp['norm']; ph=bp['phase'][ib]%1
c=-2.5*np.log10(fb/fr)+L.ZP['BP']['vega']-L.ZP['RP']['vega']
oo=(abs(ph-0.25)<0.12)|(abs(ph-0.75)<0.12)
print('paired n',len(c),'median BP-RP all %.3f; quadrature (n=%d) %.3f; mean-flux colour %.3f'%(np.median(c),oo.sum(),np.median(c[oo]),
   -2.5*np.log10(np.mean(fb)/np.mean(fr))+L.ZP['BP']['vega']-L.ZP['RP']['vega']))
