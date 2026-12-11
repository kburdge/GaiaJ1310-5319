"""Adopted light-curve posterior: emcee chain mc_tl_t1 + mc_tl_t1b + mc_tl_t1c (30,000 steps x 32 walkers, burn-in 2000), reweighted exactly as
lcurve_fit/finalise.py: set A = K prior N(444.9,12.4) -> N(449.0,11.2); set B (ADOPTED) = A x synchronous v sin i = 274 +- 18 km/s.
load() returns a dict of per-sample arrays and the weights wA, wB.  Read-only.  RELEASE NOTE: these chains (superseded light-curve-only posterior sets A/B, ~77 MB) are NOT distributed;
chainlib is kept because timing_adopted.py uses set B for its GR comparison."""
import json, numpy as np
from paths import PATHS; LC = PATHS['lcurve_fit']+'/'; P_S = 2186.116742159644; GN = 6.674e-11; MSUN = 1.98847e30; RSUN = 6.957e8; C = 299792458.
egg = lambda x: 0.49*x**(2/3)/(0.6*x**(2/3)+np.log(1+x**(1/3)))
def wq(x, w, p):
    o = np.argsort(x); c = (np.cumsum(w[o])-0.5*w[o])/w.sum(); return np.interp(p, c, x[o])
def load(burn=2000):
    ch = np.concatenate([np.load(LC+x+'_chain.npy') for x in ('mc_tl_t1', 'mc_tl_t1b', 'mc_tl_t1c')]); lp = np.concatenate([np.load(LC+x+'_lnp.npy') for x in ('mc_tl_t1', 'mc_tl_t1b', 'mc_tl_t1c')])
    meta = json.load(open(LC+'mc_tl_t1_meta.json')); names = meta['free']; fl = ch[burn:].reshape(-1, ch.shape[2]); g = lambda k: fl[:, names.index(k)]
    q, inc, K = g('q'), g('iangle'), g('Kdonor'); si = np.sin(np.radians(inc)); a = K*1e3*(1+q)/si*P_S/(2*np.pi); mt = 4*np.pi**2*a**3/(GN*P_S**2)/MSUN
    mwd = mt/(1+q); md = q*mwd; vs = egg(q)*K*(1+q); K0, S0 = meta['Kprior']
    wA = np.exp(-0.5*((K-449.0)/11.2)**2+0.5*((K-K0)/S0)**2); wB = wA*np.exp(-0.5*((vs-274.)/18.)**2)
    mch = (mwd*md)**0.6/mt**0.2
    pdot_gr = -(96/5)*(2*np.pi)**(8/3)*(GN*mch*MSUN/C**3)**(5/3)*P_S**(-5/3)
    lpB = lp[burn:].reshape(-1)+np.log(np.maximum(wB, 1e-300)); kB = int(np.argmax(lpB))     # maximum-posterior sample of the adopted (set B) posterior
    k = np.unravel_index(np.argmax(lp), lp.shape)
    return dict(names=names, meta=meta, q=q, inc=inc, K=K, a=a/RSUN, mwd=mwd, md=md, rd=egg(q)*a/RSUN, vs=vs, mch=mch, pdot_gr=pdot_gr, wA=wA, wB=wB,
                fdisc=g('fdisc'), hrim=g('hrim'), map=dict(zip(names, ch[k])), mapB=dict(zip(names, fl[kB])), flat=fl)
if __name__ == '__main__':
    d = load()
    for nm in ('q', 'inc', 'rd', 'mwd', 'md', 'mch'):
        p = wq(d[nm], d['wB'], [0.16, 0.5, 0.84]); print('set B %-5s %.4f +%.4f -%.4f' % (nm, p[1], p[2]-p[1], p[1]-p[0]))
    for lab, w in (('A', d['wA']), ('B', d['wB'])):
        p = wq(d['pdot_gr'], w, [0.16, 0.5, 0.84])*1e12; print('set %s Pdot_GR = %.2f +%.2f -%.2f e-12' % (lab, p[1], p[2]-p[1], p[1]-p[0]))
