"""ADOPTED posterior (2026-12-09): joint light-curve + spectrum fit with the Roche-surface line-profile kernel and the per-CCD Gaia G photometry
("per-CCD Roche joint"; ensembles ccdroche1-3, 3 ensembles x 48 walkers x 3000 steps, burn-in 800; summary in data/posterior/ccdroche_summary.txt).
RELEASE NOTE: this repository distributes a random 25 % subset of the 316,800 post-burn-in samples (data/posterior/ccdroche_post_subset25.npz);
quantiles agree with the full chain to well within their Monte Carlo noise, but the last digit of a quoted number can differ.
The chain was sampled with light-curve coefficients integrated through an earlier version of the Gaia passbands; the paper quotes it
importance-reweighted to the coefficients integrated through the DR4 passbands (data/lcurve/coeffs_dr4.json).  The subset carries these weights
as the column w_dr4 (unit mean; chi2_LC_dr4 = light-curve chi2 with the DR4 coefficients), and load() returns them as 'w' (use_dr4=False: equal weights,
i.e. the chain as sampled).  load() returns per-sample arrays with the same keys as chainlib.load() where they exist (q, inc, K, a, mwd, md, rd, vs,
mch, pdot_gr, fdisc, hrim) plus teff, he, and the maximum-posterior parameter vector 'map' (light-curve + spectrum parameters).
"""
import numpy as np
from paths import p
POST = p('posterior', 'ccdroche_post_subset25.npz')
GN = 6.674e-11; MSUN = 1.98847e30; RSUN = 6.957e8; C = 299792458.
P_S = 2186.116150                             # period used by the joint fit for the masses (lcurve_fit lcmodel.P_S = jointlib.P_S)
egg = lambda x: 0.49*x**(2/3)/(0.6*x**(2/3)+np.log(1+x**(1/3)))


def wq(x, w, p):
    o = np.argsort(x); c = (np.cumsum(w[o])-0.5*w[o])/w.sum(); return np.interp(p, c, x[o])


def load(post=POST, use_dr4=True):
    z = np.load(post, allow_pickle=True); names = [str(x) for x in z['names']]; fl = z['flat']; g = lambda k: fl[:, names.index(k)]
    q, inc, K = g('q'), g('iangle'), g('Kdonor'); si = np.sin(np.radians(inc)); a = K*1e3*(1+q)/si*P_S/(2*np.pi); mt = 4*np.pi**2*a**3/(GN*P_S**2)/MSUN
    mwd = mt/(1+q); md = q*mwd; mch = (mwd*md)**0.6/mt**0.2
    pdot_gr = -(96/5)*(2*np.pi)**(8/3)*(GN*mch*MSUN/C**3)**(5/3)*P_S**(-5/3)
    k = int(np.argmax(z['lnp']))
    return dict(names=names, q=q, inc=inc, K=K, a=a/RSUN, mwd=mwd, md=md, rd=egg(q)*a/RSUN, vs=egg(q)*K*(1+q), mch=mch, pdot_gr=pdot_gr,
                fdisc=g('fdisc'), hrim=g('hrim'), teff=g('teff'), he=g('he'), w=(z['w_dr4'] if use_dr4 and 'w_dr4' in z.files else np.ones(len(q))), map=dict(zip(names, fl[k])), flat=fl,
                blobs=z['blobs'], lnp=z['lnp'])


if __name__ == '__main__':
    d = load(); w = d['w']
    for nm in ('q', 'inc', 'rd', 'mwd', 'md', 'mch', 'a', 'teff', 'he'):
        p = wq(d[nm], w, [0.16, 0.5, 0.84]); print('adopted %-5s %.4f +%.4f -%.4f' % (nm, p[1], p[2]-p[1], p[1]-p[0]))
    p = wq(d['pdot_gr'], w, [0.16, 0.5, 0.84])*1e12; print('adopted Pdot_GR = %.2f +%.2f -%.2f e-12' % (p[1], p[2]-p[1], p[1]-p[0]))
    print('MAP', {k: round(float(v), 4) for k, v in d['map'].items()})
