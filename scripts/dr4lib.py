"""Gaia DR4 photometric system (official v3.5 passbands and zero points) and the adopted distance posterior.  2026-12-08.

Source: https://www.cosmos.esa.int/web/gaia/dr4-passbands -> https://anonftp.cosmos.esa.int/pub/GAIA_PUBLIC_DATA/Gaia_DR4/gaia-dr4-passbands.zip
(downloaded 2026-12-08).  Files used: GaiaDR4_G_GBP_GRP_Passbands/ExtPhotSystemDR4_v3.5.txt
(lambda [nm], G, eG, BP, eBP, RP, eRP; 99.99 = undefined) and zeropt_v3.5.txt (band, ZP_Vega, err, ZP_AB, err, c_lambda, c_nu).
c_lambda [W m^-2 nm^-1 per e-/s] converts the DR4 flux in e-/s into the photon-weighted mean flux density
<f_lambda> = int f_lambda lambda T dlambda / int lambda T dlambda   (checked in dr4_check(): c_lambda = h c / (A int lambda T dlambda), A = 0.7278 m^2).
Nothing here uses DR3 passbands, DR3 zero points, or an empirical DR4->DR3 offset.
"""
import os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
from paths import PATHS
D = PATHS['dr4_passbands']           # unzipped gaia-dr4-passbands.zip (external; see README)
_pb = np.loadtxt(os.path.join(D, 'ExtPhotSystemDR4_v3.5.txt'))
PB = {}
for _b, _c in (('G', 1), ('BP', 3), ('RP', 5)):
    _t = np.where(_pb[:, _c] > 90, 0.0, _pb[:, _c])
    PB[_b] = (_pb[:, 0]*10.0, _t)                                  # wavelength in A, transmission
ZP = {}
for _l in open(os.path.join(D, 'zeropt_v3.5.txt')):
    _s = _l.split(); ZP[_s[0]] = dict(vega=float(_s[1]), evega=float(_s[2]), ab=float(_s[3]), eab=float(_s[4]),
                                      clam=float(_s[5])*100.0, cnu=float(_s[6])*1e3)   # erg/s/cm2/A and erg/s/cm2/Hz per e-/s


def flam_from_flux(flux_e, band='G'):
    """photon-weighted mean f_lambda [erg/s/cm2/A] from a DR4 flux in e-/s"""
    return flux_e*ZP[band]['clam']


def mag_from_flux(flux_e, band='G', system='vega'):
    return -2.5*np.log10(flux_e) + ZP[band][system]


def bandmean(w, f, band='G'):
    """photon-weighted mean of f(w) [w in A] through the DR4 passband; returns (mean, coverage)"""
    wb, tb = PB[band]; T = np.interp(w, wb, tb, left=0, right=0)
    return np.trapezoid(f*T*w, w)/np.trapezoid(T*w, w), np.trapezoid(T*w, w)/np.trapezoid(tb*wb, wb)


def pivot(band='G'):
    wb, tb = PB[band]; return np.sqrt(np.trapezoid(tb*wb, wb)/np.trapezoid(tb/wb, wb))


# ---- distance: EDSD posterior (prior d^2 exp(-d/L), L = 1.5 kpc) on the bias-corrected DR4 parallax; see gaia_distance.log sect. 6-7
PLX, EPLX, L_EDSD = 0.7292, 0.0408, 1.5


def dist_grid(plx=PLX, sig=EPLX, L=L_EDSD, rmax=6.0, n=600001):
    r = np.linspace(1e-3, rmax, n)
    logp = 2*np.log(r) - r/L - 0.5*((plx - 1.0/r)/sig)**2
    p = np.exp(logp - logp.max()); cdf = np.cumsum(p); cdf /= cdf[-1]
    return r, cdf


def sample_distance(n, rng, **kw):
    """n draws of the distance in kpc from the EDSD posterior (inverse-CDF sampling)"""
    r, cdf = dist_grid(**kw); return np.interp(rng.random(n), cdf, r)


def dr4_check():
    h, c, A = 6.62607015e-27, 2.99792458e10, 0.7278e4              # erg s, cm/s, cm^2
    for b in ('G', 'BP', 'RP'):
        wb, tb = PB[b]; integ = np.trapezoid(tb*wb*1e-8, wb)       # int lambda T dlambda, lambda in cm, dlambda in A
        cl = h*c/(A*integ)
        cnu = 3631e-23*10**(-0.4*ZP[b]['ab'])
        print('%-2s pivot %.1f A  ZP_Vega %.4f  ZP_AB %.4f  c_lam file %.5e  hc/(A int lam T dlam) %.5e  ratio %.4f | c_nu file %.5e from ZP_AB %.5e ratio %.5f | c_lam piv^2/c / c_nu %.5f'
              % (b, pivot(b), ZP[b]['vega'], ZP[b]['ab'], ZP[b]['clam'], cl, ZP[b]['clam']/cl, ZP[b]['cnu'], cnu, ZP[b]['cnu']/cnu,
                 ZP[b]['clam']*pivot(b)**2/2.99792458e18/ZP[b]['cnu']))
    r, cdf = dist_grid(); q = np.interp([0.1587, 0.5, 0.8413], cdf, r)
    print('EDSD L=%.1f kpc, plx %.4f +- %.4f: d = %.4f +%.4f -%.4f kpc' % (L_EDSD, PLX, EPLX, q[1], q[2]-q[1], q[1]-q[0]))


if __name__ == '__main__':
    dr4_check()
