"""LISA S/N of Gaia J1310-5319 (env legwork for the Robson+2019 PSD; numpy otherwise).
S/N^2 = (16/5) A^2 T / S_n(f) x G,   A = 2 (G Mc)^(5/3) (pi f)^(2/3) / (c^4 d)   [h+ = A(1+cos^2 i), hx = 2 A cos i]
(sky-, polarisation- and inclination-averaged form of Robson, Cornish & Liu 2019; same as LEGWORK's averaged S/N),
G = geometry factor = [ (1+cos^2 i)^2/4 + cos^2 i ] / (4/5) x 0.99, where 0.99 is the sky-position/polarisation-marginalised
factor at ecliptic (lon, lat) = (220.4, -41.6) deg from the full GBGPU TDI response (lisa_snr_gbgpu.py: specific/random = 0.375 in
S/N^2 against 0.379 from inclination alone).  ADOPTED VERSION (2026-12-09): q, M_WD, i drawn JOINTLY from the adopted posterior samples
(adopted.py: per-CCD Roche joint light-curve + spectrum fit; previously independent Gaussians for set B), and the distance from the EDSD posterior
(L = 1.5 kpc, dr4lib.py; 2026-12-08, previously 1/parallax draws)."""
import numpy as np, astropy.units as u
from legwork import psd
G_=6.674e-11; c=2.998e8; Ms=1.989e30; kpc=3.0857e19; YR=3.15581498e7
rng=np.random.default_rng(3); N=200000; P=2186.1167; f=2/P
import adopted as AD
AP=AD.load(); kk=rng.integers(0,len(AP['q']),N); q=AP['q'][kk]; mwd=AP['mwd'][kk]; md=q*mwd; mc=(mwd*md)**0.6/(mwd+md)**0.2
import dr4lib as D4
d=D4.sample_distance(N,rng)*kpc; ci=np.cos(np.radians(AP['inc'][kk]))
A=2*(G_*mc*Ms)**(5/3)*(np.pi*f)**(2/3)/(c**4*d)
geo=((1+ci**2)**2/4+ci**2)/0.8*0.99
def rep(x): p=np.percentile(x,[2.5,16,50,84,97.5]); return '%.1f [68%%: %.1f-%.1f; 95%%: %.1f-%.1f] P(>7)=%.2f'%(p[2],p[1],p[3],p[0],p[4],np.mean(x>7))
print('f_GW %.4f mHz; A = %.2e (+%.1e/-%.1e); chirp mass %.3f +- %.3f; geometry factor on S/N: %.3f'%(f*1e3,np.median(A),np.percentile(A,84)-np.median(A),np.median(A)-np.percentile(A,16),np.median(mc),np.std(mc),np.median(np.sqrt(geo))))
for T in (4,10):
    for conf in ('robson19','karnesis21',None):
        tt=min(T,4) if conf=='robson19' else T      # Robson+19 confusion fit is tabulated to 4 yr only
        Sn=psd.lisa_psd(f*u.Hz,t_obs=tt*u.yr,confusion_noise=conf).value
        avg=np.sqrt(16/5*A**2*T*YR/Sn)
        print('T=%2d yr confusion=%-10s sqrt(Sn)=%.2e  averaged S/N %s | this source S/N %s'%(T,conf,np.sqrt(Sn),rep(avg),rep(avg*np.sqrt(geo))))
# GR period derivative (point masses, circular) and the conservative mass-transfer term
pdot=-(96/5)*(2*np.pi)**(8/3)*(G_*mc*Ms/c**3)**(5/3)*P**(-5/3); p=np.percentile(pdot,[16,50,84])*1e12
print('GR Pdot = %.2f +%.2f -%.2f e-12 s/s ; measured -3.07 +- 0.35 ; measured-GR = %+.2f +- %.2f'%(p[1],p[2]-p[1],p[1]-p[0],-3.07-p[1],np.hypot(0.35,(p[2]-p[0])/2)))
mt=3*P*(1e-9/YR)*(1-np.median(q))/np.median(md)
print('conservative mass transfer: Pdot_MT = %+.2e s/s per 1e-9 Msun/yr (%.1f %% of |GR|); 2-sigma limit |Mdot| < %.1e Msun/yr'%(mt,100*mt/abs(p[1]*1e-12),(-3.07-p[1]+2*np.hypot(0.35,(p[2]-p[0])/2))*1e-12/mt*1e-9))
