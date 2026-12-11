"""Full-response LISA S/N of Gaia J1310-5319: GBGPU 1.2.4 fast GB waveform (TDI-1 A,E) + lisatools 1.2.8 noise (env lisa, CPU).
S/N^2 = 4 df sum(|A|^2/S_A + |E|^2/S_E). Polarisation and initial phase marginalised (random), inclination, sky position,
distance and chirp mass drawn from our posteriors. Compared with the sky/pol/inclination-averaged analytic value
(16/5) A^2 T / S_n (Robson, Cornish & Liu 2019), A = 2(G Mc)^(5/3)(pi f)^(2/3)/(c^4 d)."""
import numpy as np, sys
from gbgpu.gbgpu import GBGPU
from lisatools.sensitivity import get_sensitivity, A1TDISens, E1TDISens, LISASens
import lisatools.detector as det
from astropy.coordinates import SkyCoord
import astropy.units as u
G=6.674e-11; c=2.998e8; Ms=1.989e30; kpc=3.0857e19; YR=3.15581498e7
rng=np.random.default_rng(2); N=int(sys.argv[1]) if len(sys.argv)>1 else 2000
P=2186.1167; f0=2/P; pdot=-2.96e-12; fdot=-2*pdot/P**2
q=rng.normal(0.686,0.048,N); mwd=rng.normal(0.698,0.057,N); md=q*mwd; mc=(mwd*md)**0.6/(mwd+md)**0.2
d=1/rng.normal(0.7292,0.0408,N)*kpc
amp=2*(G*mc*Ms)**(5/3)*(np.pi*f0)**(2/3)/(c**4*d)
iota=np.radians(rng.normal(79.2,1.1,N)); psi=rng.uniform(0,np.pi,N); phi0=rng.uniform(0,2*np.pi,N)
ec=SkyCoord(ra=197.58226*u.deg,dec=-53.32484*u.deg).barycentrictrueecliptic
lam=np.full(N,ec.lon.rad); beta=np.full(N,ec.lat.rad)
print('ecliptic lon, lat = %.3f, %.3f deg ; f_GW = %.5f mHz ; fdot = %.2e Hz/s'%(ec.lon.deg,ec.lat.deg,f0*1e3,fdot))
gb=GBGPU()
for T_yr in (4,):   # the packaged orbit file covers 5 yr only
    T=T_yr*YR
    gb.run_wave(amp,np.full(N,f0),np.full(N,fdot),np.zeros(N),phi0,iota,psi,lam,beta,N=256,T=T,dt=10.0)
    fr=np.asarray(gb.freqs); A=np.asarray(gb.A); E=np.asarray(gb.E); df=1/T
    for label,kw in (('instrument only',dict()),('with Galactic confusion (lisatools default model, Tobs)',dict(stochastic_params=(T,)))):
        SA=get_sensitivity(fr,sens_fn=A1TDISens,**kw); SE=get_sensitivity(fr,sens_fn=E1TDISens,**kw)
        snr=np.sqrt(4*df*np.sum(np.abs(A)**2/SA+np.abs(E)**2/SE,axis=1))
        Sn=get_sensitivity(np.array([f0]),sens_fn=LISASens,**kw)[0]
        avg=amp*np.sqrt(3.2*T/Sn)
        p=np.percentile(snr,[2.5,16,50,84,97.5]); pa=np.percentile(avg,[16,50,84])
        print('T=%2d yr %-58s full response S/N %.2f [16-84 %.2f-%.2f] [95%% %.2f-%.2f] P(>7)=%.3f | averaged analytic %.2f [%.2f-%.2f] | sqrt(Sn)=%.3e'%(T_yr,label,p[2],p[1],p[3],p[0],p[4],np.mean(snr>7),pa[1],pa[0],pa[2],np.sqrt(Sn)))
    # validation of the normalisation: random sky, pol, inclination for fixed amplitude must average (in S/N^2) to (16/5) A^2 T/S_n
    M=3000; a0=np.full(M,1e-22)
    gb.run_wave(a0,np.full(M,f0),np.zeros(M),np.zeros(M),rng.uniform(0,2*np.pi,M),np.arccos(rng.uniform(-1,1,M)),rng.uniform(0,np.pi,M),rng.uniform(0,2*np.pi,M),np.arcsin(rng.uniform(-1,1,M)),N=256,T=T,dt=10.0)
    fr=np.asarray(gb.freqs); SA=get_sensitivity(fr,sens_fn=A1TDISens); SE=get_sensitivity(fr,sens_fn=E1TDISens)
    s2=4*df*np.sum(np.abs(np.asarray(gb.A))**2/SA+np.abs(np.asarray(gb.E))**2/SE,axis=1)
    Sn=get_sensitivity(np.array([f0]),sens_fn=LISASens)[0]
    print('   normalisation check: <S/N^2>_random / [(16/5) A^2 T / S_n] = %.3f'%(np.mean(s2)/(3.2*1e-44*T/Sn)))
