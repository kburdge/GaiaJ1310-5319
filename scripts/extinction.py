"""Edenhofer+2023 extinction toward J1310-5319 (Gaia DR4 6068009304224118272).
Usage: python extinction.py   -> data/sed/extinction_profile.csv, data/sed/extinction_profile.png, prints summary
Needs the Edenhofer et al. (2024) map in PATHS['dustmaps'] (dustmaps: edenhofer2023.fetch(), main map and the 2 kpc flavour).

Map unit: unitless "E" of Zhang, Green & Rix 2023.  A_V = A(540 nm) = 2.8 * E (Edenhofer+ 2024, Sect. 5:
"multiplied the unitless ZGR23 extinction by a factor of 2.8").  E(B-V) quoted here is A_V/3.1 (convention, not from the map).
Main map: 69-1250 pc.  'less_data_but_2kpc' flavour: to 2 kpc, fewer stars, authors advise the main map inside its volume.
Both integrated maps include the separately released inner 69 pc layer (dustmaps adds it when integrated=True).
"""
import os, warnings; warnings.simplefilter('ignore')
import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from dustmaps.config import config
HERE = os.path.dirname(os.path.abspath(__file__))
from paths import PATHS, p
config['data_dir'] = PATHS['dustmaps']
from dustmaps.edenhofer2023 import Edenhofer2023Query

RA, DEC = 197.582263, -53.324835          # ICRS
PLX, EPLX = 0.674, 0.030                  # Gaia DR4 parallax, mas
AV_PER_E = 2.8
c0 = SkyCoord(RA*u.deg, DEC*u.deg, frame='icrs').galactic
l0, b0 = c0.l.deg, c0.b.deg
d0, dlo, dhi = 1e3/PLX, 1e3/(PLX+EPLX), 1e3/(PLX-EPLX)
print('l, b = %.4f, %+.4f deg;  d = 1/plx = %.0f pc (1 sigma %.0f-%.0f);  z = %.0f pc' % (l0, b0, d0, dlo, dhi, d0*np.sin(np.radians(b0))))

dist = np.arange(70., 2000.1, 10.)
# neighbouring sightlines: ring of 8 at 0.25 deg (map angular pixel ~0.23 deg at nside 256) for the angular scatter
ang = np.radians(np.arange(8)*45.); R = 0.25
ring = [(l0 + R*np.cos(a)/np.cos(np.radians(b0)), b0 + R*np.sin(a)) for a in ang]
out = {'dist_pc': dist}
for flav in ('main', 'less_data_but_2kpc'):
    q = Edenhofer2023Query(integrated=True, flavor=flav)
    rmax = q.distances.max().value if hasattr(q, 'distances') else np.nan
    print('\n[%s]  integrated map, outer radius %.0f pc' % (flav, rmax), flush=True)
    def cum(l, b, d):
        d = np.atleast_1d(d).astype(float)
        e = q.query(SkyCoord(np.full(d.size, l)*u.deg, np.full(d.size, b)*u.deg, distance=d*u.pc, frame='galactic'), mode='mean')
        return np.asarray(e, float)
    e = cum(l0, b0, dist); out['E_' + flav] = e
    er = np.array([cum(l, b, dist) for l, b in ring]); out['Ering_med_' + flav] = np.nanmedian(er, 0); out['Ering_std_' + flav] = np.nanstd(er, 0)
    for d in (250., 500., 750., 1000., 1240., dlo, d0, dhi, 1990.):
        v = cum(l0, b0, d)[0]; vr = np.array([cum(l, b, d)[0] for l, b in ring])
        print('  d = %6.0f pc:  E = %.4f  A_V = %.3f  E(B-V)=A_V/3.1 = %.3f   | ring of 8 at 0.25 deg: A_V median %.3f, rms %.3f, min %.3f, max %.3f'
              % (d, v, AV_PER_E*v, AV_PER_E*v/3.1, AV_PER_E*np.nanmedian(vr), AV_PER_E*np.nanstd(vr), AV_PER_E*np.nanmin(vr), AV_PER_E*np.nanmax(vr)))
    del q

import pandas as pd
pd.DataFrame(out).to_csv(p('sed', 'extinction_profile.csv'), index=False, float_format='%.5f')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7.5, 4.6))
for flav, col, lab in (('main', 'C0', 'main map (to 1.25 kpc)'), ('less_data_but_2kpc', 'C1', '2 kpc reconstruction (less data)')):
    y = AV_PER_E*out['E_' + flav]; ax.plot(dist, y, col, lw=1.8, label=lab)
    m, s = AV_PER_E*out['Ering_med_' + flav], AV_PER_E*out['Ering_std_' + flav]
    ax.fill_between(dist, m - s, m + s, color=col, alpha=.18, lw=0)
ax.axvspan(dlo, dhi, color='0.6', alpha=.3, lw=0); ax.axvline(d0, color='0.3', lw=1, ls='--', label='star: 1/parallax, ±1σ')
ax.axvline(1250, color='C0', lw=.8, ls=':')
ax.set(xlabel='distance (pc)', ylabel=r'cumulative $A_V$ = 2.8 E (mag)', xlim=(0, 2000),
       title='Edenhofer+ dust toward J1310−5319 (l=%.2f, b=%+.2f)\nbands: rms of 8 sightlines 0.25° away' % (l0, b0))
ax.legend(frameon=False, fontsize=9); ax.spines[['top', 'right']].set_visible(False); ax.grid(alpha=.25, lw=.6)
fig.tight_layout(); fig.savefig(p('sed', 'extinction_profile.png'), dpi=160)
print('\nwrote extinction_profile.csv, extinction_profile.png')
