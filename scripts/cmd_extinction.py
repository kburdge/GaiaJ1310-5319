"""Extinction coefficients for the CMD of J1310-5319 (fig_cmd.py), DR4 system only.
Run: python cmd_extinction.py   (needs dust_extinction) -> data/cmd_extinction.json
Method = the G-only photometric radius calculation (manuscript Sect. on extinction): spectral shape of the OpenWD sdO model 50 kK / log g 5.5 / log He/H 0,
reddened with the Fitzpatrick (1999) law, R_V = 3.1, photon-weighted through the official Gaia DR4 v3.5 G, BP, RP passbands (dust/dr4lib.py).
A_X = -2.5 log10( <f 10^(-0.4 A_V k)>_X / <f>_X ).  Adopted A_V = 1.38 +- 0.10 (manuscript; Edenhofer et al. 2024 2-kpc reconstruction).

Comparison systems (key "comparison"), published reddening converted with A_V = 3.1 E(B-V) and the same machinery, with an OpenWD SdB
spectrum near each star's published Teff (nearest completed grid point):
  ZTF J2130+4420: E(B-V) = 0.18 +- 0.02 (Kupfer et al. 2020, ApJ 891, 45, Sect. 5: Green et al. 2019 3D map at 1.2 kpc);
                  Teff = 42,400 K (their Table 2) -> OpenWD 40000/5.50/+0.00 (45000/5.50/+0.00 printed as a check).
  ZTF J2055+4651: E(44-55) = 0.559 +- 0.021 (Kupfer et al. 2020, ApJL 898, L25, Table 1: SED fit with the Fitzpatrick et al. 2019 law;
                  taken as E(B-V)); Teff = 33,700 K -> OpenWD 35000/5.50/-0.50.  Their Green et al. (2019) map value, E(g-r) = 0.46,
                  is "somewhat lower" (their words) and is not used.
  ZTF J1946+3203: Burdge et al. (2020, ApJ 905, 32, Table 4) give E(g-r) = 0.14 (Green et al. 2019) but it is not plotted (DR4 parallax
                  significant at 1.7 sigma; their 2.38 kpc distance is derived from the model radii and temperatures)."""
import os, sys, json, numpy as np, astropy.units as u
sys.dont_write_bytecode = True
from dust_extinction.parameter_averages import F99
from paths import PATHS; import dr4lib as D4
def load_openwd(teff=50000, logg=5.5, he=0.0):        # identical to dust/radius_G_dr4.py (default arguments)
    fn = os.path.join(PATHS['openwd'], 'grid_SdB_standard', 'T%d_g%.2f_log_helium_to_hydrogen%+.2f' % (teff, logg, he), 'spectrum.txt')
    a = np.loadtxt(fn); w, f = a[::20, 0], a[::20, 1]
    wx = np.arange(w[-1] + 5, 11200., 5.); fx = f[-1]*(wx/w[-1])**-4.0
    return np.concatenate([w, wx]), np.concatenate([f, fx])
wo, fo = load_openwd(); kext = F99(Rv=3.1)(1e4/wo/u.micron)
for b in ('G', 'BP', 'RP'):
    wb, tb = D4.PB[b]; print('%-2s passband %.0f-%.0f A ; spectrum %.0f-%.0f A ; coverage %.4f' % (b, wb[tb > 0].min(), wb[tb > 0].max(), wo.min(), wo.max(), D4.bandmean(wo, fo, b)[1]))
def A(av, b): return -2.5*np.log10(D4.bandmean(wo, fo*10**(-0.4*av*kext), b)[0]/D4.bandmean(wo, fo, b)[0])
out = {'A_V': 1.38, 'eA_V': 0.10, 'law': 'F99 R_V=3.1', 'spectrum': 'OpenWD SdB 50000/5.50/+0.00', 'passbands': 'Gaia DR4 v3.5'}
for av, tag in ((1.38, ''), (1.28, '_lo'), (1.48, '_hi')):
    for b in ('G', 'BP', 'RP'): out['A_%s%s' % (b, tag)] = round(A(av, b), 4)
    out['E_BPRP%s' % tag] = round(out['A_BP%s' % tag] - out['A_RP%s' % tag], 4)
def coeffs(av, wo, fo):
    k = F99(Rv=3.1)(1e4/wo/u.micron)
    A_ = {b: -2.5*np.log10(D4.bandmean(wo, fo*10**(-0.4*av*k), b)[0]/D4.bandmean(wo, fo, b)[0]) for b in ('G', 'BP', 'RP')}
    return round(A_['G'], 4), round(A_['BP'] - A_['RP'], 4)
COMP = {'ZTF J2130+4420': dict(EBV=0.18, eEBV=0.02, spec=(40000, 5.5, 0.0), check=(45000, 5.5, 0.0),
                               ref='Kupfer et al. 2020, ApJ 891, 45 (Green et al. 2019 map, 1.2 kpc)'),
        'ZTF J2055+4651': dict(EBV=0.559, eEBV=0.021, spec=(35000, 5.5, -0.5), check=(40000, 5.5, 0.0),
                               ref='Kupfer et al. 2020, ApJL 898, L25 (SED fit, E(44-55))')}
out['comparison'] = {}
for nm, c in COMP.items():
    w_, f_ = load_openwd(*c['spec']); wc, fc = load_openwd(*c['check'])
    av = round(3.1*c['EBV'], 4); e = dict(EBV=c['EBV'], eEBV=c['eEBV'], A_V=av, spectrum='OpenWD SdB %d/%.2f/%+.2f' % c['spec'], ref=c['ref'])
    e['A_G'], e['E_BPRP'] = coeffs(av, w_, f_)
    e['A_G_lo'], e['E_BPRP_lo'] = coeffs(3.1*(c['EBV'] - c['eEBV']), w_, f_)
    e['A_G_hi'], e['E_BPRP_hi'] = coeffs(3.1*(c['EBV'] + c['eEBV']), w_, f_)
    e['check_spectrum'] = 'OpenWD SdB %d/%.2f/%+.2f' % c['check']; e['A_G_check'], e['E_BPRP_check'] = coeffs(av, wc, fc)
    out['comparison'][nm] = e
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'cmd_extinction.json'), 'w'), indent=1)
