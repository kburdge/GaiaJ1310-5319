"""Why J1310-5319 is absent from the Gaia-based hot-subdwarf and white-dwarf catalogues (Discussion).  Provenance for the numbers.
Run: python catalog_criteria.py  -> prints, and writes data/catalog_criteria.txt
DR2 / EDR3 values are used ONLY here, to evaluate the published criteria of catalogues built on those releases; all other
photometry in the paper is DR4.  Anonymous ESA Gaia archive TAP (sync); same source_id in DR2, EDR3/DR3 and DR4
(gaiadr3.dr2_neighbourhood: DR2 6068009304224118272 -> DR3 6068009304224118272, 0.05 mas, dmag -0.03).
Criteria (verbatim sources, arXiv TeX):
  Geier et al. 2019 (A&A 621, A38; arXiv:1810.09321) Sect. 3.1-3.5: G < 19, BP-RP < 0.7, e_PLX < 20 %, -1 < M_G < 7,
     M_G >= 16 (BP-RP) - 1.8 for M_G > 3.8; RPM: 5 < H_G < 15 and BP-RP < -0.05; excess factor < 1.7 + 0.06 (BP-RP)^2;
     "For objects with density values higher than 50 000 we applied as stricter quality criterion a parallax uncertainty
     e_PLX better than 10%" (density = DR2 sources per deg^2 in ~10' x 10' tiles, Gentile Fusillo et al. 2019 Sect. 2).
  Geier 2020 (A&A 635, A193): compilation of spectroscopically known hot subdwarfs (no selection to evaluate).
  Culpan et al. 2022 (A&A 662, A40; arXiv:2203.07938) Table 1 + Sect. 3.1: -0.7 <= BP-RP <= 0.7, -5 <= M_G <= 7, plx > 0,
     plx/err > 5, sigma5d_max < 1.5, |C*| < 0.6, main-sequence cubic (kept side fainter, their Fig. 2/4), neighbours
     within 5": target >= 70 % of the G flux, else plx error < 10 % and strict cubic (criterion 5).
  Gentile Fusillo et al. 2019 Eq. 3: M_G > 5.93 + 5.047 (BP-RP);  2021 Eq. 1: M_G > 6 + 5 (BP-RP)."""
import os, io, numpy as np, pandas as pd, urllib.request, urllib.parse
TAP = 'https://gea.esac.esa.int/tap-server/tap/sync'
SID, RA, DEC = 6068009304224118272, 197.58226660006176, -53.324835465541355
def q(adql):
    d = urllib.parse.urlencode(dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', QUERY=adql)).encode()
    return pd.read_csv(io.BytesIO(urllib.request.urlopen(TAP, d, timeout=300).read()))
out = []
def p(*a): s = ' '.join(str(x) for x in a); print(s); out.append(s)

d2 = q("SELECT source_id,phot_g_mean_mag,bp_rp,parallax,parallax_error,parallax_over_error,phot_bp_rp_excess_factor,pmra,pmdec,"
       "visibility_periods_used,astrometric_excess_noise FROM gaiadr2.gaia_source WHERE source_id=%d" % SID).iloc[0]
ruwe2 = q("SELECT ruwe FROM gaiadr2.ruwe WHERE source_id=%d" % SID).ruwe[0]
e3 = q("SELECT source_id,phot_g_mean_mag,bp_rp,parallax,parallax_over_error,phot_bp_rp_excess_factor,astrometric_sigma5d_max,ruwe,"
       "pmra,pmdec,visibility_periods_used FROM gaiadr3.gaia_source WHERE source_id=%d" % SID).iloc[0]
nb = q("SELECT source_id,phot_g_mean_mag,DISTANCE(POINT(ra,dec),POINT(%.9f,%.9f))*3600 AS sep FROM gaiadr3.gaia_source "
       "WHERE 1=CONTAINS(POINT(ra,dec),CIRCLE(%.9f,%.9f,%.6f))" % (RA, DEC, RA, DEC, 5/3600.))
n5 = q("SELECT COUNT(*) AS n FROM gaiadr2.gaia_source WHERE 1=CONTAINS(POINT(ra,dec),CIRCLE(%.9f,%.9f,%.7f))" % (RA, DEC, 5/60.)).n[0]

p('DR2 :', d2.to_dict(), 'ruwe', ruwe2)
p('EDR3:', e3.to_dict())
G, c, w = d2.phot_g_mean_mag, d2.bp_rp, d2.parallax
MG = G + 5*np.log10(w/1000) + 5; mu = np.hypot(d2.pmra, d2.pmdec); HG = G + 5*(np.log10(mu/1000) + 1)
dens = n5/(np.pi*(5/60.)**2)
p('\nGeier+2019 (DR2): G<19 %s | BP-RP=%.3f<0.7 %s | e_plx=%.1f%%<20 %s | M_G=%.3f in (-1,7) %s | MS: M_G>=16c-1.8=%.2f %s'
  % (G < 19, c, c < 0.7, 100/d2.parallax_over_error, d2.parallax_over_error > 5, MG, -1 < MG < 7, 16*c - 1.8, MG >= 16*c - 1.8))
p('   excess %.3f < %.3f %s | density (5-arcmin count) %.0f deg^-2 > 5e4 -> needs e_plx<10%%: %.1f%% -> %s'
  % (d2.phot_bp_rp_excess_factor, 1.7 + 0.06*c**2, d2.phot_bp_rp_excess_factor < 1.7 + 0.06*c**2, dens, 100/d2.parallax_over_error,
     'PASS' if (dens <= 5e4 or d2.parallax_over_error > 10) else 'FAIL'))
p('   RPM route: H_G=%.2f in (5,15) %s | BP-RP<-0.05 %s' % (HG, 5 < HG < 15, c < -0.05))
p('   (Gentile Fusillo 2019 catalogue Density of its entries within 30 arcmin: 79,600-91,700 deg^-2, VizieR J/MNRAS/482/4570)')
G3, c3, w3 = e3.phot_g_mean_mag, e3.bp_rp, e3.parallax
MG3 = G3 + 5*np.log10(w3/1000) + 5
f = 1.154360 + 0.033772*c3 + 0.032277*c3**2 if c3 < 0.5 else None       # Riello et al. 2021 Table 2, BP-RP < 0.5
Cs = e3.phot_bp_rp_excess_factor - f
cub = 17.7*c3**3 - 6.9*c3**2 + 7.35*c3 + 1.95; strict = 12.0*c3**3 + 12.9*c3**2 + 6.8*c3 + 3.53
fl = 10**(-0.4*nb.phot_g_mean_mag); frac = fl[nb.source_id == SID].sum()/fl.sum()
p('\nCulpan+2022 (EDR3): BP-RP=%.3f %s | M_G=%.3f %s | plx/err=%.2f %s | sigma5d_max=%.3f %s | C*=%.4f %s | MS cubic %.2f, M_G fainter %s'
  % (c3, -0.7 <= c3 <= 0.7, MG3, -5 <= MG3 <= 7, e3.parallax_over_error, e3.parallax_over_error > 5, e3.astrometric_sigma5d_max,
     e3.astrometric_sigma5d_max < 1.5, Cs, abs(Cs) < 0.6, cub, MG3 > cub))
p('   5-arcsec neighbours:', nb.to_dict('records'), '-> target G-flux fraction %.3f (>=0.70: set 5b)' % frac)
p('   (if it were in set 5c: strict curve %.2f, M_G fainter %s)' % (strict, MG3 > strict))
p('\nGentile Fusillo 2019 (DR2): M_G > 5.93+5.047c = %.2f ? %s ; 2021 (EDR3): M_G > 6+5c = %.2f ? %s'
  % (5.93 + 5.047*c, MG > 5.93 + 5.047*c, 6 + 5*c3, MG3 > 6 + 5*c3))
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'catalog_criteria.txt'), 'w').write('\n'.join(out) + '\n')
