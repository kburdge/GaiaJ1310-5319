"""Gaia DR4 colour-magnitude diagram: J1310-5319, ZTF J2130+4420 and ZTF J2055+4651, each observed and dereddened, DR4 only.
Run from scripts/:  python fig_cmd.py   -> figures/cmd_v2.{pdf,png}
(first, once: python cmd_extinction.py -> data/cmd_extinction.json)

Inputs (read-only)
  background : Gaia DR4 100-pc sample (external, PATHS['cmd_background']; selection: parallax > 10 AND parallax_over_error > 10 AND ruwe < 1.4
               AND visibility_periods_used >= 10 AND phot_g_mean_flux_over_error > 50 AND phot_bp_mean_flux_over_error > 10 AND
               phot_rp_mean_flux_over_error > 10 AND bp_rp IS NOT NULL), M_G = G + 5 log10(plx/mas) - 10,
               2D histogram 200 (BP-RP, -1..5) x 260 (M_G, -1..18.5) bins, log grey scale.  The plotted range is trimmed (XL, YL below); the binning is not.
  targets    : Gaia DR4 gaia_source rows (external, PATHS['gaia_lean'], HEALPix-region parquet layout; phot_g_mean_mag, bp_rp, parallax, parallax_error; archive values, as for the background).
               Plotted only if parallax > 0 and parallax/parallax_error >= 5 (catalogue values).  ZTF J1946+3203 fails (1.7) and is not plotted.
  parallax   : catalogue parallax - tentative_parallax_bias (data/cmd_parallax_bias.csv, ESA archive), error x 1.3 (+) 0.010 mas, EDSD prior
               L = 1.5 kpc (dr4lib.py; manuscript Sect. 2).  Point at the posterior median distance, M_G error bar = 16-84 per cent.
  extinction : data/cmd_extinction.json (F99 R_V = 3.1, DR4 v3.5 passbands, OpenWD SdB spectral shapes).  J1310: A_V = 1.38 (50 kK).
               Comparison systems (key "comparison"): PUBLISHED reddening, A_V = 3.1 E(B-V): ZTF J2130+4420 E(B-V) = 0.18 (Kupfer et al.
               2020, ApJ 891, 45; 40 kK shape), ZTF J2055+4651 E(44-55) = 0.559 (Kupfer et al. 2020, ApJL 898, L25; 35 kK shape).
               Open symbol = observed, filled = dereddened, joined by the reddening vector in the system's colour.
  reference  : Culpan et al. (2022, A&A 662, A40) Table 1 criteria 1 and 4 (EDR3 hot-subluminous-star CMD region and main-sequence rejection
               cubic, the region fainter than the cubic is kept), drawn as an outline."""
import os, sys, glob, json, numpy as np, pandas as pd, pyarrow.parquet as pq
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from paths import PATHS
import style as st, dr4lib as D4
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D

LEAN = PATHS['gaia_lean']
BG = PATHS['cmd_background']
CX, CY, NB = (-1.0, 5.0), (-1.0, 18.5), (260, 200)
XL, YL = (-1.0, 3.1), (15.5, -1.0)                  # trimmed plotted range (BP-RP, M_G)
SYS = [('J1310-5319', 6068009304224118272), ('ZTF J2130+4420', 1970951356755394688),
       ('ZTF J2055+4651', 2163801981105229184), ('ZTF J1946+3203', 2034582328046714880)]
K_INFL, S_SYS = 1.3, 0.010

_regs = {os.path.basename(p)[len('region_'):]: p for p in glob.glob(LEAN + '/region_*')}
def hpcode(sid):
    pix = int(sid) >> 35; r = pix & ((1 << 24) - 1)
    return "0123456789AB"[pix >> 24] + ''.join(str((r >> (2*(11-i))) & 3) for i in range(12))
def lean_row(sid):
    c = hpcode(sid); reg = max([k for k in _regs if c.startswith(k)], key=len)
    for f in sorted(glob.glob(_regs[reg] + '/sector_*.parquet')):
        t = pq.read_table(f, filters=[('source_id', '==', np.int64(sid))])
        if t.num_rows:
            assert t.num_rows == 1 and t.column('source_id')[0].as_py() == int(sid)     # check as int64 (a pandas row would cast it to float)
            return t.drop(['source_id']).to_pandas().iloc[0]
    raise SystemExit('not found %d' % sid)

bias = pd.read_csv(os.path.join(HERE, 'data', 'cmd_parallax_bias.csv'), comment='#', dtype={'source_id': np.int64}).set_index('source_id')
EXT = json.load(open(os.path.join(HERE, 'data', 'cmd_extinction.json')))
rows = []
for name, sid in SYS:
    r = lean_row(sid); plx, e = float(r.parallax), float(r.parallax_error); poe = plx/e
    ok = plx > 0 and poe >= 5
    Z = float(bias.loc[sid, 'tentative_parallax_bias']); pc = plx - Z; ec = np.hypot(K_INFL*e, S_SYS)
    rg, cdf = D4.dist_grid(plx=pc, sig=ec, rmax=20.0, n=400001); d16, d50, d84 = np.interp([0.1587, 0.5, 0.8413], cdf, rg)
    G, c = float(r.phot_g_mean_mag), float(r.bp_rp)
    MG = G - 5*np.log10(d50*100.0)                     # d in kpc -> 5 log10(d/10 pc)
    rows.append(dict(name=name, sid=sid, G=G, bp_rp=c, plx=plx, eplx=e, poe=poe, ok=ok, Z=Z, plx_c=pc, eplx_c=ec,
                     d16=d16, d50=d50, d84=d84, MG=MG, MG_bright=G - 5*np.log10(d84*100), MG_faint=G - 5*np.log10(d16*100)))
T = pd.DataFrame(rows); pd.set_option('display.width', 250)
print(T.to_string(float_format=lambda x: '%.4f' % x))
j = T.iloc[0]; c0 = j.bp_rp - EXT['E_BPRP']; MG0 = j.MG - EXT['A_G']
DERED = {}
for _, r in T.iloc[1:].iterrows():
    if not r.ok: continue
    e = EXT['comparison'][r['name']]; DERED[r['name']] = (r.bp_rp - e['E_BPRP'], r.MG - e['A_G'])
    print('%s: observed (%.3f, %.3f) [+%.3f/-%.3f]; E(B-V) %.3f -> A_V %.3f, A_G %.4f, E(BP-RP) %.4f -> dereddened (%.3f, %.3f); '
          'E(B-V) +-err -> A_G %.3f..%.3f, E(BP-RP) %.3f..%.3f' % (r['name'], r.bp_rp, r.MG, r.MG_faint - r.MG, r.MG - r.MG_bright, e['EBV'],
          e['A_V'], e['A_G'], e['E_BPRP'], *DERED[r['name']], e['A_G_lo'], e['A_G_hi'], e['E_BPRP_lo'], e['E_BPRP_hi']))
print('J1310: observed (BP-RP, M_G) = (%.3f, %.3f) [+%.3f/-%.3f]; A_G = %.4f, E(BP-RP) = %.4f -> dereddened (%.3f, %.3f); '
      'A_V +-0.10 -> A_G %.3f..%.3f, E(BP-RP) %.3f..%.3f' % (j.bp_rp, j.MG, j.MG_faint - j.MG, j.MG - j.MG_bright, EXT['A_G'], EXT['E_BPRP'], c0, MG0,
                                                              EXT['A_G_lo'], EXT['A_G_hi'], EXT['E_BPRP_lo'], EXT['E_BPRP_hi']))

# ---- background histogram (convention of 04_figures.cmd_panel)
bg = pd.read_parquet(BG, columns=['source_id', 'M_G', 'bp_rp']); assert bg.source_id.dtype == np.int64; NBG = len(bg)
H = np.histogram2d(bg.M_G.values, bg.bp_rp.values, bins=NB, range=(CY, CX))[0]
CMAP = LinearSegmentedColormap.from_list('g', ['#d4d4d4', '#9a9a9a', '#5a5a5a', '#1e1e1e']); CMAP.set_bad('w')
print('background: %d stars' % NBG)

fig, (ax, az) = plt.subplots(2, 1, figsize=(st.W1, 5.1), gridspec_kw=dict(height_ratios=[1.55, 1.0], hspace=0.3))
ZX, ZY = (-0.75, 0.6), (6.0, 3.0)                    # zoom panel (b)
# Culpan et al. 2022, Table 1: criterion 1 box (-0.7 <= BP-RP <= 0.7, -5 <= M_G <= 7) and criterion 4 cubic; kept: fainter than the cubic
cub = lambda x: 17.7*x**3 - 6.9*x**2 + 7.35*x + 1.95
xx = np.linspace(-0.7, 0.55935, 500); yb = np.maximum(cub(xx), -5.0)      # cubic reaches M_G = 7 at BP-RP = 0.5594
px = np.concatenate([[-0.7], xx, [-0.7]]); py = np.concatenate([[7.0], yb, [7.0]])
C_REF = st.C_D; C_J, C_2130, C_2055 = st.C_B, st.C_A, st.C_C
LS_REF = (0, (3, 1.5))
for a_, big in ((ax, True), (az, False)):
    a_.imshow(np.ma.masked_less(H, 0.5), origin='lower', extent=(CX[0], CX[1], CY[0], CY[1]), aspect='auto', cmap=CMAP,
              norm=LogNorm(vmin=1, vmax=H.max()), interpolation='nearest', zorder=1, rasterized=True)
    a_.plot(px, py, color=C_REF, lw=0.9, ls=LS_REF, zorder=3)
    ms_s, ms_c = (8, 4.0) if big else (8.5, 5.0)
    # each system: observed (open) -> dereddened (filled), joined by its reddening vector in the system colour
    for _, r in T.iloc[1:].iterrows():
        if not r.ok: continue
        col, mk = (C_2130, 'o') if '2130' in r['name'] else (C_2055, 's')
        xd, yd = DERED[r['name']]
        a_.annotate('', xy=(xd, yd), xytext=(r.bp_rp, r.MG), arrowprops=dict(arrowstyle='-|>', color=col, lw=0.8, shrinkA=ms_c/2+0.5,
                    shrinkB=ms_c/2+1.5, mutation_scale=7), zorder=4)
        for x, y, fc in ((r.bp_rp, r.MG, 'w'), (xd, yd, col)):
            a_.errorbar([x], [y], yerr=[[r.MG - r.MG_bright], [r.MG_faint - r.MG]], fmt='none', ecolor=col, elinewidth=0.8, capsize=0, zorder=5)
            a_.plot([x], [y], marker=mk, ms=ms_c, mfc=fc, mec=col if fc == 'w' else 'k', mew=0.8 if fc == 'w' else 0.5, ls='none', zorder=6)
    a_.annotate('', xy=(c0, MG0), xytext=(j.bp_rp, j.MG), arrowprops=dict(arrowstyle='-|>', color=C_J, lw=0.8, shrinkA=ms_s/2+0.5,
                shrinkB=ms_s/2+1.5, mutation_scale=7), zorder=4)
    for x, y, fc in ((j.bp_rp, j.MG, 'w'), (c0, MG0, C_J)):
        a_.errorbar([x], [y], yerr=[[j.MG - j.MG_bright], [j.MG_faint - j.MG]], fmt='none', ecolor=C_J, elinewidth=0.9, capsize=0, zorder=5)
        a_.plot([x], [y], marker='*', ms=ms_s, mfc=fc, mec=C_J if fc == 'w' else 'k', mew=0.8 if fc == 'w' else 0.5, ls='none', zorder=6)
    a_.set_ylabel(r'$M_G$ (mag)')
ax.set_xlim(*XL); ax.set_ylim(*YL); az.set_xlim(*ZX); az.set_ylim(*ZY)
for a_ in (ax, az): a_.set_xlabel(r'$G_{\rm BP}-G_{\rm RP}$ (mag)')
ax.add_patch(plt.Rectangle((ZX[0], ZY[1]), ZX[1]-ZX[0], ZY[0]-ZY[1], fill=False, ec='k', lw=0.6, zorder=7))
for a_, t, x_ in ((ax, '(a)', 0.035), (az, '(b)', 0.075)): a_.text(x_, 0.035, t, transform=a_.transAxes, ha='left', va='bottom', fontsize=8)
h = [Line2D([], [], marker='*', ms=8, mfc=C_J, mec='k', mew=0.5, ls='none'),
     Line2D([], [], marker='o', ms=4.0, color=C_2130, mec='k', mew=0.5, ls='none'),
     Line2D([], [], marker='s', ms=4.0, color=C_2055, mec='k', mew=0.5, ls='none'),
     Line2D([], [], marker='o', ms=4.0, mfc='w', mec='0.3', mew=0.8, ls='none'),
     Line2D([], [], marker='o', ms=4.0, mfc='0.3', mec='k', mew=0.5, ls='none'),
     Line2D([], [], color=C_REF, lw=0.9, ls=LS_REF)]
lab = ['J1310$-$5319', 'ZTF J2130+4420', 'ZTF J2055+4651', 'observed', 'dereddened', 'Culpan et al. (2022)']
ax.legend(h, lab, loc='upper right', handlelength=1.4, handletextpad=0.4, borderaxespad=0.3, labelspacing=0.35, frameon=True, framealpha=1.0, facecolor='w', edgecolor='none', fancybox=False, borderpad=0.3).set_zorder(8)
st.save(fig, 'cmd_v2')
