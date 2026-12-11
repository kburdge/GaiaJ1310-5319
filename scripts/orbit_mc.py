#!/usr/bin/env python
"""Galactic orbit of J1310-5319 (Gaia DR4 6068009304224118272): Monte Carlo over parallax, proper motion
(with the DR4 correlations) and systemic RV; orbit integration in McMillan (2017) and MWPotential2014.

Conventions
  U : positive toward the Galactic centre (right-handed U, V, W);  V : direction of rotation;  W : toward the NGP.
  Solar motion wrt LSR (U, V, W) = (11.1, 12.24, 7.25) km/s (Schoenrich, Binney & Dehnen 2010).
  z_sun = 20.8 pc (Bennett & Bovy 2019).  R0, v0 = those of the potential (McMillan17: 8.21 kpc, 233.1 km/s;
  MWPotential2014: 8.0 kpc, 220 km/s).  v_phi, L_z positive in the direction of Galactic rotation.
  phi: galpy convention, Sun at phi = 0, phi increasing in the direction of rotation.
  Axisymmetric potentials only: no bar, no spiral arms.

All draws: present-day kinematics, actions/periods and Staeckel-approximation orbit extrema.
A subset (--nint) plus the nominal orbit: direct numerical integration +-5 Gyr (McMillan17 costs ~0.7 s per orbit
per direction, so integrating every draw would take ~1 h on 4 cores).
Usage: orbit_mc.py --n 10000 --nsens 10000 --nint 1000 --nint-sens 100 --ncore 4
"""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
import argparse, sys, time, json
import numpy as np
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); import dr4lib as D4
from paths import p

# ---------------------------------------------------------------- inputs
RA, DEC = 197.582263, -53.324835
GL, GB = 305.789421, 9.442070
PLX_CAT, PLX_ZP = 0.673853, -0.055354
PLX_CORR = 0.7292                     # zero-point corrected
PLX_ERR = 0.0408                      # sqrt((1.3*0.0304)^2 + 0.010^2)
PMRA, PMRA_ERR = -5.1037, 0.0109
PMDEC, PMDEC_ERR = 1.0353, 0.0147
# gaiadr4.gaia_source row fetched 2026-12-08 (gaia_row/row.csv)
C_PLX_PMRA, C_PLX_PMDEC, C_PMRA_PMDEC = 0.08421137, 0.13009788, -0.010750534
GAMMA, GAMMA_ERR = -12.3, 10.1        # km/s, barycentric, V = gamma - K sin 2pi(phi - phi0); error = exposure jackknife
VGRAV = 2.22                          # km/s, gravitational redshift of the donor, adopted joint-fit median (data/posterior/derived_ccdroche.txt)
USUN, VSUN, WSUN = 11.1, 12.24, 7.25  # Schoenrich+ 2010
ZSUN = 0.0208                         # kpc, Bennett & Bovy 2019
KMAS = 4.740470463533349
TINT, NT = 5.0, 5001                  # Gyr each direction, output steps

# Bensby, Feltzing & Oey (2014, A&A 562, A71) App. A / Bensby+ (2003): sigU, sigV, sigW, Vasym, X (local)
BENSBY = {"thin": (35., 20., 16., -15., 0.85), "thick": (67., 38., 35., -46., 0.09),
          "halo": (160., 90., 90., -220., 0.0015), "hercules": (26., 9., 17., -51., 0.06)}


def get_pot(name):
    from galpy.potential import MWPotential2014
    from galpy.potential.mwpotentials import McMillan17
    if name == "McMillan17":
        return McMillan17, 8.21, 233.1
    return MWPotential2014, 8.0, 220.0


def draw(n, seed, plx0, gamma0, gamma_err, grav_on):
    rng = np.random.default_rng(seed)
    sig = np.array([PLX_ERR, PMRA_ERR, PMDEC_ERR])
    corr = np.array([[1, C_PLX_PMRA, C_PLX_PMDEC], [C_PLX_PMRA, 1, C_PMRA_PMDEC], [C_PLX_PMDEC, C_PMRA_PMDEC, 1]])
    cov = corr * np.outer(sig, sig)
    z = rng.multivariate_normal(np.zeros(3), cov, size=n)      # same deviates for every configuration (same seed)
    zr = rng.standard_normal(n)
    # 2026-12-08: distance from the EDSD posterior (prior d^2 exp(-d/L), L = 1.5 kpc; dust/dr4lib.py) instead of d = 1/plx.
    # The Gaussian parallax deviate is mapped to the same quantile of the distance posterior (large parallax <-> small distance),
    # which keeps its rank correlation with the proper-motion deviates.  "plx" in the output is 1/d (kept for bookkeeping).
    from scipy.special import ndtr
    r, cdf = D4.dist_grid(plx=plx0, sig=PLX_ERR)
    d = np.interp(1.0 - ndtr(z[:, 0] / PLX_ERR), cdf, r)
    nrej = 0
    vsys = gamma0 + gamma_err * zr - (VGRAV if grav_on else 0.0)
    return dict(plx=1.0 / d, d=d, pmra=PMRA + z[:, 1], pmdec=PMDEC + z[:, 2], rv=vsys, nrej=nrej, dmed=float(np.interp(0.5, cdf, r)))


def kinematics(d, pmra, pmdec, rv):
    """Heliocentric -> LSR (U toward GC, right-handed)."""
    from galpy.util import coords
    n = len(d)
    pml, pmb = coords.pmrapmdec_to_pmllpmbb(pmra, pmdec, np.full(n, RA), np.full(n, DEC), degree=True).T
    lb = coords.radec_to_lb(RA, DEC, degree=True)
    v = coords.vrpmllpmbb_to_vxvyvz(rv, pml, pmb, np.full(n, lb[0]), np.full(n, lb[1]), d, degree=True)
    return v[:, 0] + USUN, v[:, 1] + VSUN, v[:, 2] + WSUN, KMAS * np.hypot(pmra, pmdec) * d, lb


def _stk(args):
    """Present-day phase space + Staeckel-approximation actions, periods and orbit extrema (all draws)."""
    potname, d, pmra, pmdec, rv, delta = args
    import warnings
    warnings.simplefilter("ignore")
    from galpy.orbit import Orbit
    pot, ro, vo = get_pot(potname)
    n = len(d)
    vxvv = np.column_stack([np.full(n, RA), np.full(n, DEC), d, pmra, pmdec, rv])
    kw = dict(radec=True, ro=ro, vo=vo, zo=ZSUN, solarmotion=[-USUN, VSUN, WSUN])
    out = {}
    o = Orbit(vxvv, **kw)
    out["R"], out["z"], out["phi"] = o.R(), o.z(), np.degrees(o.phi())
    out["vR"], out["vphi"], out["vz"] = o.vR(), o.vT(), o.vz()
    out["Lz"] = o.Lz()
    out["E"] = o.E(pot=pot)
    for nm, f in (("JR", o.jr), ("Jz", o.jz), ("Tr", o.Tr), ("Tp", o.Tp), ("Tz", o.Tz)):
        out[nm] = f(pot=pot, type="staeckel", delta=delta, c=True)
    for nm, f in (("rperi_stk", o.rperi), ("rapo_stk", o.rap), ("ecc_stk", o.e), ("zmax_stk", o.zmax)):
        out[nm] = f(analytic=True, pot=pot, type="staeckel", delta=delta)
    return out


def _integ(args):
    """Direct numerical integration, TINT Gyr backward and forward (subset of draws)."""
    potname, d, pmra, pmdec, rv, keep = args
    import warnings
    warnings.simplefilter("ignore")
    from galpy.orbit import Orbit
    from galpy.util import conversion
    pot, ro, vo = get_pot(potname)
    n = len(d)
    vxvv = np.column_stack([np.full(n, RA), np.full(n, DEC), d, pmra, pmdec, rv])
    kw = dict(radec=True, ro=ro, vo=vo, zo=ZSUN, solarmotion=[-USUN, VSUN, WSUN])
    ts = np.linspace(0, TINT, NT) / conversion.time_in_Gyr(vo, ro)
    rmin, rmax, zmax, dE = np.full(n, np.inf), np.zeros(n), np.zeros(n), np.zeros(n)
    tper = np.zeros(n)
    paths = {}
    for sgn in (+1, -1):
        oo = Orbit(vxvv, **kw)
        oo.integrate(sgn * ts, pot, method="dop853_c")
        Rt, zt = oo.R(sgn * ts), oo.z(sgn * ts)
        rt = np.hypot(Rt, zt)
        rmin, rmax = np.minimum(rmin, rt.min(1)), np.maximum(rmax, rt.max(1))
        zmax = np.maximum(zmax, np.abs(zt).max(1))
        tt = sgn * ts[[0, NT // 2, NT - 1]]
        Et = oo.E(tt, pot=pot)
        dE = np.maximum(dE, np.abs(Et / Et[:, :1] - 1).max(1))
        if sgn > 0:   # azimuthal period from the accumulated azimuth over the forward integration
            ph = np.unwrap(oo.phi(ts), axis=1)
            tper = 2 * np.pi * TINT / np.abs(ph[:, -1] - ph[:, 0])
        if keep:
            paths[sgn] = dict(R=Rt[:keep].astype("f4"), z=zt[:keep].astype("f4"),
                              x=oo.x(sgn * ts)[:keep].astype("f4"), y=oo.y(sgn * ts)[:keep].astype("f4"))
    out = dict(rperi=rmin, rapo=rmax, ecc=(rmax - rmin) / (rmax + rmin), zmax=zmax, dE=dE, Tp_num=tper)
    return out, paths


def run_config(pool, potname, smp, ncore, nint, keep=0, chunk=25):
    import warnings
    warnings.simplefilter("ignore")
    from galpy.actionAngle import estimateDeltaStaeckel
    from galpy.orbit import Orbit
    from galpy.util import conversion
    pot, ro, vo = get_pot(potname)
    # focal length from the nominal orbit (sample 0 is replaced by nominal values by the caller)
    o = Orbit([RA, DEC, smp["d"][0], smp["pmra"][0], smp["pmdec"][0], smp["rv"][0]], radec=True, ro=ro, vo=vo,
              zo=ZSUN, solarmotion=[-USUN, VSUN, WSUN])
    ts = np.linspace(0, 1.0, 201) / conversion.time_in_Gyr(vo, ro)
    o.integrate(ts, pot, method="dop853_c")
    delta_est = float(estimateDeltaStaeckel(pot, o.R(ts, use_physical=False), o.z(ts, use_physical=False)))
    # galpy's estimate in its McMillan17 implementation comes out ~5 R0 (not credible for a local disc orbit;
    # MWPotential2014 gives ~0.55 R0 on the same orbit).  Fall back to the usual 0.45 R0 in that case; the
    # Staeckel extrema are checked against the direct integration either way.
    delta = delta_est if delta_est < 1.5 else 0.45
    aa = {}
    for dd in (delta_est, delta):
        aa[dd] = [float(np.atleast_1d(f(pot=pot, type="staeckel", delta=dd, c=True))[0]) for f in (o.jr, o.jz)]
    print(f"\n  [{potname}] Staeckel focal length: estimateDeltaStaeckel = {delta_est * ro:.2f} kpc, used {delta * ro:.2f} kpc; "
          f"nominal (J_R, J_z) with estimate: {aa[delta_est][0]:.2f}, {aa[delta_est][1]:.2f}; with used: "
          f"{aa[delta][0]:.2f}, {aa[delta][1]:.2f} kpc km/s")
    n = len(smp["d"])
    q = lambda i: (smp["d"][i], smp["pmra"][i], smp["pmdec"][i], smp["rv"][i])
    idx = np.array_split(np.arange(n), ncore)
    r1 = pool.map_async(_stk, [(potname,) + q(i) + (delta,) for i in idx])
    nint = min(nint, n)
    idx2 = [np.arange(i, min(i + chunk, nint)) for i in range(0, nint, chunk)]
    r2 = pool.map_async(_integ, [(potname,) + q(i) + (keep if j == 0 else 0,) for j, i in enumerate(idx2)], chunksize=1)
    r1, r2 = r1.get(), r2.get()
    out = {k: np.concatenate([r[k] for r in r1]) for k in r1[0]}
    out.update({k: np.concatenate([r[0][k] for r in r2]) for k in r2[0][0]})      # length nint
    U, V, W, vtan, lb = kinematics(smp["d"], smp["pmra"], smp["pmdec"], smp["rv"])
    out.update(U=U, V=V, W=W, vtan=vtan, d=smp["d"] * 1e3, plx=smp["plx"], rv=smp["rv"],
               vtot=np.sqrt(U**2 + V**2 + W**2), vperp=np.hypot(U, W))
    out["delta_kpc"] = delta * ro
    out["lb_check"] = np.array(lb)
    return out, r2[0][1]


def bensby(U, V, W, zscale=None):
    f = {}
    for k, (su, sv, sw, va, X) in BENSBY.items():
        f[k] = X / ((2 * np.pi) ** 1.5 * su * sv * sw) * np.exp(-U**2 / (2 * su**2) - (V - va)**2 / (2 * sv**2)
                                                                   - W**2 / (2 * sw**2))
    return f


def pct(x, w=None):
    if w is None:
        return np.percentile(x, [16, 50, 84])
    i = np.argsort(x)
    c = np.cumsum(w[i]) / w.sum()
    return np.interp([0.16, 0.5, 0.84], c, x[i])


def fmt(p, f="{:.2f}"):
    return (f + " (+" + f + " / -" + f + ")").format(p[1], p[2] - p[1], p[1] - p[0])


QUANT = [("d", "heliocentric distance [pc]", "{:.0f}"), ("vtan", "tangential velocity [km/s]", "{:.1f}"),
         ("rv", "systemic RV used [km/s]", "{:.1f}"),
         ("R", "R [kpc]", "{:.3f}"), ("z", "z [kpc]", "{:.3f}"), ("phi", "phi [deg]", "{:.2f}"),
         ("U", "U_LSR [km/s] (+ toward GC)", "{:.1f}"), ("V", "V_LSR [km/s]", "{:.1f}"), ("W", "W_LSR [km/s]", "{:.1f}"),
         ("vperp", "sqrt(U^2+W^2) [km/s]", "{:.1f}"), ("vtot", "|v_LSR| [km/s]", "{:.1f}"),
         ("vR", "v_R [km/s] (+ outward)", "{:.1f}"), ("vphi", "v_phi [km/s]", "{:.1f}"), ("vz", "v_z [km/s]", "{:.1f}"),
         ("rperi", "pericentre r [kpc] (num. int.)", "{:.2f}"), ("rapo", "apocentre r [kpc] (num. int.)", "{:.2f}"),
         ("ecc", "eccentricity (num. int.)", "{:.3f}"), ("zmax", "max |z| [kpc] (num. int.)", "{:.3f}"),
         ("Tp_num", "azim. period [Gyr] (num. int.)", "{:.4f}"),
         ("rperi_stk", "pericentre r [kpc] (Staeckel)", "{:.2f}"), ("rapo_stk", "apocentre r [kpc] (Staeckel)", "{:.2f}"),
         ("ecc_stk", "eccentricity (Staeckel)", "{:.3f}"), ("zmax_stk", "max |z| [kpc] (Staeckel)", "{:.3f}"),
         ("Lz", "L_z [kpc km/s]", "{:.0f}"), ("E", "E [km^2/s^2]", "{:.0f}"),
         ("JR", "J_R [kpc km/s]", "{:.1f}"), ("Jz", "J_z [kpc km/s]", "{:.2f}"),
         ("Tr", "radial period [Gyr] (Staeckel)", "{:.4f}"), ("Tp", "azim. period [Gyr] (Staeckel)", "{:.4f}"),
         ("Tz", "vertical period [Gyr] (Staeckel)", "{:.4f}")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--nsens", type=int, default=10000)
    ap.add_argument("--nint", type=int, default=1000, help="draws integrated numerically, main config")
    ap.add_argument("--nint-sens", type=int, default=100)
    ap.add_argument("--ncore", type=int, default=4)
    ap.add_argument("--seed", type=int, default=13105319)
    a = ap.parse_args()
    t0 = time.time()
    import galpy
    print(f"galpy {galpy.__version__}; python {sys.executable}; N main {a.n}, N sensitivity {a.nsens}; seed {a.seed}")
    print(f"gravitational redshift of donor = {VGRAV:.3f} km/s; gamma = {GAMMA} +- {GAMMA_ERR} km/s "
          f"-> v_sys = {GAMMA - VGRAV:.2f} km/s")
    print(f"integration {TINT} Gyr backward and forward, {NT} output steps each, dop853_c")
    configs = [  # name, potential, plx, gamma, grav_on, n
        ("MAIN  McMillan17, plx 0.7292, gamma -12.3, zgrav on", "McMillan17", PLX_CORR, GAMMA, True, a.n),
        ("MWPotential2014", "MWPotential2014", PLX_CORR, GAMMA, True, a.nsens),
        ("gamma = -30", "McMillan17", PLX_CORR, -30.0, True, a.nsens),
        ("gamma = +10", "McMillan17", PLX_CORR, +10.0, True, a.nsens),
        ("plx uncorrected 0.6739", "McMillan17", PLX_CAT, GAMMA, True, a.nsens),
        ("zgrav off", "McMillan17", PLX_CORR, GAMMA, False, a.nsens),
    ]
    summary = {}
    with mp.get_context("fork").Pool(a.ncore) as pool:
        for ic, (name, potname, plx0, g0, grav, n) in enumerate(configs):
            smp = draw(n, a.seed, plx0, g0, GAMMA_ERR, grav)
            # element 0 := nominal (noise-free) values
            dmed = smp.pop("dmed")
            for k, v in (("plx", 1 / dmed), ("d", dmed), ("pmra", PMRA), ("pmdec", PMDEC),
                         ("rv", g0 - (VGRAV if grav else 0))):
                smp[k][0] = v
            ni = a.nint if ic == 0 else (len(smp["d"]) if potname != "McMillan17" else a.nint_sens)
            out, paths = run_config(pool, potname, smp, a.ncore, ni, keep=13 if ic == 0 else 0)
            print("\n" + "=" * 100 + f"\nCONFIG {ic}: {name}   [{potname}; N = {len(smp['d'])}; numerically integrated: {len(out['rperi'])}; rejected non-positive "
                  f"parallax draws: {smp['nrej']}; Staeckel delta = {out['delta_kpc']:.3f} kpc; "
                  f"max |dE/E| over all orbits = {out['dE'].max():.2e}]   t = {time.time() - t0:.0f} s")
            print(f"  l, b recomputed from RA, Dec: {out['lb_check'][0]:.6f}, {out['lb_check'][1]:.6f} (input {GL}, {GB})")
            print(f"  {'quantity':32s} {'nominal':>12s}   median (+ / -) [16, 50, 84 %]")
            summary[name] = {}
            for k, lab, f in QUANT:
                p = pct(out[k][1:])
                summary[name][k] = dict(nominal=float(out[k][0]), p16=float(p[0]), p50=float(p[1]), p84=float(p[2]))
                print(f"  {lab:32s} {f.format(out[k][0]):>12s}   {fmt(p, f)}")
            fb = bensby(out["U"], out["V"], out["W"])
            td_d, td_h = fb["thick"] / fb["thin"], fb["thick"] / fb["halo"]
            tot = fb["thin"] + fb["thick"] + fb["halo"]
            print(f"  Bensby TD/D: nominal {td_d[0]:.4f}; MC {fmt(pct(td_d[1:]), '{:.4f}')};  "
                  f"fraction of draws with TD/D > 1: {np.mean(td_d[1:] > 1):.4f}, > 0.1: {np.mean(td_d[1:] > 0.1):.4f}")
            print(f"  Bensby TD/H: nominal {td_h[0]:.1f};  Her/D nominal {fb['hercules'][0] / fb['thin'][0]:.4f}")
            print(f"  relative probabilities (thin, thick, halo; 3-component, local normalisation), nominal: "
                  f"{fb['thin'][0] / tot[0]:.4f}, {fb['thick'][0] / tot[0]:.4f}, {fb['halo'][0] / tot[0]:.2e}")
            print(f"  ... MC mean: {np.mean(fb['thin'][1:] / tot[1:]):.4f}, {np.mean(fb['thick'][1:] / tot[1:]):.4f}, "
                  f"{np.mean(fb['halo'][1:] / tot[1:]):.2e}")
            summary[name]["TD_D"] = dict(nominal=float(td_d[0]), **dict(zip(("p16", "p50", "p84"), map(float, pct(td_d[1:])))))
            summary[name]["P3"] = [float(fb[k][0] / tot[0]) for k in ("thin", "thick", "halo")]
            if ic == 0:
                print(f"  distance: EDSD posterior (L = {D4.L_EDSD} kpc) sampled directly; the earlier 1/plx sampling is in run_main_pre_dr4.log")
                # correlations on/off effect on the UVW covariance
                c = np.corrcoef(np.vstack([out[k][1:] for k in ("U", "V", "W")]))
                print(f"  corr(U,V) {c[0, 1]:+.3f}  corr(U,W) {c[0, 2]:+.3f}  corr(V,W) {c[1, 2]:+.3f}")
                np.savez_compressed(p('orbit', 'mc_main.npz'), **{k: v for k, v in out.items()},
                                    **{f"path_{'fwd' if s > 0 else 'bwd'}_{q}": paths[s][q] for s in paths for q in paths[s]},
                                    t_gyr=np.linspace(0, TINT, NT))
            sys.stdout.flush()
    # ---------------- sensitivity table
    print("\n" + "=" * 100 + "\nSENSITIVITY TABLE  (nominal orbit | MC median [16-84 %]); gamma variants keep sigma = 10.1 km/s; ecc, zmax, rperi, rapo from numerical integration (subset)")
    cols = [("U", "{:.1f}"), ("V", "{:.1f}"), ("W", "{:.1f}"), ("ecc", "{:.3f}"), ("zmax", "{:.3f}"), ("rperi", "{:.2f}"),
            ("rapo", "{:.2f}"), ("Lz", "{:.0f}"), ("TD_D", "{:.3f}")]
    print(f"{'configuration':52s}" + "".join(f"{k:>24s}" for k, _ in cols))
    for name in summary:
        s = f"{name:52s}"
        for k, f in cols:
            q = summary[name][k]
            s += f"{(f + ' | ' + f + ' [' + f + ',' + f + ']').format(q['nominal'], q['p50'], q['p16'], q['p84']):>24s}"
        print(s)
    json.dump(summary, open(p('orbit', 'summary.json'), "w"), indent=1)
    print(f"\ndone in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
