"""Reader + cleaning for Gaia DR4 EPOCH_PHOTOMETRY_CCD DataLink CSVs (one row per field-of-view transit; AF1..AF9 per-CCD lists as '(a, b, ...)' strings).
Cleaning exactly as analyse_j2130.py / fastlib.clean_ccd: drop a CCD sample if ccd_acq_flags & 0xFF has bit 7, 4, 3 or 2 (window missing, samples eliminated,
AOCS update, multiple gate) or phot_ccd_proc_flags has bit 1, 3, 4, 5, 6 or 8; then 5 x MAD clip of flux / own-transit median - 1; keep transits with >= 5 samples.
Times: af_obs_time = BJD(TCB) - 2455197.5 d per CCD; BJD_TDB = Time(af_obs_time + 2455197.5, format='jd', scale='tcb').tdb.jd."""
import numpy as np, pandas as pd
from paths import PATHS
from astropy.time import Time
ACQ_BAD = 0x80 | 0x10 | 0x08 | 0x04; PHOT_BAD = sum(1 << b for b in (1, 3, 4, 5, 6, 8))
FILES = {6068009304224118272: 'J1310-5319', 2034582328046714880: 'ZTFJ1946+3203', 1970951356755394688: 'ZTFJ2130+4420', 2163801981105229184: 'ZTFJ2055+4651'}
def tup(s, dt=float): return np.array([x.strip() for x in str(s).strip('()').split(',')], dtype=float).astype(dt)
def tdb(x): return Time(np.asarray(x, float)+2455197.5, format='jd', scale='tcb').tdb.jd
def load(sid, d=PATHS['gaia']):
    t = pd.read_csv('%s/%s_EPOCH_PHOTOMETRY_CCD.csv' % (d, FILES[sid])); assert (t.source_id == sid).all()
    T = np.array([tup(x) for x in t.af_obs_time]); F = np.array([tup(x) for x in t.af_flux]); E = np.array([tup(x) for x in t.af_flux_error])
    acq = np.array([tup(x, np.int64)[1:10] for x in t.ccd_acq_flags]) & 0xFF; ph = np.array([tup(x, np.int64)[1:10] for x in t.phot_ccd_proc_flags])
    assert T.shape[1] == 9 and acq.shape[1] == 9 and ph.shape[1] == 9
    v0 = np.isfinite(F) & np.isfinite(T) & (F > 0) & np.isfinite(E) & (E > 0); vf = v0 & ((acq & ACQ_BAD) == 0) & ((ph & PHOT_BAD) == 0); Fm = np.where(vf, F, np.nan)
    with np.errstate(all='ignore'): r = Fm/np.nanmedian(Fm, 1, keepdims=True)-1
    sig = 1.4826*np.nanmedian(abs(r-np.nanmedian(r))); vc = vf & (abs(r) < 5*sig); keep = vc.sum(1) >= 5; V = vc & keep[:, None]
    tr = np.repeat(np.arange(len(t))[:, None], 9, 1)
    return dict(raw=t, T=T, F=F, E=E, v0=v0, vf=vf, vc=vc, V=V, keep=keep, counts=(len(t), int(v0.sum()), int(vf.sum()), int(vc.sum()), int(V.sum()), int(keep.sum())),
                bjd=tdb(T[V]), f=F[V], e=E[V], tr=tr[V], ccd=np.repeat(np.arange(1, 10)[None], len(t), 0)[V],
                sm_t=t.sm_obs_time.to_numpy(), sm_f=t.sm_flux.to_numpy(), sm_e=t.sm_flux_error.to_numpy())
