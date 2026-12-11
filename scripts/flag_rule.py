#!/usr/bin/env python
"""Decode the DR4 EPOCH_PHOTOMETRY_CCD flags of the anomalous J1310-5319 transit and count what the flag rule removes in all four systems.
Run: python flag_rule.py   -> data/timing/flag_rule.txt
Rule (= ccdlib.py, unchanged): reject an AF sample if ccd_acq_flags&0xFF has bit 7, 4, 3 or 2, or phot_ccd_proc_flags has bit 1, 3, 4, 5, 6 or 8.
Bit meanings: Gaia DR4 documentation, Sect. 25.12.2 (epoch_photometry_ccd datamodel)."""
import sys, numpy as np
from paths import p; import ccdlib
out = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s); out.append(s)
ACQ = {7: 'window missing', 4: 'samples eliminated', 3: 'AOCS update', 2: 'multiple gate'}
PHOT = {1: 'predicted position failed', 3: 'no calibration', 4: 'calibration rejected, neighbouring calibration used', 5: 'calibration application failure',
        6: 'excluded from mean source photometry by pre-filtering', 8: 'satellite event'}
def harm(ph, nh=8): return np.column_stack([np.ones(len(ph))]+[g(2*np.pi*k*ph) for k in range(1, nh+1) for g in (np.cos, np.sin)])
P = {6068009304224118272: 36.43528, 2034582328046714880: 33.56368, 1970951356755394688: 39.34011, 2163801981105229184: 56.34781}
for sid, nm in ccdlib.FILES.items():
    with np.errstate(all='ignore'): D = ccdlib.load(sid)
    t = D['raw']; ntr, n0, nf, nc, nfin, nk = D['counts']
    acq = np.array([ccdlib.tup(x, np.int64)[1:10] for x in t.ccd_acq_flags]) & 0xFF
    ph = np.array([ccdlib.tup(x, np.int64)[1:10] for x in t.phot_ccd_proc_flags])
    cp = np.array([ccdlib.tup(x, np.int64)[1:10] for x in t.ccd_proc_flags])
    v0 = D['v0']; bad = v0 & ~D['vf']
    say('\n%s: %d transits; AF samples with a flux %d; rejected by the flag rule %d (%.1f %%); after flags %d; final (5-MAD clip, >=5 per transit) %d samples in %d transits'
        % (nm, ntr, n0, bad.sum(), 100*bad.sum()/n0, nf, nfin, nk))
    for b, s in ACQ.items(): say('   ccd_acq bit %d (%s): %d samples' % (b, s, (v0 & ((acq >> b) & 1 == 1)).sum()))
    for b, s in PHOT.items(): say('   phot_ccd_proc bit %d (%s): %d samples' % (b, s, (v0 & ((ph >> b) & 1 == 1)).sum()))
    allbad = (v0.sum(1) > 0) & ((v0 & D['vf']).sum(1) == 0); few = (v0 & D['vf']).sum(1) < 5
    say('   transits with every sample flagged: %d %s; transits left with < 5 samples after flags: %d' % (allbad.sum(), list(t.transit_id[allbad]), few.sum()))
    mg = (v0 & ((acq >> 2) & 1 == 1)).sum(1) >= 5
    say('   transits with >= 5 multiple-gate AF samples: %s' % [(int(i), round(float(x), 3)) for i, x in zip(t.transit_id[mg], t.sm_obs_time[mg])])
    # residuals of the flagged samples about an 8-harmonic fit to the cleaned samples (per system)
    T = ccdlib.tdb(np.where(v0, D['T'], 0.)); f0 = 1440./P[sid]; tr0 = D['bjd'].min()
    phc = ((D['bjd']-tr0)*f0) % 1; c = np.linalg.lstsq(harm(phc)/D['e'][:, None], D['f']/D['e'], rcond=None)[0]
    allph = ((T-tr0)*f0) % 1; mod = (harm(allph.ravel())@c).reshape(T.shape)
    with np.errstate(all='ignore'): rel = D['F']/mod-1
    say('   rms of kept samples about the harmonic fit: %.2f %%' % (100*np.std(D['f']/(harm(phc)@c)-1)))
    for lab, m in (('multiple gate (acq bit 2)', v0 & ((acq >> 2) & 1 == 1)), ('phot bit 4', v0 & ((ph >> 4) & 1 == 1)), ('phot bit 6 only', v0 & (ph == 64)),
                   ('ccd_proc bit 9 (part of window discarded) but NOT rejected', v0 & D['vf'] & ((cp >> 9) & 1 == 1))):
        if m.sum(): say('   %-58s N %3d  median residual %+.2f %%  (in %d transits)' % (lab, m.sum(), 100*np.nanmedian(rel[m]), (m.sum(1) > 0).sum()))
    if nm == 'J1310-5319':
        i = int(np.where(t.transit_id == 36526204453269706)[0][0])
        say('   anomalous transit 36526204453269706: sm_obs_time %.4f, BJD_TDB %.4f; ccd_acq_flags %s; ccd_proc_flags(1st set) %s; phot_ccd_proc_flags %s'
            % (t.sm_obs_time[i], ccdlib.tdb(t.sm_obs_time[i]), t.ccd_acq_flags[i], t.ccd_proc_flags[i], t.phot_ccd_proc_flags[i]))
        say('      AF residuals about the harmonic fit (%%): %s; kept by the rule: %s' % (np.round(100*rel[i], 2), D['vf'][i]))
        j = int(np.where(t.transit_id == 125023105321459738)[0][0])
        say('   (transit 125023105321459738 named in the brief: sm_obs_time %.4f, flags %s / %s, residuals %s %% -> a normal transit)'
            % (t.sm_obs_time[j], t.ccd_acq_flags[j], t.phot_ccd_proc_flags[j], np.round(100*rel[j], 2)))
open(p('timing', 'flag_rule.txt'), 'w').write('\n'.join(out)+'\n')
