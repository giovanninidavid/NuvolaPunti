"""Analisi preliminare: pulizia, orientamento dei muri, rilevamento dei piani."""
import math
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree


def robust_crop(p, c, margin=0.5, coarse=0.25, min_pts=20):
    """Elimina punti isolati lontani (riflessi, rumore): tiene le celle 2D dense
    e connesse alla parte principale del rilievo."""
    lo = p[:, :2].min(0)
    ij = np.floor((p[:, :2] - lo) / coarse).astype(np.int64)
    W, H = ij.max(0) + 1
    g = np.zeros((H, W), np.int32)
    np.add.at(g, (ij[:, 1], ij[:, 0]), 1)
    dense = g >= min_pts
    dense = nd.binary_closing(dense, iterations=2)
    lab, n = nd.label(dense)
    if n == 0:
        return p, c
    sizes = nd.sum(g, lab, index=np.arange(1, n + 1))
    main = np.argmax(sizes) + 1
    keep_lab = [main] + [k + 1 for k, s in enumerate(sizes) if s > 0.05 * sizes.max()]
    keep = np.isin(lab, keep_lab)
    keep = nd.binary_dilation(keep, iterations=max(1, int(margin / coarse)))
    m = keep[ij[:, 1], ij[:, 0]]
    return p[m], (None if c is None else c[m])


def dominant_angle(p, z0, z1, sample=200_000):
    """Angolo dominante dei muri (gradi, 0..90) dalla fetta z0..z1, via PCA locale."""
    s = p[(p[:, 2] > z0) & (p[:, 2] < z1)][:, :2]
    if len(s) < 500:
        return 0.0
    if len(s) > sample:
        s = s[np.random.default_rng(0).choice(len(s), sample, replace=False)]
    tree = cKDTree(s)
    _, ii = tree.query(s, k=15)
    nb = s[ii] - s[ii].mean(1, keepdims=True)
    C = np.einsum("nki,nkj->nij", nb, nb)
    w, v = np.linalg.eigh(C)
    d = v[:, :, 1]
    lin = w[:, 1] / (w[:, 0] + 1e-12)
    ang = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 90.0
    m = lin > 20
    if m.sum() < 100:
        return 0.0
    h, e = np.histogram(ang[m], bins=180, range=(0, 90), weights=np.minimum(lin[m], 200))
    h = nd.gaussian_filter1d(h.astype(float), 2, mode="wrap")
    a0 = (e[np.argmax(h)] + e[np.argmax(h) + 1]) / 2
    # affinamento: media circolare (periodo 90°) degli angoli entro ±1.5° dal picco
    d_ = (ang[m] - a0 + 45) % 90 - 45
    sel = np.abs(d_) < 1.5
    a = a0 + float(np.average(d_[sel], weights=np.minimum(lin[m][sel], 200))) if sel.any() else a0
    a = a % 90
    a = a if a <= 45 else a - 90
    return float(0.0 if abs(a) < 0.15 else a)


def refine_angle(p, z0, z1, a0, span=1.0, step=0.02, sample=400_000):
    """Affina l'angolo massimizzando la nitidezza delle proiezioni sugli assi (muri = picchi stretti)."""
    s = p[(p[:, 2] > z0) & (p[:, 2] < z1)][:, :2]
    if len(s) < 500:
        return a0
    if len(s) > sample:
        s = s[np.random.default_rng(0).choice(len(s), sample, replace=False)]
    s = s - s.mean(0)
    best, ba = -1, a0
    for a in np.arange(a0 - span, a0 + span + 1e-9, step):
        t = math.radians(-a)
        c, si = math.cos(t), math.sin(t)
        x = c * s[:, 0] - si * s[:, 1]
        y = si * s[:, 0] + c * s[:, 1]
        sc = 0.0
        for v in (x, y):
            h = np.bincount(((v - v.min()) / 0.01).astype(np.int64))
            sc += float((h.astype(np.float64) ** 2).sum())
        if sc > best:
            best, ba = sc, a
    return float(round(ba, 3))


def rotate_xy(p, deg):
    if abs(deg) < 1e-9:
        return p.copy()
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    q = p.copy()
    q[:, 0] = c * p[:, 0] - s * p[:, 1]
    q[:, 1] = s * p[:, 0] + c * p[:, 1]
    return q


def detect_levels(p, bin_=0.02, min_height=2.0, max_height=6.0):
    """Trova pavimenti e soffitti dai picchi dell'istogramma delle quote.

    Le superfici orizzontali (pavimenti, soffitti) producono picchi molto netti.
    Ritorna una lista di piani: [{'floor': z, 'ceiling': z}, ...] dal basso.
    """
    z = p[:, 2]
    lo, hi = np.percentile(z, 0.05), np.percentile(z, 99.95)
    h, e = np.histogram(z, bins=np.arange(lo, hi + bin_, bin_))
    hs = nd.gaussian_filter1d(h.astype(float), 1)
    base = nd.median_filter(hs, size=int(1.0 / bin_) | 1)
    prom = hs - base
    thr = max(prom.max() * 0.12, 1)
    peaks = []
    for i in range(1, len(hs) - 1):
        if prom[i] >= thr and hs[i] >= hs[i - 1] and hs[i] >= hs[i + 1]:
            zc = (e[i] + e[i + 1]) / 2
            if peaks and zc - peaks[-1][0] < 0.12:
                if prom[i] > peaks[-1][1]:
                    peaks[-1] = (zc, prom[i])
                continue
            peaks.append((zc, prom[i]))
    levels = []
    zs = [z_ for z_, _ in peaks]
    used = set()
    for i, zf in enumerate(zs):
        if i in used:
            continue
        # soffitto = primo picco forte tra zf+min_height e zf+max_height
        cands = [(j, zz) for j, zz in enumerate(zs) if j > i and min_height <= zz - zf <= max_height]
        if not cands:
            continue
        best = max(peaks[j][1] for j, _ in cands)
        # il soffitto è il primo picco "forte" sopra il pavimento
        j, zc = next((j, zz) for j, zz in cands if peaks[j][1] >= 0.3 * best)
        if levels and zf < levels[-1]["ceiling"] - 0.05:
            continue
        levels.append(dict(floor=round(float(zf), 3), ceiling=round(float(zc), 3)))
        used.update(range(i, j + 1))
    # piani senza soffitto piano (sottotetti, tetti inclinati, soffitto non rilevato):
    # un pavimento netto poco sopra il soffitto dell'ultimo piano, con nuvola alta almeno min_height sopra
    if levels and peaks:
        top_pts = np.percentile(z, 99.5)
        strong = max(pr for _, pr in peaks)
        while True:
            last = levels[-1]["ceiling"]
            fl = [(zz, pr) for zz, pr in peaks if last + 0.05 <= zz <= last + 1.2 and pr >= 0.2 * strong]
            if not fl:
                break
            zf = max(fl, key=lambda t: t[1])[0]
            if top_pts - zf < min_height * 0.8:
                break
            above = z[(z > zf + 0.3) & (z < zf + max_height)]
            zc = float(np.percentile(above, 99)) if len(above) else zf + min_height
            levels.append(dict(floor=round(float(zf), 3), ceiling=round(min(zc, zf + max_height), 3),
                               soffitto_stimato=True))
    if not levels:
        # fallback: piano unico tra 2° e 98° percentile
        levels = [dict(floor=round(float(np.percentile(z, 2)), 3), ceiling=round(float(np.percentile(z, 98)), 3))]
    return levels, peaks


def height_profile(p, bin_=0.05, max_bins=400):
    """Profilo delle quote per l'interfaccia: numero di punti per fascia di quota (normalizzato 0-1)."""
    z = p[:, 2]
    lo, hi = np.percentile(z, 0.05), np.percentile(z, 99.95)
    if hi - lo > bin_ * max_bins:
        bin_ = (hi - lo) / max_bins
    h, e = np.histogram(z, bins=np.arange(lo, hi + bin_, bin_))
    h = h.astype(float)
    m = h.max() if h.size and h.max() > 0 else 1.0
    return dict(z=[round(float(v), 3) for v in (e[:-1] + e[1:]) / 2], n=[round(float(v / m), 4) for v in h])
