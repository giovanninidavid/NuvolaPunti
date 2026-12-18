"""Lettura nuvole di punti a blocchi con sfoltimento a voxel.

Formati: XYZ / TXT / PTS / CSV (testo), LAS / LAZ, PLY, E57.
Restituisce coordinate float64 (N,3) e colori uint8 (N,3) oppure None.
"""
import os
import numpy as np


class VoxelAccumulator:
    """Accumula punti mantenendone uno per voxel (il primo incontrato)."""

    def __init__(self, voxel):
        self.voxel = float(voxel)
        self.keys = []
        self.pts = []
        self.rgb = []
        self.n_in = 0
        self._pending = 0

    def add(self, p, c=None):
        if len(p) == 0:
            return
        self.n_in += len(p)
        k = np.floor(p / self.voxel).astype(np.int64)
        key = (k[:, 0] + 2**20) * 2**42 + (k[:, 1] + 2**20) * 2**21 + (k[:, 2] + 2**20)
        _, idx = np.unique(key, return_index=True)
        self.keys.append(key[idx])
        self.pts.append(p[idx])
        self.rgb.append(None if c is None else c[idx])
        self._pending += len(idx)
        if self._pending > 20_000_000:
            self._compact()

    def _compact(self):
        if len(self.keys) <= 1:
            return
        key = np.concatenate(self.keys)
        _, idx = np.unique(key, return_index=True)
        p = np.concatenate(self.pts)[idx]
        has_rgb = all(r is not None for r in self.rgb)
        c = np.concatenate(self.rgb)[idx] if has_rgb else None
        self.keys, self.pts, self.rgb = [key[idx]], [p], [c]
        self._pending = len(idx)

    def result(self):
        self._compact()
        if not self.pts:
            raise ValueError("La nuvola non contiene punti leggibili.")
        return self.pts[0], self.rgb[0]


def _rgb_to_u8(c):
    c = np.asarray(c, dtype=np.float64)
    if c.size and c.max() > 255:  # colori a 16 bit (LAS)
        c = c / 257.0
    elif c.size and c.max() <= 1.0:  # colori normalizzati 0-1
        c = c * 255.0
    return np.clip(c, 0, 255).astype(np.uint8)


def _sniff_text(path):
    """Rileva separatore, separatore decimale, righe di intestazione e colonne colore."""
    with open(path, "r", errors="ignore") as f:
        lines = [f.readline() for _ in range(60)]
    lines = [l.strip() for l in lines if l.strip()]
    skip = 0
    data = []
    for l in lines:
        toks = l.replace(";", " ").replace("\t", " ").replace(",", " ").split()
        try:
            [float(t) for t in toks]
            data.append(l)
        except ValueError:
            if not data:
                skip += 1
    if not data:
        raise ValueError("Formato testo non riconosciuto.")
    s = data[min(3, len(data) - 1)]
    if ";" in s:
        sep, dec = ";", ("," if "," in s else ".")
    elif "\t" in s:
        sep, dec = "\t", ("," if "," in s else ".")
    elif "," in s and " " in s.strip():
        sep, dec = r"\s+", ","
    elif "," in s:
        sep, dec = ",", "."
    else:
        sep, dec = r"\s+", "."
    # .pts di Leica: prima riga = numero di punti
    first = lines[0].split()
    if len(first) == 1 and skip == 0 and len(data) > 1 and data[0] == lines[0]:
        skip = 1
    ncols = len([t for t in (data[min(3, len(data) - 1)].split(sep) if sep != r"\s+" else data[min(3, len(data) - 1)].split()) if t])
    return sep, dec, skip, ncols


def _guess_rgb_cols(sample):
    """Dato un campione (N,k) decide quali colonne sono RGB."""
    k = sample.shape[1]
    if k < 6:
        return None
    cand = []
    for start in range(3, k - 2):
        blk = sample[:, start:start + 3]
        if np.all(np.abs(blk - np.round(blk)) < 1e-6) and blk.min() >= 0 and blk.max() <= 65535:
            cand.append(start)
    if not cand:
        return None
    # preferisci l'ultimo blocco intero (spesso: X Y Z I R G B)
    return cand[-1] if k >= 7 else cand[0]


def read_text(path, acc, progress=None, chunk=3_000_000):
    import pandas as pd
    sep, dec, skip, ncols = _sniff_text(path)
    size = os.path.getsize(path)
    rgb_start = None
    read_bytes = 0
    reader = pd.read_csv(path, sep=sep, decimal=dec, header=None, skiprows=skip,
                         chunksize=chunk, engine="c" if sep != r"\s+" else "c",
                         dtype=np.float64, on_bad_lines="skip", comment="/")
    first = True
    for df in reader:
        a = df.values
        a = a[~np.isnan(a[:, :3]).any(axis=1)]
        if first:
            rgb_start = _guess_rgb_cols(a[:2000])
            first = False
        c = _rgb_to_u8(a[:, rgb_start:rgb_start + 3]) if rgb_start is not None else None
        acc.add(a[:, :3], c)
        read_bytes += a.shape[0] * (ncols * 9)
        if progress:
            progress(min(0.99, read_bytes / max(size, 1)))


def read_las(path, acc, progress=None):
    import laspy
    with laspy.open(path) as f:
        n = f.header.point_count
        done = 0
        for pts in f.chunk_iterator(3_000_000):
            p = np.c_[pts.x, pts.y, pts.z].astype(np.float64)
            c = None
            dims = set(pts.point_format.dimension_names)
            if {"red", "green", "blue"} <= dims:
                c = _rgb_to_u8(np.c_[pts.red, pts.green, pts.blue])
                if c.max() == 0:
                    c = None
            acc.add(p, c)
            done += len(p)
            if progress:
                progress(done / max(n, 1))


def read_ply(path, acc, progress=None):
    from plyfile import PlyData
    ply = PlyData.read(path)
    v = ply["vertex"].data
    p = np.c_[v["x"], v["y"], v["z"]].astype(np.float64)
    names = v.dtype.names
    c = None
    for r, g, b in (("red", "green", "blue"), ("r", "g", "b"), ("diffuse_red", "diffuse_green", "diffuse_blue")):
        if r in names:
            c = _rgb_to_u8(np.c_[v[r], v[g], v[b]])
            break
    for s in range(0, len(p), 3_000_000):
        acc.add(p[s:s + 3_000_000], None if c is None else c[s:s + 3_000_000])
        if progress:
            progress(min(1, (s + 3_000_000) / len(p)))


def read_e57(path, acc, progress=None):
    try:
        import pye57
    except ImportError as e:
        raise RuntimeError("Per leggere file E57 serve il pacchetto 'pye57'.") from e
    e = pye57.E57(path)
    n = e.scan_count
    for i in range(n):
        d = e.read_scan(i, colors=True, ignore_missing_fields=True, transform=True)
        p = np.c_[d["cartesianX"], d["cartesianY"], d["cartesianZ"]].astype(np.float64)
        c = None
        if "colorRed" in d and d["colorRed"] is not None and len(d["colorRed"]) == len(p):
            c = _rgb_to_u8(np.c_[d["colorRed"], d["colorGreen"], d["colorBlue"]])
        ok = np.isfinite(p).all(axis=1)
        acc.add(p[ok], None if c is None else c[ok])
        if progress:
            progress((i + 1) / n)


def load_cloud(path, voxel=0.01, progress=None):
    """Legge la nuvola e la sfoltisce a 'voxel' metri. Ritorna (punti, colori, info)."""
    ext = os.path.splitext(path)[1].lower()
    acc = VoxelAccumulator(voxel)
    if ext in (".las", ".laz"):
        read_las(path, acc, progress)
    elif ext == ".ply":
        read_ply(path, acc, progress)
    elif ext == ".e57":
        read_e57(path, acc, progress)
    elif ext in (".xyz", ".txt", ".pts", ".csv", ".asc", ".pcd"):
        read_text(path, acc, progress)
    else:
        raise ValueError(f"Formato '{ext}' non supportato. Usare XYZ, TXT, PTS, LAS, LAZ, PLY o E57.")
    p, c = acc.result()
    info = dict(file=os.path.basename(path), punti_letti=int(acc.n_in), punti_dopo_sfoltimento=int(len(p)),
                colore=c is not None, voxel_m=voxel)
    return p, c, info
