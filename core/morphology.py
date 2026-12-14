"""Pore morphology analysis of a batch: K-means + GMM clustering of pores on
[circularity, log10(area)], descriptive statistics, Excel + figure output.

Works on the 'All Detections' sheet of batch_results.xlsx.  Segmentation and
measurement are untouched; this only reads the measured pores.

Clustering follows the lab's circularity_clustering.py (K-means) and
gmm_clustering.py (GMM) scripts so the numbers match them.
"""
from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DET_SHEET = "All Detections"
NEW_SHEETS = ("Morphology Stats", "Clusters K-means", "Clusters GMM",
              "Model Selection")
FIRST_ADDED_COL = "kmeans_class"     # our columns start here in All Detections
UNCERTAIN_BELOW = 0.9
STAT_VARS = ("circularity", "area_px", "perimeter_px")

ROUND_COLOR, IRREG_COLOR = "#2a78d6", "#eb6834"
MID_COLORS = ("#1baf7a", "#eda100", "#e87ba4", "#008300")
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"


class MorphologyError(Exception):
    """A user-facing reason why the analysis cannot run."""


@dataclass
class MorphSettings:
    min_area: float = 50
    exclude_border: bool = True
    kmeans_k: int = 2
    gmm_k: str = "auto"          # "auto" or an integer as text


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def class_names(k: int) -> list[str]:
    """Names ordered from most to least circular."""
    if k == 1:
        return ["all"]
    if k == 2:
        return ["round", "irregular"]
    if k == 3:
        return ["round", "intermediate", "irregular"]
    return ["round"] + [f"intermediate_{i}" for i in range(1, k - 1)] + ["irregular"]


def class_colors(names: list[str]) -> dict:
    mids = iter(MID_COLORS * 3)
    out = {}
    for n in names:
        out[n] = (ROUND_COLOR if n in ("round", "all") else
                  IRREG_COLOR if n == "irregular" else next(mids))
    return out


def describe(v) -> dict:
    """min / max / median / mean / sample std (ddof=1)."""
    v = np.asarray(v, dtype=float)
    n = len(v)
    if n == 0:
        return {"n": 0, "min": None, "max": None, "median": None,
                "mean": None, "std": None}
    return {"n": n, "min": float(v.min()), "max": float(v.max()),
            "median": float(np.median(v)), "mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if n > 1 else None}


def lock_file_for(path: Path) -> Path | None:
    """LibreOffice / Excel lock file next to `path`, if the file is open."""
    for name in (f".~lock.{path.name}#", f"~${path.name}"):
        p = path.with_name(name)
        if p.exists():
            return p
    return None


def _header_index(row) -> dict:
    return {str(h).strip(): i for i, h in enumerate(row) if h is not None}


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def read_batch_xlsx(path: Path) -> dict:
    """Pores of 'All Detections' + per-image size / optical density / sample.
    Workbooks without a Sample column treat every image as its own sample."""
    from openpyxl import load_workbook
    try:
        wb = load_workbook(path, read_only=True, data_only=True)
    except Exception as e:  # noqa: BLE001
        raise MorphologyError(f"Could not open {path.name}:\n{e}") from e
    try:
        if DET_SHEET not in wb.sheetnames:
            raise MorphologyError(f"{path.name} has no '{DET_SHEET}' sheet.")
        rows = list(wb[DET_SHEET].iter_rows(values_only=True))
        if not rows:
            raise MorphologyError(f"'{DET_SHEET}' is empty.")
        h = _header_index(rows[0])
        need = ("Image ID/Name", "area_px", "circularity", "perimeter_px")
        missing = [c for c in need if c not in h]
        if missing:
            raise MorphologyError(f"'{DET_SHEET}' lacks column(s): {', '.join(missing)}")

        pores = []
        for r_i, r in enumerate(rows[1:], start=2):      # Excel row number
            name = r[h["Image ID/Name"]] if h["Image ID/Name"] < len(r) else None
            area = _num(r[h["area_px"]])
            circ = _num(r[h["circularity"]])
            if name is None or area is None or circ is None:
                continue
            smp = r[h["Sample"]] if "Sample" in h and h["Sample"] < len(r) else None
            pores.append({
                "row": r_i, "image": str(name),
                "sample": str(smp) if smp not in (None, "") else str(name),
                "area_px": area,
                "circularity_raw": circ,
                "perimeter_px": _num(r[h["perimeter_px"]]),
                "cx": _num(r[h["center_x_px"]]) if "center_x_px" in h else None,
                "cy": _num(r[h["center_y_px"]]) if "center_y_px" in h else None,
            })

        images: dict[str, dict] = {}
        for sheet in ("Details", "Results"):
            if sheet not in wb.sheetnames:
                continue
            srows = list(wb[sheet].iter_rows(values_only=True))
            if not srows:
                continue
            sh = _header_index(srows[0])
            if "Image ID/Name" not in sh:
                continue
            for r in srows[1:]:
                name = r[sh["Image ID/Name"]]
                if name is None:
                    continue
                d = images.setdefault(str(name), {})
                if "Sample" in sh and r[sh["Sample"]] not in (None, ""):
                    d.setdefault("sample", str(r[sh["Sample"]]))
                if "Img_w" in sh and d.get("w") is None:
                    d["w"] = _num(r[sh["Img_w"]])
                    d["h"] = _num(r[sh["Img_h"]]) if "Img_h" in sh else None
                if d.get("od_pct") is None:
                    if "Optical Density (%)" in sh:
                        d["od_pct"] = _num(r[sh["Optical Density (%)"]])
                    elif "Optical Density" in sh:
                        od = _num(r[sh["Optical Density"]])
                        d["od_pct"] = od * 100 if od is not None else None
        return {"pores": pores, "images": images}
    finally:
        wb.close()


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def analyse(data: dict, s: MorphSettings, progress=lambda pct, text: None) -> dict:
    from scipy import stats
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler

    warnings.filterwarnings("ignore", module="sklearn")
    notes: list[str] = []
    pores, images = data["pores"], data["images"]

    # ---- data prep ----
    n_total = len(pores)
    kept = [p for p in pores if p["area_px"] >= s.min_area]
    n_small = n_total - len(kept)
    n_border = 0
    if s.exclude_border:
        no_geom = sum(1 for p in kept
                      if p["cx"] is None or images.get(p["image"], {}).get("w") is None)
        if no_geom:
            notes.append(f"Border filter skipped for {no_geom} pore(s): image size "
                         "or pore centre not in the file.")

        def inside(p):
            img = images.get(p["image"], {})
            w, h = img.get("w"), img.get("h")
            if p["cx"] is None or p["cy"] is None or w is None or h is None:
                return True
            r = math.sqrt(p["area_px"] / math.pi)    # equivalent circle
            return (p["cx"] - r >= 0 and p["cy"] - r >= 0
                    and p["cx"] + r <= w - 1 and p["cy"] + r <= h - 1)

        before = len(kept)
        kept = [p for p in kept if inside(p)]
        n_border = before - len(kept)

    n = len(kept)
    prep = {"n_total": n_total, "n_small": n_small, "n_border": n_border,
            "n": n, "settings": s}
    if n < 2:
        raise MorphologyError(
            f"Only {n} pore(s) remain after filtering ({n_total} detected, "
            f"{n_small} below {s.min_area:g} px"
            + (f", {n_border} touching the border" if s.exclude_border else "")
            + "). At least 2 pores are needed for clustering.")

    img = np.array([p["image"] for p in kept], dtype=object)
    area = np.array([p["area_px"] for p in kept], float)
    circ = np.clip([p["circularity_raw"] for p in kept], 0, 1).astype(float)
    perim = np.array([p["perimeter_px"] if p["perimeter_px"] is not None else np.nan
                      for p in kept], float)
    logA = np.log10(area)
    feats = np.column_stack([circ, logA])
    sc = StandardScaler().fit(feats)
    X = sc.transform(feats)
    image_names = list(dict.fromkeys(img))          # file order
    n_img = len(image_names)
    smp = np.array([p["sample"] for p in kept], dtype=object)
    # Per-sample output only when some sample has several images; otherwise
    # it would just repeat the per-image numbers.
    sample_names = list(dict.fromkeys(smp))
    if len(sample_names) == n_img:
        sample_names = []
    sample_info = {}
    for sn in sample_names:
        ims = [im for im, d in images.items() if d.get("sample", im) == sn]
        sized = [images[im] for im in ims
                 if images[im].get("w") and images[im].get("h")
                 and images[im].get("od_pct") is not None]
        tot = sum(d["w"] * d["h"] for d in sized)
        sample_info[sn] = {
            "n_images": len(ims) or len(set(img[smp == sn])),
            # pooled: total defect area / total image area of the sample
            "od_pct": (sum(d["od_pct"] * d["w"] * d["h"] for d in sized) / tot
                       if tot and len(sized) == len(ims) else None),
        }
    n_unique = len(np.unique(X, axis=0))
    if n_img == 1:
        notes.append("Single image: GMM k is chosen by BIC and the "
                     "per-image correlation with optical density is skipped.")

    # ---- K-means ----
    progress(10, "K-means clustering...")
    sil = {}
    for k in range(2, 7):
        if k < n_unique and k < n:
            lab_k = KMeans(k, n_init=50, random_state=0).fit_predict(X)
            if 2 <= len(set(lab_k)) <= n - 1:
                sil[k] = float(silhouette_score(X, lab_k))
    k_km = max(1, min(int(s.kmeans_k), n_unique))
    if k_km < int(s.kmeans_k):
        notes.append(f"K-means: only {n_unique} distinct pore(s), so k was "
                     f"reduced from {s.kmeans_k} to {k_km}.")
    km_lab = (KMeans(k_km, n_init=50, random_state=0).fit_predict(X)
              if k_km > 1 else np.zeros(n, int))
    km_names = class_names(k_km)
    order = sorted(set(km_lab), key=lambda l: -circ[km_lab == l].mean())
    km_class = np.array([km_names[order.index(l)] for l in km_lab], dtype=object)

    # ---- GMM model selection ----
    def gmm(k, n_init=20):
        return GaussianMixture(k, covariance_type="full", n_init=n_init,
                               random_state=0)

    ks = [k for k in range(1, 6) if k <= n]
    bic, loio = {}, {}
    for i, k in enumerate(ks):
        progress(20 + 50 * i / len(ks), f"GMM model selection (k={k})...")
        try:
            bic[k] = float(gmm(k).fit(X).bic(X))
        except ValueError:
            continue
        if n_img >= 3:
            tot, ok = 0.0, True
            for im in image_names:
                tr = img != im
                if tr.sum() < max(k, 2):
                    ok = False
                    break
                try:
                    tot += gmm(k, n_init=5).fit(X[tr]).score_samples(X[~tr]).sum()
                except ValueError:
                    ok = False
                    break
            if ok:
                loio[k] = tot / n
    if loio:
        method = "leave-one-image-out held-out log-likelihood"
        k_best = max(loio, key=loio.get)
    else:
        method = "BIC (fewer than 3 images)" if n_img < 3 else "BIC"
        k_best = min(bic, key=bic.get)
    if s.gmm_k == "auto":
        K = k_best
    else:
        K = int(s.gmm_k)
        if K > n:
            raise MorphologyError(f"GMM k={K} needs at least {K} pores; only {n} remain.")
        method = f"fixed by user (auto would pick k={k_best} by {method})"

    # ---- final GMM ----
    progress(75, f"Fitting GMM (k={K})...")
    m = gmm(K).fit(X)
    P = m.predict_proba(X)
    lab = P.argmax(1)
    means = sc.inverse_transform(m.means_)              # circ, logA
    comp_order = list(np.argsort(-means[:, 0]))          # most circular first
    gmm_names = class_names(K)
    name_of = {comp: gmm_names[r] for r, comp in enumerate(comp_order)}
    gmm_class = np.array([name_of[l] for l in lab], dtype=object)
    conf = P.max(1)
    probs = {name_of[c]: P[:, c] for c in comp_order}
    if K == 1:
        notes.append("GMM: one component fits best - the pores form a single "
                     "population, so there is no round/irregular split.")
    empty = [nm for nm in gmm_names if not (gmm_class == nm).any()]
    if empty:
        notes.append(f"GMM: no pore is assigned mainly to {', '.join(empty)}.")
    if k_km > 1 and len(set(km_class)) == 1:
        notes.append("K-means: all pores fell into one class.")

    # ---- statistics ----
    progress(85, "Statistics...")
    var_arrays = {"circularity": circ, "area_px": area, "perimeter_px": perim}

    def stats_of(mask):
        return {v: describe(a[mask & ~np.isnan(a)]) for v, a in var_arrays.items()}

    all_mask = np.ones(n, bool)
    total_area = area.sum()

    def model_block(classes, names, extra=None):
        summary = []
        for nm in names:
            msk = classes == nm
            row = {"class": nm, "n": int(msk.sum()),
                   "share_pores": msk.sum() / n,
                   "total_area_px": float(area[msk].sum()),
                   "share_area": float(area[msk].sum() / total_area),
                   "stats": stats_of(msk)}
            if extra:
                row.update(extra(nm, msk))
            summary.append(row)
        per_image = []
        for im in image_names:
            im_m = img == im
            r = {"image": im, "od_pct": images.get(im, {}).get("od_pct"),
                 "n_pores": int(im_m.sum())}
            a_im = area[im_m].sum()
            for nm in names:
                msk = im_m & (classes == nm)
                r[f"n_{nm}"] = int(msk.sum())
                r[f"area_share_{nm}"] = float(area[msk].sum() / a_im) if a_im else 0.0
            per_image.append(r)
        per_sample = []
        for sn in sample_names:
            s_m = smp == sn
            r = {"sample": sn, **sample_info[sn], "n_pores": int(s_m.sum())}
            a_s = area[s_m].sum()
            for nm in names:
                msk = s_m & (classes == nm)
                r[f"n_{nm}"] = int(msk.sum())
                r[f"area_share_{nm}"] = float(area[msk].sum() / a_s) if a_s else 0.0
            per_sample.append(r)
        corr = None
        irr = names[-1]
        ods = [r["od_pct"] for r in per_image]
        if len(names) > 1 and n_img >= 5 and all(o is not None for o in ods):
            counts = [r[f"n_{irr}"] for r in per_image]
            if len(set(counts)) > 1 and len(set(ods)) > 1:
                rho, p = stats.spearmanr(counts, ods)
                corr = {"x": f"n_{irr}", "rho": float(rho), "p": float(p),
                        "n_images": n_img}
            else:
                corr = {"x": f"n_{irr}", "rho": None, "p": None, "n_images": n_img,
                        "why": "constant values"}
        return {"summary": summary, "per_image": per_image,
                "per_sample": per_sample, "spearman": corr}

    kmeans = {"k": k_km, "names": km_names, **model_block(km_class, km_names)}
    gmm_res = {
        "k": K, "k_best": k_best, "method": method, "names": gmm_names,
        **model_block(gmm_class, gmm_names, extra=lambda nm, msk: {
            "n_uncertain": int((conf[msk] < UNCERTAIN_BELOW).sum()),
            "weight": float(m.weights_[comp_order[gmm_names.index(nm)]]),
        }),
        "means": means, "covariances": m.covariances_, "comp_order": comp_order,
        "name_of": name_of, "scale": sc.scale_,
    }
    per_image_stats = {im: stats_of(img == im) for im in image_names}
    per_sample_stats = {sn: stats_of(smp == sn) for sn in sample_names}

    return {
        "prep": prep, "notes": notes,
        "pores": {"row": np.array([p["row"] for p in kept]), "image": img,
                  "sample": smp, "area": area, "circ": circ, "perim": perim, "logA": logA,
                  "km_class": km_class, "gmm_class": gmm_class, "conf": conf,
                  "probs": probs},
        "batch_stats": stats_of(all_mask),
        "image_stats": per_image_stats,
        "image_names": image_names,
        "sample_stats": per_sample_stats,
        "sample_names": sample_names,
        "sample_info": sample_info,
        "kmeans": kmeans, "gmm": gmm_res,
        "selection": {"silhouette": sil, "bic": bic, "loio": loio},
    }


# ---------------------------------------------------------------------------
# Excel output
# ---------------------------------------------------------------------------
def _fmt_settings(s: MorphSettings) -> list:
    return [["Minimum area (px)", s.min_area],
            ["Exclude pores touching the image border", "yes" if s.exclude_border else "no"],
            ["K-means k", s.kmeans_k], ["GMM k", s.gmm_k]]


def stats_rows(res: dict) -> list[list]:
    """Long table: scope, group, variable, n, min, max, median, mean, std."""
    rows = []

    def add(scope, group, st):
        for v in STAT_VARS:
            d = st[v]
            rows.append([scope, group, v, d["n"], d["min"], d["max"],
                         d["median"], d["mean"], d["std"]])

    add("Batch", "all pores", res["batch_stats"])
    for sn in res["sample_names"]:
        add("Sample", sn, res["sample_stats"][sn])
    for im in res["image_names"]:
        add("Image", im, res["image_stats"][im])
    for key, label in (("kmeans", "K-means"), ("gmm", "GMM")):
        for c in res[key]["summary"]:
            add(f"{label} cluster (k={res[key]['k']})", c["class"], c["stats"])
    return rows


STATS_HEADER = ["Scope", "Group", "Variable", "n", "min", "max", "median",
                "mean", "std (ddof=1)"]


def _write_table(ws, start_row, header, rows, bold):
    for j, h in enumerate(header, start=1):
        ws.cell(start_row, j, h).font = bold
    for i, r in enumerate(rows, start=start_row + 1):
        for j, v in enumerate(r, start=1):
            ws.cell(i, j, v)
    return start_row + len(rows) + 2


def _cluster_sheet(ws, block, bold, gmm_extra=False):
    r = 1
    ws.cell(r, 1, f"Cluster summary (k = {block['k']})").font = bold
    header = ["class", "n", "share of pores", "total area (px)", "share of pore area",
              "mean circularity", "median area (px)"]
    if gmm_extra:
        header += ["n uncertain (confidence < 0.9)", "mixture weight"]
    rows = []
    for c in block["summary"]:
        row = [c["class"], c["n"], c["share_pores"], c["total_area_px"], c["share_area"],
               c["stats"]["circularity"]["mean"], c["stats"]["area_px"]["median"]]
        if gmm_extra:
            row += [c["n_uncertain"], c["weight"]]
        rows.append(row)
    r = _write_table(ws, r + 1, header, rows, bold)

    ws.cell(r, 1, "Per image").font = bold
    names = block["names"]
    header = (["Image ID/Name", "Optical Density (%)", "n pores"]
              + [f"n {nm}" for nm in names]
              + [f"area share {nm}" for nm in names])
    rows = [[p["image"], p["od_pct"], p["n_pores"]]
            + [p[f"n_{nm}"] for nm in names]
            + [p[f"area_share_{nm}"] for nm in names] for p in block["per_image"]]
    r = _write_table(ws, r + 1, header, rows, bold)

    if block["per_sample"]:
        ws.cell(r, 1, "Per sample (all images of the sample pooled)").font = bold
        header = (["Sample", "Images", "Pooled Optical Density (%)", "n pores"]
                  + [f"n {nm}" for nm in names]
                  + [f"area share {nm}" for nm in names])
        rows = [[p["sample"], p["n_images"], p["od_pct"], p["n_pores"]]
                + [p[f"n_{nm}"] for nm in names]
                + [p[f"area_share_{nm}"] for nm in names]
                for p in block["per_sample"]]
        r = _write_table(ws, r + 1, header, rows, bold)

    sp = block["spearman"]
    ws.cell(r, 1, "Spearman correlation").font = bold
    if sp is None:
        ws.cell(r + 1, 1, "not computed (needs >= 5 images with optical density "
                          "and more than one class)")
    elif sp["rho"] is None:
        ws.cell(r + 1, 1, f"{sp['x']} vs optical density: undefined ({sp['why']})")
    else:
        _write_table(ws, r + 1, ["x", "y", "rho", "p", "images"],
                     [[sp["x"], "Optical Density (%)", sp["rho"], sp["p"],
                       sp["n_images"]]], bold)


def write_excel(path: Path, res: dict) -> Path:
    """Add morphology columns + sheets to the batch workbook (in place)."""
    from openpyxl import load_workbook
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter

    bold = Font(bold=True)
    wb = load_workbook(path)
    ws = wb[DET_SHEET]

    # drop columns from a previous run, then append fresh ones
    header = [c.value for c in ws[1]]
    if FIRST_ADDED_COL in header:
        first = header.index(FIRST_ADDED_COL) + 1
        ws.delete_cols(first, ws.max_column - first + 1)
    base = ws.max_column
    gnames = res["gmm"]["names"]
    new_cols = (["kmeans_class", "gmm_class", "gmm_confidence", "gmm_uncertain"]
                + [f"p_{nm}" for nm in gnames])
    for j, h in enumerate(new_cols, start=base + 1):
        ws.cell(1, j, h).font = bold
        ws.column_dimensions[get_column_letter(j)].width = max(12, len(h) + 3)
    P = res["pores"]
    for i, row in enumerate(P["row"]):
        vals = [P["km_class"][i], P["gmm_class"][i], float(P["conf"][i]),
                "yes" if P["conf"][i] < UNCERTAIN_BELOW else "no"]
        vals += [float(P["probs"][nm][i]) if nm in P["probs"] else 0.0 for nm in gnames]
        for j, v in enumerate(vals, start=base + 1):
            ws.cell(int(row), j, v)

    for name in NEW_SHEETS:
        if name in wb.sheetnames:
            del wb[name]

    # Morphology Stats
    ws = wb.create_sheet("Morphology Stats")
    prep = res["prep"]
    r = _write_table(ws, 1, ["Setting", "Value"], _fmt_settings(prep["settings"]), bold)
    r = _write_table(ws, r, ["Data", "Pores"], [
        ["Detections in sheet", prep["n_total"]],
        [f"Dropped: area < {prep['settings'].min_area:g} px", prep["n_small"]],
        ["Dropped: touching image border", prep["n_border"]],
        ["Analysed", prep["n"]],
        ["Images", len(res["image_names"])],
        ["Samples", len(res["sample_names"]) or len(res["image_names"])],
    ], bold)
    if res["notes"]:
        ws.cell(r, 1, "Notes").font = bold
        for i, note in enumerate(res["notes"], start=r + 1):
            ws.cell(i, 1, note)
        r += len(res["notes"]) + 2
    _write_table(ws, r, STATS_HEADER, stats_rows(res), bold)
    for col, w in zip("ABCDEFGHI", (30, 22, 14, 8, 12, 12, 12, 12, 12)):
        ws.column_dimensions[col].width = w

    _cluster_sheet(wb.create_sheet("Clusters K-means"), res["kmeans"], bold)
    _cluster_sheet(wb.create_sheet("Clusters GMM"), res["gmm"], bold, gmm_extra=True)
    for name in ("Clusters K-means", "Clusters GMM"):
        for col in "ABCDEFGHIJKL":
            wb[name].column_dimensions[col].width = 18

    ws = wb.create_sheet("Model Selection")
    sel = res["selection"]
    r = _write_table(ws, 1, ["K-means k", "silhouette score"],
                     [[k, v] for k, v in sel["silhouette"].items()], bold)
    ws.cell(r, 1, f"K-means used: k = {res['kmeans']['k']}  (n_init=50, random_state=0)")
    r += 2
    r = _write_table(ws, r, ["GMM k", "BIC (lower = better)",
                             "held-out log-likelihood per pore (higher = better)"],
                     [[k, sel["bic"].get(k), sel["loio"].get(k)] for k in sel["bic"]],
                     bold)
    ws.cell(r, 1, f"GMM used: k = {res['gmm']['k']}  -  chosen by {res['gmm']['method']}")
    ws.cell(r + 1, 1, "GMM: full covariance, n_init=20, random_state=0; "
                      "leave-one-image-out fits use n_init=5.")
    for col, w in zip("ABC", (14, 22, 46)):
        ws.column_dimensions[col].width = w

    tmp = path.with_name(path.stem + ".morph_tmp.xlsx")
    wb.save(tmp)
    os.replace(tmp, path)
    return path


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def build_figure(res: dict):
    """4-panel figure (matplotlib Figure, no pyplot - safe off the UI thread)."""
    from matplotlib.figure import Figure
    from matplotlib.patches import Ellipse

    P, G = res["pores"], res["gmm"]
    names = G["names"]
    colors = class_colors(names)
    fig = Figure(figsize=(11, 8.4), dpi=100, facecolor="white")
    ax = fig.subplots(2, 2)
    for a in ax.ravel():
        a.grid(True, color=GRID, lw=0.6)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color(MUTED)
        a.tick_params(colors=INK2, labelsize=8)

    def title(a, t):
        a.set_title(t, loc="left", fontsize=10, fontweight="bold", color=INK)

    # A: circularity histogram
    A = ax[0, 0]
    A.hist(P["circ"], bins=np.linspace(0, 1, 26), color=ROUND_COLOR,
           edgecolor="white", lw=1.2)
    A.set_xlim(0, 1)
    A.set_xlabel("Circularity (4πA/P²)", color=INK2)
    A.set_ylabel("Number of pores", color=INK2)
    title(A, f"A  Circularity distribution (n = {len(P['circ'])})")

    # B: circularity vs log area, GMM classes + 1σ / 2σ ellipses
    B = ax[0, 1]
    S = np.diag(G["scale"])
    for comp in G["comp_order"][::-1]:
        nm = G["name_of"][comp]
        msk = P["gmm_class"] == nm
        col = colors[nm]
        sure = msk & (P["conf"] >= UNCERTAIN_BELOW)
        unsure = msk & (P["conf"] < UNCERTAIN_BELOW)
        share = next(c["share_area"] for c in G["summary"] if c["class"] == nm)
        B.scatter(P["logA"][sure], P["circ"][sure], s=20, color=col,
                  edgecolor="white", lw=0.5, zorder=3,
                  label=f"{nm} (n={int(msk.sum())}, {share * 100:.0f}% of area)")
        B.scatter(P["logA"][unsure], P["circ"][unsure], s=20, facecolor="white",
                  edgecolor=col, lw=1.1, zorder=3)
        cov = (S @ G["covariances"][comp] @ S)[[1, 0]][:, [1, 0]]
        vals, vecs = np.linalg.eigh(cov)
        vals = np.clip(vals, 0, None)
        ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
        for ns, alpha in ((1, 0.9), (2, 0.45)):
            B.add_patch(Ellipse((G["means"][comp, 1], G["means"][comp, 0]),
                                2 * ns * np.sqrt(vals[1]), 2 * ns * np.sqrt(vals[0]),
                                angle=ang, fill=False, color=col, lw=1.3,
                                alpha=alpha, zorder=2))
    B.scatter([], [], s=20, facecolor="white", edgecolor=MUTED, lw=1.1,
              label="open = uncertain (p < 0.9)")
    lo, hi = np.floor(P["logA"].min()), np.ceil(P["logA"].max())
    if hi <= lo:
        hi = lo + 1
    ticks = np.arange(lo, hi + 1)
    B.set_xticks(ticks)
    B.set_xticklabels([f"$10^{{{int(v)}}}$" for v in ticks])
    B.set_xlim(lo - 0.1, hi + 0.1)
    B.set_ylim(-0.32, 1.08)
    B.set_xlabel("Pore area (px, log scale)", color=INK2)
    B.set_ylabel("Circularity", color=INK2)
    title(B, f"B  GMM, k = {G['k']}: 1σ / 2σ ellipses")
    B.legend(frameon=False, loc="lower left", fontsize=7.5)

    # C: model selection
    C = ax[1, 0]
    sel = res["selection"]
    if sel["loio"]:
        ks = list(sel["loio"])
        vals = [sel["loio"][k] for k in ks]
        C.plot(ks, vals, color=ROUND_COLOR, lw=2, marker="o", ms=6)
        best = G["k_best"]
        C.scatter([best], [sel["loio"][best]], s=140, facecolor="none",
                  edgecolor=INK, lw=1.2, zorder=4)
        C.set_ylabel("Held-out log-likelihood per pore\n(leave one image out)",
                     color=INK2)
        title(C, f"C  How many GMM components?  best k = {best}")
    else:
        ks = list(sel["bic"])
        C.plot(ks, [sel["bic"][k] for k in ks], color=ROUND_COLOR, lw=2,
               marker="o", ms=6)
        C.set_ylabel("BIC (lower = better)", color=INK2)
        title(C, f"C  GMM by BIC (< 3 images)  best k = {G['k_best']}")
    C.set_xticks(ks)
    C.set_xlabel("Number of GMM components k", color=INK2)
    if sel["bic"]:
        C.text(0.98, 0.04, "BIC: " + ", ".join(f"k={k} {b:.0f}"
                                               for k, b in sel["bic"].items()),
               transform=C.transAxes, ha="right", va="bottom", fontsize=7.5, color=INK2)

    # D: area share by GMM class per sample (per image when every sample has
    # one image), sorted by optical density
    D = ax[1, 1]
    by_sample = bool(G["per_sample"])
    rows = list(G["per_sample"] if by_sample else G["per_image"])
    if all(r["od_pct"] is not None for r in rows):
        rows.sort(key=lambda r: r["od_pct"])
    yy = np.arange(len(rows))
    left = np.zeros(len(rows))
    for nm in names:
        v = np.array([r[f"area_share_{nm}"] for r in rows]) * 100
        D.barh(yy, v, left=left, color=colors[nm], height=0.7, edgecolor="white",
               lw=1.2, label=nm)
        left += v
    D.set_yticks(yy)
    D.set_yticklabels([
        (f"{r['sample']} (n={r['n_images']})" if by_sample
         else f"{Path(r['image']).stem}")
        + (f"  ({r['od_pct']:.2f}%)" if r["od_pct"] is not None else "")
        for r in rows], fontsize=7.5)
    D.set_xlim(0, 100)
    D.set_xlabel(f"Share of the {'sample' if by_sample else 'image'}'s "
                 "pore area (%)", color=INK2)
    D.grid(axis="y", visible=False)
    title(D, f"D  Pore area by GMM class, per {'sample' if by_sample else 'image'}")
    D.legend(frameon=False, ncol=len(names), loc="upper center",
             bbox_to_anchor=(0.5, -0.12), fontsize=8)
    sp = G["spearman"]
    if sp and sp["rho"] is not None:
        D.text(0.5, -0.24, f"{sp['x']} vs optical density: Spearman ρ = "
                           f"{sp['rho']:.2f} (p = {sp['p']:.2g})",
               transform=D.transAxes, ha="center", fontsize=8, color=INK2)

    fig.tight_layout(h_pad=2.4, w_pad=2.5)
    return fig


def save_figure(fig, xlsx_path: Path) -> Path:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    out = xlsx_path.with_name(f"{xlsx_path.stem}_pore_morphology.png")
    FigureCanvasAgg(fig)
    fig.savefig(out, dpi=200, facecolor="white")
    return out


def run_on_file(path: Path, s: MorphSettings, progress=lambda pct, text: None):
    """Full analysis: read -> analyse -> write Excel -> figure.  Returns
    (result, figure, png path)."""
    progress(2, "Reading Excel...")
    res = analyse(read_batch_xlsx(path), s, progress)
    progress(90, "Writing Excel...")
    write_excel(path, res)
    progress(95, "Rendering figure...")
    fig = build_figure(res)
    png = save_figure(fig, path)
    res["xlsx_path"], res["png_path"] = path, png
    return res, fig, png
