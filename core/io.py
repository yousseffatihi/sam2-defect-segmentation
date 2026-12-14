from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path


def write_xlsx(path: Path, sheets: dict, log=None) -> Path | None:
    """Write {sheet_name: (headers, rows)} to xlsx, returns path or None."""
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font
        from openpyxl.utils import get_column_letter
    except ImportError:
        if log:
            log("openpyxl not installed - xlsx skipped.  pip install openpyxl")
        return None

    wb = Workbook()
    first = True
    for name, (headers, rows) in sheets.items():
        ws = wb.active if first else wb.create_sheet()
        ws.title = name[:31]
        first = False
        ws.append(list(headers))
        for cell in ws[1]:
            cell.font = Font(bold=True)
        for row in rows:
            ws.append(list(row))
        for col_idx, header in enumerate(headers, start=1):
            width = len(str(header))
            for row in rows:
                if col_idx - 1 < len(row):
                    width = max(width, len(str(row[col_idx - 1])))
            ws.column_dimensions[get_column_letter(col_idx)].width = min(40, width + 3)

    try:
        wb.save(path)
        return path
    except PermissionError:
        alt = path.with_name(
            f"{path.stem}_{datetime.now():%Y%m%d_%H%M%S}{path.suffix}"
        )
        wb.save(alt)
        if log:
            log(f"'{path.name}' locked - saved as '{alt.name}'")
        return alt


def write_detections_table(
    out_dir: Path, stem: str, detections: list, log=None, metadata=None
) -> Path | None:
    if not detections:
        return None
    headers = list(detections[0].keys())
    rows = [[d.get(h, "") for h in headers] for d in detections]
    sheets = {"Detections": (headers, rows)}
    if metadata:
        sheets["Metadata"] = (["Field", "Value"],
                              [[k, v] for k, v in metadata.items()])
    xlsx_path = write_xlsx(
        out_dir / f"{stem}_detections.xlsx", sheets, log=log,
    )
    if xlsx_path is not None:
        return xlsx_path
    csv_path = out_dir / f"{stem}_detections.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(detections)
    return csv_path


def _circularity_stats(detections) -> list:
    """[min, max, median, mean, std] of circularity; std is the sample std
    (ddof=1).  An image without pores gets 0 for all, as Mean Circularity
    always did; std needs at least 2 pores and is blank otherwise."""
    circs = sorted(float(d.get("circularity", 0.0)) for d in detections)
    n = len(circs)
    if n == 0:
        return [0.0, 0.0, 0.0, 0.0, ""]
    mean = sum(circs) / n
    mid = n // 2
    median = circs[mid] if n % 2 else (circs[mid - 1] + circs[mid]) / 2
    std = (sum((c - mean) ** 2 for c in circs) / (n - 1)) ** 0.5 if n > 1 else ""
    return [circs[0], circs[-1], median, mean, std]


def _sample_rows(results, sample_of, meta_headers, metadata, um) -> tuple:
    """'Samples' sheet: one row per sample, its images pooled."""
    groups: dict[str, list] = {}
    for r in results:
        groups.setdefault(sample_of(r), []).append(r)

    headers = ["Sample", *meta_headers, "Images", "Images OK", "Image Names",
               "Total Img_area", "Defect Count", "Sum of Defected Areas (px)"]
    if um > 0:
        headers.append("Sum of Defected Areas (µm²)")
    headers += [
        "Pooled Optical Density (%)", "Mean Optical Density (%)",
        "Std Optical Density (%)",
        "Min Circularity", "Max Circularity", "Median Circularity",
        "Mean Circularity", "Std Circularity",
    ]
    rows = []
    for sample, rs in groups.items():
        ok = [r for r in rs if not r.error]
        m = next((metadata[r.image_path] for r in rs if r.image_path in metadata), {})
        area = sum(r.image_w * r.image_h for r in ok)
        defect = sum(r.sum_area_px for r in ok)
        ods = [r.density_pct for r in ok]
        mean_od = sum(ods) / len(ods) if ods else ""
        std_od = ((sum((o - mean_od) ** 2 for o in ods) / (len(ods) - 1)) ** 0.5
                  if len(ods) > 1 else "")
        row = [sample, *[m.get(k, "") for k in meta_headers], len(rs), len(ok),
               ", ".join(r.image_name for r in rs), area,
               sum(len(r.detections) for r in ok), defect]
        if um > 0:
            row.append(defect * um * um)
        circ = (_circularity_stats([d for r in ok for d in r.detections])
                if ok else [""] * 5)          # no processed image: no numbers
        row += [defect / area * 100 if area else "", mean_od, std_od, *circ]
        rows.append(row)
    return headers, rows


def write_batch_xlsx(output_dir: str, results, params, log,
                     metadata: dict | None = None,
                     samples: dict | None = None) -> Path | None:
    """`metadata` maps image path -> {column header: value}; those columns
    are inserted right after the image name in the Results/Details sheets.
    `samples` maps image path -> sample name (default: the file stem); it
    adds a Sample column and a 'Samples' sheet pooling each sample's images."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata = metadata or {}
    samples = samples or {}

    def sample_of(r):
        return samples.get(r.image_path) or Path(r.image_name).stem
    meta_headers: list = []
    for r in results:
        for k in metadata.get(r.image_path, {}):
            if k not in meta_headers:
                meta_headers.append(k)

    def meta_cells(r):
        m = metadata.get(r.image_path, {})
        return [m.get(k, "") for k in meta_headers]

    main_headers = [
        "Image ID/Name", "Sample", *meta_headers, "Img_w", "Img_h", "Img_area",
        "Sum of Defected Areas (px)", "Optical Density",
    ]
    main_rows = []
    for r in results:
        if r.error:
            main_rows.append([r.image_name, sample_of(r), *meta_cells(r),
                              "", "", "", "", ""])
        else:
            main_rows.append([
                r.image_name, sample_of(r), *meta_cells(r), r.image_w, r.image_h,
                r.image_w * r.image_h, r.sum_area_px, r.optical_density,
            ])

    um = params.um_per_pixel
    detail_headers = [
        "Image ID/Name", "Sample", *meta_headers, "Img_w", "Img_h", "Img_area",
        "Defect Count", "Sum of Defected Areas (px)",
    ]
    if um > 0:
        detail_headers.append("Sum of Defected Areas (µm²)")
    detail_headers += [
        "Optical Density", "Optical Density (%)",
        "Min Circularity", "Max Circularity", "Median Circularity",
        "Mean Circularity", "Std Circularity",
        "Mean SAM2 Score", "Device", "Processing Scale",
        "Params", "Status",
    ]

    detail_rows = []
    for r in results:
        if r.error:
            row = (
                [r.image_name, sample_of(r), *meta_cells(r)]
                + [""] * (len(detail_headers) - 3 - len(meta_headers))
                + [f"ERROR: {r.error}"]
            )
        else:
            circ_stats = _circularity_stats(r.detections)
            row = [
                r.image_name, sample_of(r), *meta_cells(r), r.image_w, r.image_h,
                r.image_w * r.image_h, len(r.detections), r.sum_area_px,
            ]
            if um > 0:
                row.append(r.sum_area_px * um * um)
            row += [
                r.optical_density, r.density_pct,
                *circ_stats, r.mean_sam2_score, r.device, r.proc_scale,
                r.params_note or "global", "OK",
            ]
        detail_rows.append(row)

    # Every pore of every image (incl. circularity) in one sheet
    det_keys: list = []
    for r in results:
        for d in r.detections:
            for k in d:
                if k not in det_keys:
                    det_keys.append(k)
    pore_headers = ["Image ID/Name", "Sample"] + det_keys
    pore_rows = [
        [r.image_name, sample_of(r)] + [d.get(k, "") for k in det_keys]
        for r in results if not r.error
        for d in r.detections
    ]

    path = write_xlsx(
        out_dir / "batch_results.xlsx",
        {
            "Results": (main_headers, main_rows),
            "Samples": _sample_rows(results, sample_of, meta_headers,
                                    metadata, um),
            "Details": (detail_headers, detail_rows),
            "All Detections": (pore_headers, pore_rows),
        },
        log=log,
    )
    if path is None:
        log("ERROR: batch_results.xlsx failed - pip install openpyxl")
    return path
