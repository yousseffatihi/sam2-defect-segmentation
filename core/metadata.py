"""Per-image process metadata (laser parameters etc.).

Values are stored exactly as entered - no unit conversion - so numbers typed
here (or imported from a spreadsheet) round-trip unchanged into the exports.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

# Units follow the lab spreadsheet; edit them in "Fields & units" if needed.
DEFAULT_FIELDS = [
    {"key": "laser_power", "label": "Laser Power", "unit": "W"},
    {"key": "scan_speed", "label": "Scan Speed", "unit": "mm/s"},
    {"key": "hatch_spacing", "label": "Hatch Spacing", "unit": "mm"},
    {"key": "ved", "label": "Volumetric Energy Density", "unit": "J/mm³"},
]

# Extra header spellings recognised when importing a spreadsheet.
_ALIASES = {
    "laser_power": {"power", "lp", "p", "laser power"},
    "scan_speed": {"speed", "ss", "v", "scanning speed", "scan velocity"},
    "hatch_spacing": {"hs", "h", "hatch", "hatch distance", "hatch space"},
    "ved": {"ved", "e", "energy density", "vol energy density"},
}

_IMAGE_HEADERS = {
    "image", "images", "image name", "image id", "image id name", "file",
    "filename", "file name", "name", "sample", "sample id", "sample name", "id",
}


def default_fields() -> list[dict]:
    return [dict(f) for f in DEFAULT_FIELDS]


def field_header(f: dict) -> str:
    return f"{f['label']} ({f['unit']})" if f.get("unit") else f["label"]


def make_key(label: str, taken) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_") or "field"
    key, n = base, 2
    while key in taken:
        key, n = f"{base}_{n}", n + 1
    return key


def parse_value(text) -> float | None:
    """Parse a user/spreadsheet number; accepts a decimal comma."""
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return float(text)
    s = str(text).strip().replace(" ", "")
    if s.count(",") == 1 and "." not in s:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def format_value(v) -> str:
    if v is None or v == "":
        return ""
    if isinstance(v, float):
        return f"{v:.10g}"
    return str(v)


def labeled(fields: list[dict], values: dict | None) -> dict:
    """{column header: value} for every field, blank when unset."""
    values = values or {}
    return {field_header(f): values.get(f["key"], "") for f in fields}


# ---------------------------------------------------------------------------
# Spreadsheet import
# ---------------------------------------------------------------------------
def _norm(header) -> str:
    s = re.sub(r"[\(\[].*?[\)\]]", " ", str(header or "").lower())
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s).split())


def _read_rows(path: Path) -> list[list]:
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook
        wb = load_workbook(path, read_only=True, data_only=True)
        try:
            return [list(r) for r in wb.worksheets[0].iter_rows(values_only=True)]
        finally:
            wb.close()
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    return [row for row in csv.reader(text.splitlines(), dialect)]


def import_table(path: str | Path, fields: list[dict], samples: dict):
    """Read metadata from an .xlsx/.csv table.

    `samples` is {sample name: [image paths]}.  Rows are matched to samples
    by sample name, or by the file name of one of its images (with or
    without extension); columns are matched to fields by label, key or a
    common abbreviation.  Returns ({sample: {key: value}}, report lines).
    """
    rows = [r for r in _read_rows(Path(path))
            if any(c not in (None, "") for c in r)]
    if not rows:
        return {}, ["The file has no data."]
    header = [_norm(c) for c in rows[0]]

    img_col = next((i for i, h in enumerate(header) if h in _IMAGE_HEADERS), None)
    if img_col is None:
        img_col = next((i for i, h in enumerate(header)
                        if "image" in h or "file" in h), 0)

    col_for: dict[str, int] = {}
    for f in fields:
        names = {_norm(f["label"]), _norm(f["key"].replace("_", " "))}
        names |= _ALIASES.get(f["key"], set())
        for i, h in enumerate(header):
            if i != img_col and h in names and i not in col_for.values():
                col_for[f["key"]] = i
                break

    lookup: dict[str, str] = {}
    for smp in samples:                  # sample names take precedence
        lookup.setdefault(str(smp).lower(), smp)
    for smp, paths in samples.items():
        for p in paths:
            lookup.setdefault(Path(p).name.lower(), smp)
            lookup.setdefault(Path(p).stem.lower(), smp)

    out: dict[str, dict] = {}
    unmatched, conflicts = [], set()
    for r in rows[1:]:
        cell = str(r[img_col]).strip() if img_col < len(r) and r[img_col] is not None else ""
        if not cell:
            continue
        if isinstance(r[img_col], float) and r[img_col].is_integer():
            cell = str(int(r[img_col]))           # Excel number 13.0 -> "13"
        key = " ".join(cell.lower().split())
        p = lookup.get(key) or lookup.get(Path(key).stem)
        if p is None:
            unmatched.append(cell)
            continue
        vals = {}
        for k, i in col_for.items():
            v = parse_value(r[i]) if i < len(r) and r[i] not in (None, "") else None
            if v is not None:
                vals[k] = v
        if vals:
            prev = out.setdefault(p, {})
            if any(k in prev and prev[k] != v for k, v in vals.items()):
                conflicts.add(p)
            prev.update(vals)

    labels = {f["key"]: f["label"] for f in fields}
    report = [
        f"Image column: '{rows[0][img_col]}'",
        "Matched columns: " + (", ".join(
            f"{labels[k]} <- '{rows[0][i]}'" for k, i in col_for.items()) or "none"),
        f"Samples matched: {len(out)} of {len(samples)}",
    ]
    missing = [labels[f["key"]] for f in fields if f["key"] not in col_for]
    if missing:
        report.append("No column found for: " + ", ".join(missing))
    if unmatched:
        report.append(f"{len(unmatched)} row(s) matched no sample, e.g. "
                      + ", ".join(unmatched[:3]))
    if conflicts:
        report.append("Several rows with different values for: "
                      + ", ".join(sorted(map(str, conflicts)))
                      + " (the last row was used)")
    return out, report
