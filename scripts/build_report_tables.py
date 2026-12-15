#!/usr/bin/env python3
"""Write every report table (Markdown + LaTeX) from JSONs, with renderer + provenance."""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.report_json_utils import (  # noqa: E402
    SCALE_LABELS,
    SCALE_ORDER,
    extract_psnr_curve,
    load_json,
    mean_psnr,
    psnr_at,
)

OUT = REPO / "reports" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

PROVENANCE: List[Tuple[str, str, str]] = []  # table, cell, json path


@dataclass
class Row:
    label: str
    renderer: str
    path_6v: Optional[Path]
    path_4v: Optional[Path]
    prefer_filter: Optional[str] = None
    note: str = ""


def _rel(p: Optional[Path]) -> str:
    if p is None:
        return "—"
    try:
        return str(p.relative_to(REPO)).replace("\\", "/")
    except ValueError:
        return str(p)


def _curve_or_none(path: Optional[Path], prefer: Optional[str]) -> Optional[Dict[str, float]]:
    if path is None or not path.exists():
        return None
    d = load_json(path)
    # Guard: do not publish invalid p2_2 mip official rows
    if (
        d.get("screen_filter") == "mip"
        and path.name.startswith("official_re10k_")
        and "p2_2" in path.name
    ):
        return None
    xs, ys, _ = extract_psnr_curve(d, prefer_filter=prefer)
    return {f"{x:g}": y for x, y in zip(xs, ys)}


def _fmt(v: Optional[float]) -> str:
    return "—" if v is None else f"{v:.2f}"


def _register(table: str, cell: str, path: Optional[Path]) -> None:
    PROVENANCE.append((table, cell, _rel(path) if path and path.exists() else "MISSING"))


def md_escape(s: str) -> str:
    return s.replace("|", "\\|")


def write_main_table(rows: List[Row]) -> None:
    table_id = "main_re10k_official"
    headers = ["Label", "Renderer", "Ctx", "1/4x", "1/2x", "1x", "2x", "4x", "Mean", "Note"]
    md_lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    tex_rows = []

    for row in rows:
        for ctx, path in (("6v", row.path_6v), ("4v", row.path_4v)):
            curve = _curve_or_none(path, row.prefer_filter)
            vals = []
            for s, lab in zip(SCALE_ORDER, SCALE_LABELS):
                v = None if curve is None else curve.get(f"{s:g}")
                vals.append(v)
                _register(table_id, f"{row.label}/{ctx}/{lab}", path)
            mean = None if curve is None else sum(x for x in vals if x is not None) / max(
                1, sum(1 for x in vals if x is not None)
            )
            _register(table_id, f"{row.label}/{ctx}/mean", path)
            cells = [
                row.label,
                row.renderer,
                ctx,
                *[_fmt(v) for v in vals],
                _fmt(mean),
                row.note,
            ]
            md_lines.append("| " + " | ".join(md_escape(c) for c in cells) + " |")
            tex_rows.append(" & ".join(cells) + r" \\")

    (OUT / f"{table_id}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    tex = [
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        "Label & Renderer & Ctx & 1/4x & 1/2x & 1x & 2x & 4x & Mean & Note \\\\",
        r"\midrule",
        *tex_rows,
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    (OUT / f"{table_id}.tex").write_text("\n".join(tex), encoding="utf-8")
    print(f"Wrote {OUT / table_id}.md|.tex")


def write_crossover_table() -> None:
    table_id = "crossover_1x_4v6v"
    entries = [
        ("VolSplat", "dilation", 6, REPO / "reports/phase2/official_re10k_6v_volsplat_baseline.json", "dilation"),
        ("VolSplat", "dilation", 4, REPO / "reports/phase2/official_re10k_4v_volsplat_baseline.json", "dilation"),
        ("flat_IN (Ours)", "mip", 6, REPO / "reports/phase3/official_re10k_6v_p3_5_ctrl_flat_in.json", None),
        ("flat_IN (Ours)", "mip", 4, REPO / "reports/phase3/official_re10k_4v_p3_5_ctrl_flat_in.json", None),
    ]
    md = ["| Label | Renderer | Ctx | 1x PSNR |", "|---|---|---:|---:|"]
    tex = [
        r"\begin{tabular}{llrr}",
        r"\toprule Label & Renderer & Ctx & 1x PSNR \\ \midrule",
    ]
    for label, rend, ctx, path, pref in entries:
        v = psnr_at(load_json(path), 1.0, prefer_filter=pref) if path.exists() else None
        _register(table_id, f"{label}/{ctx}v/1x", path)
        md.append(f"| {label} | {rend} | {ctx}v | {_fmt(v)} |")
        tex.append(f"{label} & {rend} & {ctx} & {_fmt(v)} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}", ""]
    (OUT / f"{table_id}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT / f"{table_id}.tex").write_text("\n".join(tex), encoding="utf-8")
    print(f"Wrote {OUT / table_id}.md|.tex")


def write_param_tables() -> None:
    # Voxel pilots
    table_id = "param_voxel_pilots"
    rows = [
        ("0.001 (flat_IN 30K)", REPO / "reports/phase3/re10k50_6v_p3_5_ctrl_flat_in.json"),
        ("0.004 (pilot 10K)", REPO / "reports/phase3/re10k50_6v_p3_pilot_single_004.json"),
        ("0.008 (pilot 10K)", REPO / "reports/phase3/re10k50_6v_p3_pilot_single_008.json"),
    ]
    md = ["| Voxel | Gaussians | 1x | 1/4x |", "|---|---:|---:|---:|"]
    tex = [r"\begin{tabular}{lrrr}", r"\toprule Voxel & Gaussians & 1x & 1/4x \\ \midrule"]
    for lab, path in rows:
        if not path.exists():
            continue
        d = load_json(path)
        g = float(d.get("mean_total_voxels", 0))
        _register(table_id, f"{lab}/1x", path)
        _register(table_id, f"{lab}/1/4x", path)
        md.append(f"| {lab} | {g:.0f} | {_fmt(psnr_at(d,1.0))} | {_fmt(psnr_at(d,0.25))} |")
        tex.append(f"{lab} & {g:.0f} & {_fmt(psnr_at(d,1.0))} & {_fmt(psnr_at(d,0.25))} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}", ""]
    (OUT / f"{table_id}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT / f"{table_id}.tex").write_text("\n".join(tex), encoding="utf-8")

    # Pyramid soft/hard/native
    table_id = "param_pyramid_2c"
    pyr = [
        ("soft", REPO / "reports/phase3/re10k50_6v_soft_p3_pilot_native_032.json"),
        ("hard", REPO / "reports/phase3/re10k50_6v_hard_p3_pilot_native_032.json"),
        ("native-only", REPO / "reports/phase3/re10k50_6v_nativeonly_p3_pilot_native_032.json"),
    ]
    md = ["| Mode | RenGS@1/4x | 1/4x PSNR | 1x PSNR |", "|---|---:|---:|---:|"]
    tex = [r"\begin{tabular}{lrrr}", r"\toprule Mode & RenGS@1/4x & 1/4x & 1x \\ \midrule"]
    for lab, path in pyr:
        d = load_json(path)
        gs = float(d["scales"]["0.25x"]["mean_rendered_gs"])
        _register(table_id, f"{lab}/1/4x", path)
        md.append(
            f"| {lab} | {gs:.0f} | {_fmt(psnr_at(d,0.25))} | {_fmt(psnr_at(d,1.0))} |"
        )
        tex.append(
            f"{lab} & {gs:.0f} & {_fmt(psnr_at(d,0.25))} & {_fmt(psnr_at(d,1.0))} \\\\"
        )
    tex += [r"\bottomrule", r"\end{tabular}", ""]
    (OUT / f"{table_id}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT / f"{table_id}.tex").write_text("\n".join(tex), encoding="utf-8")
    print("Wrote param tables")


def write_acid_table() -> None:
    """Zero-shot ACID 6v; N must match DepthSplat (173)."""
    table_id = "acid_6v_n173"
    entries = [
        ("VolSplat", "dilation", REPO / "reports/phase2/official_acid_6v_volsplat_baseline.json", "dilation"),
        ("flat_IN (Ours)", "mip", REPO / "reports/phase3/official_acid_6v_p3_5_ctrl_flat_in.json", None),
        ("1x-only ablation", "mip", REPO / "reports/phase3/official_acid_6v_p3_5_ctrl_flat_in_1xonly.json", None),
        ("DepthSplat", "dilation", REPO / "reports/baselines/official_acid_6v_depthsplat.json", "dilation"),
        ("MVSplat", "dilation", REPO / "reports/baselines/official_acid_6v_mvsplat.json", "dilation"),
        ("pixelSplat", "dilation", None, "dilation"),  # not evaluated (~88 s/scene)
        ("HiSplat", "dilation", REPO / "reports/baselines/official_acid_6v_hisplat.json", "dilation"),
        ("AnySplat", "—", None, None),  # needs pose alignment
    ]
    ref = REPO / "reports/baselines/official_acid_6v_depthsplat.json"
    n_label = "N=173"
    if ref.exists():
        n_label = f"N={load_json(ref).get('num_scenes', 173)}"

    headers = ["Label", "Renderer", n_label, "1/4x", "1/2x", "1x", "2x", "4x", "Mean", "Note"]
    md_lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    tex_rows = []
    skip_notes = {
        "pixelSplat": "not evaluated (6-view inference ~88 s/scene on 12 GB)",
        "AnySplat": "not evaluated (needs pose alignment)",
    }
    for label, rend, path, pref in entries:
        curve = _curve_or_none(path, pref) if path is not None else None
        n_scenes = "—"
        note = skip_notes.get(label, "")
        if path is not None and path.exists():
            d = load_json(path)
            n_scenes = str(d.get("num_scenes", "—"))
            notes = d.get("notes") or []
            if isinstance(notes, list) and notes:
                note = "; ".join(str(x) for x in notes)
        vals = []
        for s, lab in zip(SCALE_ORDER, SCALE_LABELS):
            v = None if curve is None else curve.get(f"{s:g}")
            vals.append(v)
            _register(table_id, f"{label}/{lab}", path)
        mean = None if curve is None else sum(x for x in vals if x is not None) / max(
            1, sum(1 for x in vals if x is not None)
        )
        _register(table_id, f"{label}/mean", path)
        cells = [label, rend, n_scenes, *[_fmt(v) for v in vals], _fmt(mean), note]
        md_lines.append("| " + " | ".join(md_escape(c) for c in cells) + " |")
        tex_rows.append(" & ".join(cells) + r" \\")

    (OUT / f"{table_id}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    tex = [
        rf"% ACID zero-shot 6v ({n_label})",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        f"Label & Renderer & {n_label} & 1/4x & 1/2x & 1x & 2x & 4x & Mean & Note \\\\",
        r"\midrule",
        *tex_rows,
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    (OUT / f"{table_id}.tex").write_text("\n".join(tex), encoding="utf-8")
    print(f"Wrote {OUT / table_id}.md|.tex")


def write_dl3dv_table() -> None:
    """DL3DV real-HR 6v: VolSplat + flat_IN + 1x-only (same scene list)."""
    table_id = "dl3dv_6v"
    entries = [
        ("VolSplat", "dilation", REPO / "reports/phase2/control_volsplat_dl3dv_6v.json", "dilation"),
        ("flat_IN (Ours)", "mip", REPO / "reports/phase3/dl3dv_6v_p3_5_ctrl_flat_in.json", None),
        ("1x-only ablation", "mip", REPO / "reports/phase3/dl3dv_6v_p3_5_ctrl_flat_in_1xonly.json", None),
    ]
    headers = ["Label", "Renderer", "N", "1/4x", "1/2x", "1x", "2x", "4x", "Mean", "Note"]
    md_lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    tex_rows = []
    for label, rend, path, pref in entries:
        curve = _curve_or_none(path, pref)
        n_scenes = "—"
        note = ""
        if path.exists():
            d = load_json(path)
            n_scenes = str(d.get("num_scenes", d.get("n_scenes", "—")))
            notes = d.get("notes") or []
            if isinstance(notes, list) and notes:
                note = "; ".join(str(x) for x in notes)
        vals = []
        for s, lab in zip(SCALE_ORDER, SCALE_LABELS):
            v = None if curve is None else curve.get(f"{s:g}")
            vals.append(v)
            _register(table_id, f"{label}/{lab}", path)
        mean = None if curve is None else sum(x for x in vals if x is not None) / max(
            1, sum(1 for x in vals if x is not None)
        )
        _register(table_id, f"{label}/mean", path)
        cells = [label, rend, n_scenes, *[_fmt(v) for v in vals], _fmt(mean), note]
        md_lines.append("| " + " | ".join(md_escape(c) for c in cells) + " |")
        tex_rows.append(" & ".join(cells) + r" \\")

    (OUT / f"{table_id}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    tex = [
        r"% DL3DV real-HR 6v",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        "Label & Renderer & N & 1/4x & 1/2x & 1x & 2x & 4x & Mean & Note \\\\",
        r"\midrule",
        *tex_rows,
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    (OUT / f"{table_id}.tex").write_text("\n".join(tex), encoding="utf-8")
    print(f"Wrote {OUT / table_id}.md|.tex")


def write_provenance() -> None:
    lines = ["| Table | Cell | JSON |", "|---|---|---|"]
    for table, cell, path in PROVENANCE:
        lines.append(f"| `{table}` | `{cell}` | `{path}` |")
    (OUT / "PROVENANCE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "PROVENANCE.json").write_text(
        json.dumps([{"table": t, "cell": c, "json": p} for t, c, p in PROVENANCE], indent=2),
        encoding="utf-8",
    )
    print(f"Wrote provenance ({len(PROVENANCE)} cells)")


def main() -> None:
    rows = [
        Row("VolSplat", "dilation",
            REPO / "reports/phase2/official_re10k_6v_volsplat_baseline.json",
            REPO / "reports/phase2/official_re10k_4v_volsplat_baseline.json",
            "dilation"),
        Row("p2_1 mip2d", "mip",
            REPO / "reports/phase2/official_re10k_6v_p2_1_mip2d.json",
            REPO / "reports/phase2/official_re10k_4v_p2_1_mip2d.json",
            "mip"),
        Row("p2_2 bandlimit3d", "dilation",
            REPO / "reports/phase2/official_re10k_6v_p2_2_bandlimit3d.json",
            REPO / "reports/phase2/official_re10k_4v_p2_2_bandlimit3d.json",
            "dilation",
            note="dilation re-score (overwrite invalid mip)"),
        Row("p2_3a", "mip",
            REPO / "reports/phase2/official_re10k_6v_p2_3a_bn6v.json",
            REPO / "reports/phase2/official_re10k_4v_p2_3a_bn6v.json",
            "mip"),
        Row("p2_3b", "mip",
            REPO / "reports/phase2/official_re10k_6v_p2_3b_bn6v.json",
            REPO / "reports/phase2/official_re10k_4v_p2_3b_bn6v.json",
            "mip"),
        Row("p2_5", "mip",
            REPO / "reports/phase2/official_re10k_6v_p2_5_bn6v.json",
            REPO / "reports/phase2/official_re10k_4v_p2_5_bn6v.json",
            "mip"),
        Row("flat_IN (Ours)", "mip",
            REPO / "reports/phase3/official_re10k_6v_p3_5_ctrl_flat_in.json",
            REPO / "reports/phase3/official_re10k_4v_p3_5_ctrl_flat_in.json"),
        Row("1x-only ablation", "mip",
            REPO / "reports/phase3/official_re10k_6v_p3_5_ctrl_flat_in_1xonly.json",
            REPO / "reports/phase3/official_re10k_4v_p3_5_ctrl_flat_in_1xonly.json"),
        Row("p2_0 10K-step control", "dilation",
            None,
            None,
            "dilation",
            note="skipped (deadline)"),
        Row("DepthSplat", "dilation",
            REPO / "reports/baselines/official_re10k_6v_depthsplat.json",
            REPO / "reports/baselines/official_re10k_4v_depthsplat.json",
            "dilation",
            note="mip TTF also in JSON (~10-12 dB)"),
        Row("MVSplat", "dilation",
            REPO / "reports/baselines/official_re10k_6v_mvsplat.json",
            None,
            "dilation",
            note="4v skipped (deadline)"),
        Row("pixelSplat", "dilation",
            None,
            None,
            "dilation",
            note="not evaluated (6-view inference ~88 s/scene on 12 GB)"),
        Row("HiSplat", "dilation",
            REPO / "reports/baselines/official_re10k_6v_hisplat.json",
            None,
            "dilation",
            note="2-view ckpt @ 6v; 4v skipped"),
        Row("AnySplat", "—",
            None,
            None,
            None,
            note="not evaluated (needs pose alignment)"),
    ]
    write_main_table(rows)
    write_crossover_table()
    write_param_tables()
    write_acid_table()
    write_dl3dv_table()
    write_provenance()


if __name__ == "__main__":
    main()
