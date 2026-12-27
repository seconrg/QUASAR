#!/usr/bin/env python3
"""Summarize the five-scene client runs:  summarize_five_scenes.py <results dir> [--gate robot_lab]

Reads <results dir>/<scene>/{decode_visible_rN.csv, decode_hidden_rN.csv, replay_rN/{build,draw,pose_check}.csv}
and writes results_runs.csv (one row per scene and run), results.csv (one row per scene, mean of its runs),
checks.csv and summary.md.  Standard library only.

Statistics (the same as the Robot Lab entry of 2026-12-12 and the desktop's five-scene replay of 2026-12-23):
  decode, visible layer   mean of parallel_ms over the payloads           (decbench, second pass)
  decode, hidden + wide   mean of quad_dec_parallel_ms over the frames    (hiddenbench, second pass)
  mesh rebuild            mean of mesh_gpu_ms over the 66 server frames   (GPU timestamps; per layer too)
  transfer                mean of transfer_ms (CPU-to-GPU upload; not a row of the paper's table)
  draw                    median of the repeated draws per client frame, then the mean over client frames

Checks per run: 66 server frames (14 reference + 52 residual), remote pose difference <= 1e-4, drawn triangles
within 0.1% of the desktop's replay of the same frames.  A note is printed when the runs of a scene differ by more
than 5% in rebuild or 15% in decode or draw (the 2026-12-12 runs differed by 13% in the visible layer's decode).
--gate <scene>: exit 4 when that scene's means differ by more than 15% from the Jetson values of 2026-12-12
(only Robot Lab has them), so a machine in another state is noticed before the other scenes are run.
"""
import csv
import os
import statistics as st
import sys

SCENES = ["robot_lab", "sponza", "sun_temple", "viking_village", "san_miguel"]
# drawn triangles per client frame (mean) in the desktop replay of the same frames with the same tool
DESKTOP_TRIS = {"robot_lab": 434365.6, "sponza": 677065.0, "sun_temple": 295479.0,
                "viking_village": 862276.8, "san_miguel": 2644307.6}
# desktop (RTX 4090) values of 2026-12-23, for the side-by-side table only
DESKTOP = {"robot_lab": (70.3, 0.53), "sponza": (89.9, 0.53), "sun_temple": (54.5, 0.46),
           "viking_village": (104.7, 0.56), "san_miguel": (229.1, 1.07)}
# Jetson, Robot Lab, 2026-12-12 (mean of three runs)
JETSON_20261212 = {"decode_visible": 7.55, "decode_hidden": 11.72, "rebuild": 133.9, "draw": 3.96}
GATE_TOLERANCE = 0.15


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def mean(v):
    v = [x for x in v if x == x]
    return sum(v) / len(v) if v else float("nan")


def one_run(d, r):
    out = {"run": r}
    p = os.path.join(d, f"decode_visible_r{r}.csv")
    if os.path.exists(p):
        out["decode_visible"] = mean([float(x["parallel_ms"]) for x in rows(p)])
        out["visible_payloads"] = len(rows(p))
    p = os.path.join(d, f"decode_hidden_r{r}.csv")
    if os.path.exists(p):
        out["decode_hidden"] = mean([float(x["quad_dec_parallel_ms"]) for x in rows(p)])
        out["hidden_frames"] = len(rows(p))
    rp = os.path.join(d, f"replay_r{r}")
    if os.path.exists(os.path.join(rp, "build.csv")):
        b = rows(os.path.join(rp, "build.csv"))
        out["server_frames"] = len(b)
        out["reference_frames"] = sum(x["frame_type"] == "reference" for x in b)
        out["rebuild"] = mean([float(x["mesh_gpu_ms"]) for x in b])
        out["rebuild_median"] = st.median([float(x["mesh_gpu_ms"]) for x in b])
        out["rebuild_visible"] = mean([float(x["layer_0_mesh_gpu_ms"]) for x in b])
        out["rebuild_hidden"] = mean([sum(float(x[f"layer_{l}_mesh_gpu_ms"]) for l in (1, 2, 3)) for x in b])
        out["rebuild_wide"] = mean([float(x["layer_4_mesh_gpu_ms"]) for x in b])
        out["decode_in_tool"] = mean([float(x["decompress_ms"]) for x in b])
        out["transfer"] = mean([float(x["transfer_ms"]) for x in b])
    if os.path.exists(os.path.join(rp, "draw.csv")):
        per = {}
        tris = []
        for x in rows(os.path.join(rp, "draw.csv")):
            per.setdefault(int(x["recorded_frame_id"]), []).append(float(x["draw_gpu_ms"]))
            tris.append(float(x["triangles_drawn"]))
        out["client_frames"] = len(per)
        out["draw"] = mean([st.median(v) for v in per.values()])
        out["draw_frame_651"] = st.median(per[651]) if 651 in per else float("nan")
        out["triangles_drawn"] = mean(tris)
    if os.path.exists(os.path.join(rp, "pose_check.csv")):
        out["pose_max_diff"] = max(float(x["max_abs_view_diff_recv_pose_vs_camera_bin"])
                                   for x in rows(os.path.join(rp, "pose_check.csv")))
    return out


def main():
    root = sys.argv[1]
    gate = sys.argv[sys.argv.index("--gate") + 1] if "--gate" in sys.argv else None
    keys = ["decode_visible", "decode_hidden", "rebuild", "rebuild_median", "rebuild_visible", "rebuild_hidden",
            "rebuild_wide", "decode_in_tool", "transfer", "draw", "draw_frame_651", "triangles_drawn"]
    run_rows, scene_rows, checks = [], [], []
    for s in SCENES:
        d = os.path.join(root, s)
        if not os.path.isdir(d):
            continue
        runs = sorted({int(n.split("_r")[-1].split(".")[0]) for n in os.listdir(d) if "_r" in n and n.split("_r")[-1].split(".")[0].isdigit()})
        got = [one_run(d, r) for r in runs]
        got = [g for g in got if len(g) > 1]
        if not got:
            continue
        for g in got:
            run_rows.append({"scene": s, **g})
            ok_frames = g.get("server_frames") == 66 and g.get("reference_frames") == 14
            ok_pose = g.get("pose_max_diff", 1.0) <= 1e-4
            ok_tris = abs(g.get("triangles_drawn", 0.0) / DESKTOP_TRIS[s] - 1.0) <= 1e-3
            checks.append({"scene": s, "run": g["run"], "frames_66_with_14_reference": ok_frames,
                           "pose_diff_le_1e-4": ok_pose, "pose_max_diff": g.get("pose_max_diff", float("nan")),
                           "triangles_match_desktop": ok_tris, "triangles_drawn": g.get("triangles_drawn", float("nan"))})
        m = {"scene": s, "runs": len(got)}
        for k in keys:
            v = [g[k] for g in got if k in g]
            m[k] = mean(v)
            if k in ("rebuild", "decode_visible", "decode_hidden", "draw") and len(v) > 1:
                m[k + "_spread_pct"] = 100.0 * (max(v) - min(v)) / mean(v)
        m["decode_all_layers"] = m["decode_visible"] + m["decode_hidden"]
        scene_rows.append(m)

    def write(name, data):
        if not data:
            return
        cols = []
        for r in data:
            for k in r:
                if k not in cols:
                    cols.append(k)
        with open(os.path.join(root, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(data)

    write("results_runs.csv", run_rows)
    write("results.csv", scene_rows)
    write("checks.csv", checks)

    f1 = lambda x: "n/a" if x != x else f"{x:.1f}"
    f2 = lambda x: "n/a" if x != x else f"{x:.2f}"
    lines = ["# QUASAR client stages on this machine, server frames 626-691 of each scene (ms)", "",
             "| Scene | Runs | Decode visible | Decode hidden + wide | Decode all layers | Rebuild | visible / 3 hidden / wide "
             "| Transfer | Draw | Draw, frame 651 | Triangles drawn | Desktop rebuild / draw |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in scene_rows:
        lines.append(f"| {m['scene']} | {m['runs']} | {f2(m['decode_visible'])} | {f2(m['decode_hidden'])} | "
                     f"{f1(m['decode_all_layers'])} | {f1(m['rebuild'])} | {f1(m['rebuild_visible'])} / "
                     f"{f1(m['rebuild_hidden'])} / {f1(m['rebuild_wide'])} | {f1(m['transfer'])} | {f2(m['draw'])} | "
                     f"{f2(m['draw_frame_651'])} | {m['triangles_drawn']:,.0f} | "
                     f"{DESKTOP[m['scene']][0]} / {DESKTOP[m['scene']][1]} |")
    if len(scene_rows) > 1:
        for label, sel in (("Mean of all scenes run", scene_rows),
                           ("Mean without San Miguel", [m for m in scene_rows if m["scene"] != "san_miguel"])):
            lines.append(f"| {label} ({len(sel)}) | | {f2(mean([m['decode_visible'] for m in sel]))} | "
                         f"{f2(mean([m['decode_hidden'] for m in sel]))} | {f1(mean([m['decode_all_layers'] for m in sel]))} | "
                         f"{f1(mean([m['rebuild'] for m in sel]))} | | {f1(mean([m['transfer'] for m in sel]))} | "
                         f"{f2(mean([m['draw'] for m in sel]))} | | | |")
    bad = [c for c in checks if not (c["frames_66_with_14_reference"] and c["pose_diff_le_1e-4"] and c["triangles_match_desktop"])]
    spread = [(m["scene"], k, m[k]) for m in scene_rows for k in m
              if k.endswith("_spread_pct") and m[k] > (5.0 if k.startswith("rebuild") else 15.0)]
    lines += ["", f"Checks: {len(checks) - len(bad)} of {len(checks)} runs pass (66 server frames with 14 reference "
              "frames, remote pose difference <= 1e-4, drawn triangles equal to the desktop's replay)."]
    for c in bad:
        lines.append(f"- FAILED {c['scene']} run {c['run']}: {c}")
    for s, k, v in spread:
        lines.append(f"- Note: the runs of {s} differ by {v:.1f}% in {k[:-11]}.")
    rc = 0
    if gate:
        m = next((m for m in scene_rows if m["scene"] == gate), None)
        if m is None:
            lines.append(f"Gate: no runs of {gate}.")
            rc = 4
        else:
            lines += ["", f"Gate, {gate} against the values of 2026-12-12 (tolerance {GATE_TOLERANCE:.0%}):"]
            for k, ref in JETSON_20261212.items():
                dev = m[k] / ref - 1.0
                ok = abs(dev) <= GATE_TOLERANCE
                rc = rc if ok else 4
                lines.append(f"- {k}: {m[k]:.2f} ms against {ref} ms ({dev:+.1%}) {'ok' if ok else 'OUTSIDE'}")
    if bad:
        rc = rc or 5
    open(os.path.join(root, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(rc)


if __name__ == "__main__":
    main()
