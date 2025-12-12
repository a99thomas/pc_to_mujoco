#!/usr/bin/env python3
"""
combine_info_and_make_joints.py

Scan a scene tree for info.json files, combine them into one JSON, and optionally
produce a MuJoCo joints CSV (child→parent). Automatically converts:
  - revolute → hinge
  - prismatic → slide

Supports:
  --parent-obj <path_or_stem>   : Force same parent for all joints
  --child-suffix <suffix>       : Append suffix to child names in CSV (e.g. '_smoothed')
  --apply-child-suffix-to-json  : Apply suffix in combined JSON too
"""

from pathlib import Path
import argparse, json, sys, numpy as np

def load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception as e:
        print(f"Failed to read JSON {path}: {e}")
        return None

def norm(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n == 0:
        return v.tolist(), 0.0
    return (v / n).tolist(), float(n)

def canonicalize_info(info):
    out = {}
    t = None
    anchor = None
    axis = None

    if not isinstance(info, dict):
        return {"type":"unknown", "anchor":None, "axis":None, "raw": info}

    if 'start_3d' in info and 'end_3d' in info:
        t = 'revolute'
        try:
            p0 = np.asarray(info['start_3d'], dtype=float)
            p1 = np.asarray(info['end_3d'], dtype=float)
            mid = 0.5 * (p0 + p1)
            axis_norm, _ = norm(p1 - p0)
            anchor = mid.tolist()
            axis = axis_norm
        except Exception:
            pass

    elif 'origin_3d' in info and 'orientation' in info:
        t = 'prismatic'
        try:
            p0 = np.asarray(info['origin_3d'], dtype=float)
            dirv = np.asarray(info['orientation'], dtype=float)
            dir_norm, _ = norm(dirv)
            anchor = p0.tolist()
            axis = dir_norm
        except Exception:
            pass

    elif 'hinge' in info and isinstance(info['hinge'], dict):
        h = info['hinge']
        if 'start_point' in h and 'end_point' in h:
            t = 'revolute'
            try:
                p0 = np.asarray(h['start_point'], dtype=float)
                p1 = np.asarray(h['end_point'], dtype=float)
                mid = 0.5 * (p0 + p1)
                axis_norm, _ = norm(p1 - p0)
                anchor = mid.tolist()
                axis = axis_norm
            except Exception:
                pass

    elif 'axis' in info:
        t = info.get('type', 'unknown')
        try:
            a = np.asarray(info['axis'], dtype=float)
            an, _ = norm(a)
            axis = an
            if 'anchor' in info:
                anchor = [float(x) for x in info['anchor']]
        except Exception:
            pass

    else:
        t = info.get('type', 'unknown')
        if 'anchor' in info:
            try:
                anchor = [float(x) for x in info['anchor']]
            except Exception:
                pass
        if 'direction' in info:
            try:
                axis, _ = norm(np.asarray(info['direction'], dtype=float))
            except Exception:
                pass

    return {"type": t or "unknown", "anchor": anchor, "axis": axis, "raw": info}

def find_all_info(scene_root: Path):
    return sorted(scene_root.rglob("info.json"))

def derive_id_from_path(info_path: Path, scene_root: Path):
    rel = info_path.relative_to(scene_root)
    parts = rel.parts[:-1]
    if len(parts) >= 2:
        id_parts = parts[-2:]
    else:
        id_parts = parts
    safe = [p.replace(" ", "_") for p in id_parts]
    return "_".join(safe) or info_path.parent.name

def centroid_from_anchor_or_bbox(item):
    c = item.get('canonical', {}).get('anchor')
    if c is not None: return np.asarray(c, dtype=float)
    raw = item.get('raw', {})
    for k in ('center','centroid','origin','point'):
        if k in raw:
            try: return np.asarray(raw[k], dtype=float)
            except: pass
    return np.zeros(3)

def make_joint_csv_entries(combined_list, distance_threshold=None,
                           force_parent_world=False, forced_parent_stem=None,
                           child_suffix=""):
    n = len(combined_list)
    cents = np.vstack([centroid_from_anchor_or_bbox(it) for it in combined_list])

    rows = []
    for i, item in enumerate(combined_list):
        raw_type = item['canonical'].get('type', 'unknown')
        # 🔧 convert to MuJoCo joint type
        if raw_type.lower().startswith("rev"):
            t = "hinge"
        elif raw_type.lower().startswith("pri"):
            t = "slide"
        else:
            t = raw_type or "hinge"

        anchor = item['canonical'].get('anchor')
        axis = item['canonical'].get('axis')
        child_id = item['id']

        # Parent choice
        if force_parent_world or n <= 1:
            parent_id = ''
        elif forced_parent_stem:
            parent_id = forced_parent_stem
        else:
            diffs = cents - cents[i]
            dists = np.linalg.norm(diffs, axis=1)
            dists[i] = np.inf
            j = int(np.argmin(dists))
            dmin = float(dists[j])
            parent_id = combined_list[j]['id']
            if distance_threshold and dmin > distance_threshold:
                parent_id = ''

        # Child suffix
        nearest1 = f"{child_id}{child_suffix}" if child_suffix else child_id
        anchor_txt = "" if anchor is None else " ".join(f"{x:.6g}" for x in anchor)
        axis_txt = "" if axis is None else " ".join(f"{x:.6g}" for x in axis)

        rows.append({
            "nearest1": nearest1,
            "nearest2": parent_id,
            "type": t,
            "axis": axis_txt,
            "anchor": anchor_txt,
            "actuate": "false"
        })
    return rows

def main():
    p = argparse.ArgumentParser(description="Combine info.json files and optionally create joints CSV.")
    p.add_argument("scene_root")
    p.add_argument("--out", default="combined_info.json")
    p.add_argument("--make-csv", action="store_true")
    p.add_argument("--joints-csv", default="hinge_matches.csv")
    p.add_argument("--distance-threshold", type=float, default=None)
    p.add_argument("--force-parent-world", action="store_true")
    p.add_argument("--parent-obj", type=str, default=None)
    p.add_argument("--child-suffix", type=str, default="")
    p.add_argument("--apply-child-suffix-to-json", action="store_true")
    p.add_argument("--pretty", action="store_true")
    args = p.parse_args()

    scene_root = Path(args.scene_root)
    infos = find_all_info(scene_root)
    if not infos:
        print("No info.json found in", scene_root)
        return 1

    combined = []
    for pth in infos:
        raw = load_json(pth)
        cid = derive_id_from_path(pth, scene_root)
        canonical = canonicalize_info(raw)
        combined.append({"id": cid, "info_path": str(pth), "canonical": canonical, "raw": raw})

    if args.apply_child_suffix_to_json and args.child_suffix:
        for e in combined:
            e["id"] += args.child_suffix

    out = Path(args.out)
    out.write_text(json.dumps(combined, indent=2 if args.pretty else None))
    print(f"Wrote {len(combined)} entries → {out}")

    forced_parent_stem = None
    if args.parent_obj:
        forced_parent_stem = Path(args.parent_obj).stem
        print(f"Forcing parent: {forced_parent_stem}")

    if args.make_csv:
        rows = make_joint_csv_entries(combined,
            distance_threshold=args.distance_threshold,
            force_parent_world=args.force_parent_world,
            forced_parent_stem=forced_parent_stem,
            child_suffix=args.child_suffix)
        import csv
        with open(args.joints_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["nearest1","nearest2","type","axis","anchor","actuate"])
            w.writeheader(); w.writerows(rows)
        print(f"Wrote CSV {args.joints_csv} ({len(rows)} rows)")

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Interrupted.")
