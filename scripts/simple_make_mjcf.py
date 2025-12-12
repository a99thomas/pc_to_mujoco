#!/usr/bin/env python3
"""
Simplified tool:
 - collect .obj meshes from a directory (copies to fixed_meshes/)
 - read hinge matches from JSON or CSV
 - pick two nearest meshes per hinge, assign parent = larger-AABB mesh
 - create MJCF with nested bodies and hinge joints, optional actuators
"""
from pathlib import Path
import argparse, sys, json, csv, math, shutil
from collections import defaultdict

# optional deps
try:
    import numpy as np
except Exception:
    np = None
try:
    from scipy.spatial import cKDTree
    SCIPY_OK = True
except Exception:
    cKDTree = None
    SCIPY_OK = False

# ---- simple helpers ----
def find_obj_files(mesh_dir):
    p = Path(mesh_dir)
    if not p.exists():
        raise FileNotFoundError(f"mesh_dir not found: {mesh_dir}")
    return sorted([f for f in p.glob("*.obj") if f.is_file()])

def mesh_vertices_from_obj(path, max_vertices=200000):
    """Return Nx3 numpy array or None."""
    verts = []
    try:
        with open(path, "r", errors="ignore") as f:
            for line in f:
                if line.startswith("v "):
                    parts = line.strip().split()
                    if len(parts) >= 4:
                        try:
                            x = float(parts[1]); y = float(parts[2]); z = float(parts[3])
                        except Exception:
                            continue
                        verts.append((x,y,z))
        if not verts:
            return None
        if np is None:
            # fallback: return list
            return verts
        arr = np.array(verts, dtype=float)
        if arr.shape[0] > max_vertices:
            idx = np.linspace(0, arr.shape[0]-1, max_vertices).astype(int)
            arr = arr[idx]
        return arr
    except Exception:
        return None

def aabb_of_vertices(verts):
    """verts: numpy array Nx3 or list -> returns (min3, max3)"""
    if verts is None:
        return None, None
    if np is not None and isinstance(verts, np.ndarray):
        amin = verts.min(axis=0)
        amax = verts.max(axis=0)
        return tuple(map(float, amin)), tuple(map(float, amax))
    else:
        xs = [v[0] for v in verts]; ys = [v[1] for v in verts]; zs = [v[2] for v in verts]
        amin = (min(xs), min(ys), min(zs)); amax = (max(xs), max(ys), max(zs))
        return amin, amax

def aabb_volume(a_min, a_max):
    if a_min is None or a_max is None:
        return 0.0
    sx = max(0.0, a_max[0]-a_min[0]); sy = max(0.0, a_max[1]-a_min[1]); sz = max(0.0, a_max[2]-a_min[2])
    return float(sx*sy*sz)

def build_mesh_kdtrees(mesh_paths, max_vertices_sample=200000):
    """Return kdtrees dict (Path->cKDTree or None), centroids dict (Path->np.array or None), and aabb dict."""
    kd = {}
    centroids = {}
    aabbs = {}
    for p in mesh_paths:
        verts = mesh_vertices_from_obj(p, max_vertices=max_vertices_sample)
        if verts is None:
            kd[p] = None
            centroids[p] = None
            aabbs[p] = (None, None)
            continue
        if np is not None and isinstance(verts, np.ndarray):
            centroids[p] = verts.mean(axis=0)
            amin, amax = aabb_of_vertices(verts)
            aabbs[p] = (amin, amax)
            if SCIPY_OK:
                try:
                    kd[p] = cKDTree(verts)
                except Exception:
                    kd[p] = None
        else:
            # verts is a list
            arr = None
            try:
                import numpy as _np
                arr = _np.array(verts, dtype=float)
                centroids[p] = arr.mean(axis=0)
                amin, amax = aabb_of_vertices(arr)
                aabbs[p] = (amin, amax)
                if SCIPY_OK:
                    try:
                        kd[p] = cKDTree(arr)
                    except Exception:
                        kd[p] = None
            except Exception:
                centroids[p] = None
                aabbs[p] = (None, None)
                kd[p] = None
    return kd, centroids, aabbs

def two_nearest_for_point(pt, kdtrees, centroids):
    """Return up to 2 tuples (path, dist)."""
    best = []
    if SCIPY_OK and kdtrees:
        for p, kd in kdtrees.items():
            if kd is None: continue
            try:
                d, _ = kd.query(pt, k=1)
                best.append((p, float(d)))
            except Exception:
                continue
        best.sort(key=lambda x: x[1])
        return best[:2]
    # centroid fallback
    for p, c in centroids.items():
        if c is None: continue
        dx = pt[0]-float(c[0]); dy = pt[1]-float(c[1]); dz = pt[2]-float(c[2])
        d = math.sqrt(dx*dx + dy*dy + dz*dz)
        best.append((p, d))
    best.sort(key=lambda x: x[1])
    return best[:2]

# ---- hinge readers ----
def read_hinge_json_centers(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)
    centers = []
    if isinstance(data, dict) and "frames" in data:
        for frame in data["frames"]:
            fi = frame.get("frame_index", None)
            for h in frame.get("hinges", []):
                center = h.get("center_3d", None)
                if center:
                    centers.append({"frame_index": fi, "hinge_id": h.get("hinge", None), "center": tuple(center)})
    else:
        # recursive search
        def find_centers(obj):
            if isinstance(obj, dict):
                for k,v in obj.items():
                    if k == "center_3d" and isinstance(v, (list,tuple)) and len(v)>=3:
                        centers.append({"frame_index": None, "hinge_id": None, "center": tuple(v[:3])})
                    else:
                        find_centers(v)
            elif isinstance(obj, list):
                for it in obj:
                    find_centers(it)
        find_centers(data)
    return centers

def read_hinge_matches_csv(csv_path):
    rows = []
    with open(csv_path, newline='') as cf:
        reader = csv.DictReader(cf)
        for r in reader:
            clean = {k.strip(): (v.strip() if isinstance(v, str) else v) for k,v in r.items()}
            rows.append(clean)
    # convert rows to uniform hinge-center records
    centers = []
    for r in rows:
        # try center_x/y/z
        if "center_x" in r and "center_y" in r and "center_z" in r:
            try:
                cx = float(r["center_x"]); cy = float(r["center_y"]); cz = float(r["center_z"])
                centers.append({"row": r, "center": (cx,cy,cz)})
                continue
            except Exception:
                pass
        # try single center field
        cfv = r.get("center") or r.get("center_3d") or ""
        if cfv:
            s = str(cfv).strip().lstrip("(").rstrip(")")
            parts = [p.strip() for p in (s.split(",") if "," in s else s.split()) if p.strip()]
            if len(parts) >= 3:
                try:
                    cx, cy, cz = float(parts[0]), float(parts[1]), float(parts[2])
                    centers.append({"row": r, "center": (cx,cy,cz)})
                    continue
                except Exception:
                    pass
        # else skip
    return centers

def match_csv_mesh_to_paths(name, mesh_paths):
    if not name:
        return None
    sname = str(name)
    # 1 exact path
    for p in mesh_paths:
        try:
            if str(p) == sname or str(p.resolve()) == sname:
                return p
        except Exception:
            pass
    # 2 filename
    for p in mesh_paths:
        if p.name == sname:
            return p
    # 3 stem
    for p in mesh_paths:
        if p.stem == Path(sname).stem:
            return p
    # 4 substring
    for p in mesh_paths:
        if sname in str(p) or str(p) in sname:
            return p
    return None

def build_hinge_map_from_records(mesh_paths, records, kdtrees, centroids, aabbs):
    """Records: list of {'center':(x,y,z), 'row': optional dict}. Return parent_map, pair_hinges, diagnostics."""
    parent_map = {}
    pair_hinges = defaultdict(list)
    diag = []
    for rec in records:
        pt = rec["center"]
        # if row exists and has nearest1/nearest2 we can use them directly
        row = rec.get("row")
        if row and ("nearest1" in row or "nearest2" in row):
            n1 = row.get("nearest1",""); n2 = row.get("nearest2","")
            child = match_csv_mesh_to_paths(n1, mesh_paths)
            parent = match_csv_mesh_to_paths(n2, mesh_paths)
            if child is None or parent is None:
                diag.append(f"CSV row failed to resolve meshes n1='{n1}' n2='{n2}'")
                # fallback to nearest search below
            else:
                # respect CSV mapping but still ensure parent is larger; swap if not
                amin, amax = aabbs.get(child,(None,None))
                bmin, bmax = aabbs.get(parent,(None,None))
                va = aabb_volume(amin, amax); vb = aabb_volume(bmin,bmax)
                if va > vb:
                    # CSV said parent is smaller -> swap so parent is larger
                    child, parent = parent, child
                parent_map[child] = parent
                pair_hinges[(child, parent)].append(tuple(pt))
                continue
        # else compute two nearest
        nearest = two_nearest_for_point(pt, kdtrees, centroids)
        if not nearest or len(nearest) == 0:
            diag.append(f"No nearest meshes for hinge at {pt}")
            continue
        if len(nearest) == 1:
            diag.append(f"Only one nearest mesh for hinge at {pt}; skipping")
            continue
        a, da = nearest[0]; b, db = nearest[1]
        # compute volumes and pick parent = larger volume
        va = aabb_volume(*aabbs.get(a,(None,None)))
        vb = aabb_volume(*aabbs.get(b,(None,None)))
        if va >= vb:
            parent = a; child = b; dp = da; dc = db
        else:
            parent = b; child = a; dp = db; dc = da
        # record
        if child in parent_map and parent_map[child] != parent:
            diag.append(f"Conflict: {child.name} already mapped to {parent_map[child].name}; ignoring new parent {parent.name}")
            pair_hinges[(child, parent_map[child])].append(tuple(pt))
        else:
            parent_map[child] = parent
            pair_hinges[(child, parent)].append(tuple(pt))
    return parent_map, pair_hinges, diag

# ---- MJCF generation (minimal) ----
def generate_mjcf(mesh_files, out_xml_path, parent_map=None, pair_hinges=None,
                  dynamic=False, actuate=False, actuator_gear=1.0, actuator_ctrlrange=(-1.0,1.0),
                  fix_parent_joint=False, add_floor=False):
    out_xml_path = Path(out_xml_path)
    mesh_name_map = {}
    type_counts = defaultdict(int)
    for mesh in mesh_files:
        stem = mesh.stem
        typ = re_safe(stem)
        cnt = type_counts[typ]; type_counts[typ]+=1
        mesh_name_map[mesh] = f"{typ}_{cnt:02d}"

    # assets
    xml = ['<mujoco model="scene">', '<asset>']
    for mesh in mesh_files:
        name = mesh_name_map[mesh]
        xml.append(f'  <mesh name="{name}" file="{mesh.as_posix()}"/>')
    if add_floor:
        xml.append('  <texture name="grid" type="2d" builtin="checker" rgb1="0.9 0.9 0.9" rgb2="0.7 0.7 0.7"/>')
        xml.append('  <material name="gridplane" texture="grid" texrepeat="5 5"/>')
    xml.append('</asset>')
    xml.append('<worldbody>')

    # build children_of mapping
    children_of = defaultdict(list)
    if parent_map:
        for child, parent in parent_map.items():
            children_of[parent].append(child)
    children_all = set(parent_map.keys()) if parent_map else set()
    top_level = [m for m in mesh_files if m not in children_all]

    created_joints = []

    def emit_body(mesh, indent="  "):
        name = mesh_name_map[mesh]
        xml.append(f'{indent}<body name="{name}_body" pos="0 0 0">')
        # if this mesh is a parent and fix_parent_joint -> weld, else free if dynamic
        is_parent = mesh in children_of
        # if is_parent and fix_parent_joint:
            # xml.append(f'{indent}  <joint type="weld" name="{name}_weld" pos="0 0 0"/>')
        if dynamic:
            xml.append(f'{indent}  <joint type="free" name="{name}_free"/>')
        xml.append(f'{indent}  <geom type="mesh" name="{name}_geom" mesh="{name}"/>')
        # add hinge joints for children
        if mesh in children_of:
            for child in children_of[mesh]:
                centers = pair_hinges.get((child, mesh), [])
                for i, c in enumerate(centers):
                    jn = f'{mesh_name_map[child]}_to_{mesh_name_map[mesh]}_hinge{i}'
                    x,y,z = c
                    # axis default z
                    xml.append(f'{indent}  <joint name="{jn}" type="hinge" pos="{x:.6f} {y:.6f} {z:.6f}" axis="0 0 1"/>')
                    created_joints.append(jn)
                # recurse child body
                emit_body(child, indent=indent+"  ")
        xml.append(f'{indent}</body>')

    for t in top_level:
        emit_body(t, indent="  ")

    # optional floor
    if add_floor:
        xml.append('  <geom name="ground" type="plane" pos="0 0 0" size="5 5 0.1" material="gridplane"/>')

    xml.append('</worldbody>')

    # actuators
    if actuate and created_joints:
        xml.append('<actuator>')
        mincr, maxcr = float(actuator_ctrlrange[0]), float(actuator_ctrlrange[1])
        for jn in created_joints:
            xml.append(f'  <motor joint="{jn}" gear="{float(actuator_gear):.6g}" ctrlrange="{mincr:.6g} {maxcr:.6g}"/>')
        xml.append('</actuator>')

    xml.append('</mujoco>')
    out_xml_path.write_text("\n".join(xml))
    print(f"Wrote MJCF to {out_xml_path} with {len(mesh_files)} assets, {len(created_joints)} hinge joints.")
    return out_xml_path

# tiny helper
def re_safe(stem):
    return ''.join(c if c.isalnum() or c=='_' else '_' for c in stem)[:80]

# ---- main ----
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mesh-dir", "-m", required=True)
    p.add_argument("--out", "-o", default="scene.xml")
    p.add_argument("--hinge-json", default=None, help="Path to hinge.json or hinge_matches.csv")
    p.add_argument("--max-vertices-sample", type=int, default=200000)
    p.add_argument("--dynamic", action="store_true")
    p.add_argument("--actuate", action="store_true")
    p.add_argument("--actuator-gear", type=float, default=1.0)
    p.add_argument("--actuator-ctrlrange", type=float, nargs=2, default=(-1.0,1.0))
    p.add_argument("--fix-parent-joint", action="store_true")
    p.add_argument("--floor", action="store_true")
    args = p.parse_args()

    mesh_dir = Path(args.mesh_dir).expanduser()
    if not mesh_dir.exists():
        print("mesh dir not found:", mesh_dir); return 2

    files = find_obj_files(mesh_dir)
    if not files:
        print("no .obj files in", mesh_dir); return 1

    # copy to fixed_meshes for uniformity
    fixed_dir = mesh_dir / "fixed_meshes"
    fixed_dir.mkdir(parents=True, exist_ok=True)
    fixed_files = []
    for f in files:
        outp = fixed_dir / f.name
        if not outp.exists():
            shutil.copy2(f, outp)
        fixed_files.append(outp)

    # build kdtrees/centroids/aabbs
    kdtrees, centroids, aabbs = build_mesh_kdtrees(fixed_files, max_vertices_sample=args.max_vertices_sample)

    # load hinge records (either csv or json)
    records = []
    if args.hinge_json:
        hp = Path(args.hinge_json)
        if hp.suffix.lower() == ".csv":
            records = read_hinge_matches_csv(hp)
        else:
            hj = read_hinge_json_centers(hp)
            # convert to record format (no 'row')
            records = [{"center": r["center"], "row": None} for r in hj]
    else:
        print("No hinge input provided; generating scene without hinges.")
        records = []

    # unify records: if read_hinge_matches_csv returns list of dicts with 'row' and 'center'
    # the reader already does that; if not, ensure format:
    recs = []
    for r in records:
        if isinstance(r, dict) and "center" in r:
            recs.append(r)
        else:
            # if raw dict from json reader, convert
            try:
                recs.append({"center": tuple(r)})
            except Exception:
                pass

    parent_map, pair_hinges, diag = build_hinge_map_from_records(fixed_files, recs, kdtrees, centroids, aabbs)
    print(f"Hinge mapping diagnostics: {len(diag)} messages.")
    for d in diag[:20]:
        print(" ", d)

    out_xml = Path(args.out)
    generate_mjcf(
        fixed_files, out_xml,
        parent_map=parent_map,
        pair_hinges=pair_hinges,
        dynamic=args.dynamic,
        actuate=args.actuate,
        actuator_gear=args.actuator_gear,
        actuator_ctrlrange=args.actuator_ctrlrange,
        fix_parent_joint=args.fix_parent_joint,
        add_floor=args.floor
    )
    return 0

if __name__ == "__main__":
    sys.exit(main())
