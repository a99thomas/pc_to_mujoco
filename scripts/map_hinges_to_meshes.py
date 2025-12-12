#!/usr/bin/env python3
"""
Map hinge centers to pairs of meshes they are likely BETWEEN.

Output CSV includes:
 - hinge center coords
 - aabb_matches (| separated)
 - pointinmesh_matches (| separated)  -- requires trimesh
 - nearest_two (path1|path2)
 - nearest_two_distances (d1|d2)
 - is_between (boolean heuristic)
 - between_score (float; lower = more confidently between)
"""

import os
import json
import argparse
from glob import glob
from pathlib import Path
import numpy as np
import csv
import traceback

# Optional heavy deps
try:
    import trimesh
except Exception:
    trimesh = None

try:
    from scipy.spatial import cKDTree
except Exception:
    cKDTree = None

def load_hinges(hinge_path):
    with open(hinge_path, 'r') as f:
        data = json.load(f)
    centers = []
    if isinstance(data, dict) and "frames" in data:
        for frame in data["frames"]:
            fi = frame.get("frame_index", None)
            for h in frame.get("hinges", []):
                center = h.get("center_3d", None)
                if center:
                    centers.append({
                        "frame_index": fi,
                        "hinge_id": h.get("hinge", None),
                        "center": tuple(center)
                    })
    else:
        # fallback recursive search
        def find_centers(obj):
            if isinstance(obj, dict):
                for k,v in obj.items():
                    if k == "center_3d" and isinstance(v, (list,tuple)) and len(v) >= 3:
                        centers.append({"frame_index": None, "hinge_id": None, "center": tuple(v[:3])})
                    else:
                        find_centers(v)
            elif isinstance(obj, list):
                for item in obj:
                    find_centers(item)
        find_centers(data)
    return centers

def load_obj_aabb_and_vertices(obj_path, max_vertices_for_kdtree=200000):
    verts = []
    try:
        with open(obj_path, 'r', errors='ignore') as f:
            for line in f:
                if line.startswith('v '):
                    parts = line.strip().split()
                    if len(parts) >= 4:
                        try:
                            x,y,z = float(parts[1]), float(parts[2]), float(parts[3])
                        except:
                            continue
                        verts.append((x,y,z))
        if len(verts) == 0:
            return None, None, None
        verts_arr = np.array(verts, dtype=float)
        aabb_min = verts_arr.min(axis=0)
        aabb_max = verts_arr.max(axis=0)
        if verts_arr.shape[0] > max_vertices_for_kdtree:
            idx = np.linspace(0, verts_arr.shape[0]-1, max_vertices_for_kdtree).astype(int)
            verts_sample = verts_arr[idx]
        else:
            verts_sample = verts_arr
        return tuple(aabb_min), tuple(aabb_max), verts_sample
    except Exception:
        # fallback to trimesh loader if available
        if trimesh:
            try:
                mesh = trimesh.load(obj_path, force='mesh', process=False)
                if mesh is None or mesh.is_empty:
                    return None, None, None
                verts_arr = np.asarray(mesh.vertices)
                aabb_min = verts_arr.min(axis=0)
                aabb_max = verts_arr.max(axis=0)
                if verts_arr.shape[0] > max_vertices_for_kdtree:
                    idx = np.linspace(0, verts_arr.shape[0]-1, max_vertices_for_kdtree).astype(int)
                    verts_sample = verts_arr[idx]
                else:
                    verts_sample = verts_arr
                return tuple(aabb_min), tuple(aabb_max), verts_sample
            except Exception:
                return None, None, None
        else:
            return None, None, None

def point_in_aabb(pt, aabb_min, aabb_max, eps=1e-9):
    x,y,z = pt
    return (aabb_min[0]-eps <= x <= aabb_max[0]+eps) and \
           (aabb_min[1]-eps <= y <= aabb_max[1]+eps) and \
           (aabb_min[2]-eps <= z <= aabb_max[2]+eps)

def build_kdtrees(mesh_vertices_map):
    """Return {path: cKDTree} and combined list for all verts for global KD if needed."""
    if cKDTree is None:
        return {}
    kd = {}
    for p, verts in mesh_vertices_map.items():
        if verts is None or len(verts)==0:
            continue
        try:
            kd[p] = cKDTree(verts)
        except Exception:
            continue
    return kd

def nearest_two_meshes(point, kdtrees):
    """Return sorted list of (path, distance) for two nearest meshes using each mesh's kdtree query."""
    dlist = []
    for p, tree in kdtrees.items():
        try:
            d, _ = tree.query(point, k=1)
            dlist.append((p, float(d)))
        except Exception:
            continue
    if not dlist:
        return []
    dlist.sort(key=lambda x: x[1])
    return dlist[:2]

def point_in_mesh_trimesh(pt, mesh):
    try:
        return bool(mesh.contains([pt])[0])
    except Exception:
        try:
            origins = np.array([pt])
            directions = np.array([[1.0, 0.12345, 0.4321]])
            locations, index_ray, index_tri = mesh.ray.intersects_location(origins, directions)
            count = np.sum(index_ray == 0)
            return (count % 2) == 1
        except Exception:
            return False

def main(args):
    hinge_path = Path(args.hinge_json).expanduser()
    mesh_dir = Path(args.mesh_dir).expanduser()
    out_csv = Path(args.output).expanduser()

    if not hinge_path.exists():
        print(f"ERROR: hinge json not found: {hinge_path}")
        return
    if not mesh_dir.exists():
        print(f"ERROR: mesh directory not found: {mesh_dir}")
        return

    centers = load_hinges(str(hinge_path))
    print(f"Loaded {len(centers)} hinge centers from {hinge_path}")

    obj_files = sorted(glob(str(mesh_dir / "**" / "*.obj"), recursive=True))
    print(f"Found {len(obj_files)} .obj files under {mesh_dir}")

    meshes = {}
    mesh_vertices_map = {}
    trimesh_map = {}

    for p in obj_files:
        try:
            aabb_min, aabb_max, verts = load_obj_aabb_and_vertices(p, max_vertices_for_kdtree=args.max_vertices_sample)
            if aabb_min is None:
                print(f"Warning: couldn't parse vertices for {p}, skipping")
                continue
            meshes[p] = {"aabb_min": aabb_min, "aabb_max": aabb_max}
            mesh_vertices_map[p] = verts
            if args.use_trimesh and trimesh:
                try:
                    m = trimesh.load(p, force='mesh', process=False)
                    if not isinstance(m, trimesh.Trimesh) and hasattr(m, 'geometry'):
                        m = trimesh.util.concatenate(tuple(m.geometry.values()))
                    trimesh_map[p] = m
                except Exception as e:
                    print(f"Warning: trimesh failed to load {p}: {e}")
        except Exception:
            print(f"Failed to read .obj {p}:\n{traceback.format_exc()}")

    kdtrees = build_kdtrees(mesh_vertices_map)

    fieldnames = [
        "frame_index", "hinge_id", "center_x", "center_y", "center_z",
        "aabb_matches", "pointinmesh_matches",
        "nearest1", "dist1", "nearest2", "dist2",
        "is_between", "between_score", "notes"
    ]
    with open(out_csv, 'w', newline='') as csvf:
        writer = csv.DictWriter(csvf, fieldnames=fieldnames)
        writer.writeheader()

        for c in centers:
            pt = c["center"]
            aabb_matches = []
            for p,info in meshes.items():
                if point_in_aabb(pt, info["aabb_min"], info["aabb_max"]):
                    aabb_matches.append(p)

            pointin_matches = []
            if args.use_trimesh:
                if trimesh is None:
                    print("ERROR: requested trimesh tests but trimesh is not installed; skipping those checks.")
                else:
                    for p, m in trimesh_map.items():
                        try:
                            if point_in_mesh_trimesh(pt, m):
                                pointin_matches.append(p)
                        except Exception:
                            continue

            nearest = nearest_two_meshes(pt, kdtrees)
            # ---------- START: CHANGED BEHAVIOR ----------
            # original assigned nearest1 = nearest[0], nearest2 = nearest[1]
            # New rule: pick the LARGER mesh (by AABB volume) as parent.
            # So nearest1 (child) = smaller-volume mesh, nearest2 (parent) = larger-volume mesh.
            nearest1, d1 = (None, None)
            nearest2, d2 = (None, None)
            if len(nearest) == 0:
                nearest1, d1 = (None, None)
                nearest2, d2 = (None, None)
            elif len(nearest) == 1:
                # only one neighbor found: treat that one as child (no parent)
                nearest1, d1 = nearest[0]
                nearest2, d2 = (None, None)
            else:
                # two candidates found: choose parent as larger-volume AABB
                cand_a, da = nearest[0]
                cand_b, db = nearest[1]
                # compute AABB volumes (fallback to zero if missing)
                def aabb_volume(p):
                    try:
                        amin = np.array(meshes[p]["aabb_min"])
                        amax = np.array(meshes[p]["aabb_max"])
                        size = amax - amin
                        # clamp negative in case of degenerate files
                        size = np.maximum(size, 0.0)
                        return float(size[0] * size[1] * size[2])
                    except Exception:
                        return 0.0
                va = aabb_volume(cand_a)
                vb = aabb_volume(cand_b)
                # parent is larger volume
                if va >= vb:
                    parent, d_parent = cand_a, da
                    child, d_child = cand_b, db
                else:
                    parent, d_parent = cand_b, db
                    child, d_child = cand_a, da
                # but keep CSV column semantics: nearest1 = child, nearest2 = parent
                nearest1, d1 = child, float(d_child)
                nearest2, d2 = parent, float(d_parent)
            # ---------- END: CHANGED BEHAVIOR ----------

            # Heuristic "between" score:
            # lower score = more confident the hinge is between the two nearest meshes.
            notes = []
            is_between = False
            between_score = None

            # If it's inside any mesh according to trimesh -> not between those two (but could be boundary)
            if pointin_matches:
                notes.append("inside_mesh")
                is_between = False
                between_score = float('inf')
            else:
                # If AABB overlap contains the point for >=2 meshes -> likely between
                if len(aabb_matches) >= 2:
                    notes.append("aabb_overlap")
                    is_between = True
                    between_score = 0.0
                else:
                    if nearest1 is None and nearest2 is None:
                        notes.append("no_nearest_meshes")
                        is_between = False
                        between_score = float('inf')
                    else:
                        # Use distances and thresholds
                        # default threshold: both distances must be <= between_threshold
                        # ratio threshold ensures they're similar distances (hinge between, not next to one)
                        d1v = float(d1) if d1 is not None else float('inf')
                        d2v = float(d2) if d2 is not None else float('inf')
                        # handle if only one neighbor found
                        if nearest2 is None:
                            notes.append("only_one_neighbor")
                            is_between = False
                            between_score = d1v
                        else:
                            # compute simple score: mean distance * (1 + relative difference)
                            rel_diff = abs(d1v - d2v) / (min(d1v, d2v) + 1e-9)
                            between_score = (d1v + d2v) / 2.0 * (1.0 + rel_diff)
                            # check thresholds
                            if d1v <= args.between_threshold and d2v <= args.between_threshold and rel_diff <= args.between_ratio:
                                is_between = True
                                notes.append("near_two_and_balanced")
                            else:
                                is_between = False
                                # still report if they are both very close, even if ratio slightly larger
                                if (d1v <= args.between_threshold and d2v <= args.between_threshold):
                                    notes.append("near_two_but_unbalanced")
                                else:
                                    notes.append("not_near_two")
            row = {
                "frame_index": c.get("frame_index"),
                "hinge_id": c.get("hinge_id"),
                "center_x": pt[0],
                "center_y": pt[1],
                "center_z": pt[2],
                "aabb_matches": "|".join(aabb_matches) if aabb_matches else "",
                "pointinmesh_matches": "|".join(pointin_matches) if pointin_matches else "",
                "nearest1": nearest1 or "",
                "dist1": d1 if d1 is not None else "",
                "nearest2": nearest2 or "",
                "dist2": d2 if d2 is not None else "",
                "is_between": is_between,
                "between_score": between_score if between_score is not None else "",
                "notes": ";".join(notes)
            }
            writer.writerow(row)

    print(f"Wrote results to {out_csv}")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Map hinge centers to pairs of meshes they lie BETWEEN (heuristic)")
    p.add_argument("--hinge-json", required=True, help="Path to hinge.json")
    p.add_argument("--mesh-dir", required=True, help="Directory containing .obj files (scanned recursively)")
    p.add_argument("--output", default="hinge_between_matches.csv", help="CSV output path")
    p.add_argument("--use-trimesh", action="store_true", help="If set, use trimesh for point-in-mesh checks (more accurate, slower)")
    p.add_argument("--max-vertices-sample", type=int, default=200000, help="Max vertices to sample per mesh for KD trees")
    p.add_argument("--between-threshold", type=float, default=0.05,
                   help="Max distance (in same units as your mesh) for a mesh to be considered 'near' a hinge (default 0.05)")
    p.add_argument("--between-ratio", type=float, default=4.0,
                   help="Max allowed ratio between nearest distances to consider them similar (default 4.0)")
    args = p.parse_args()
    main(args)
