#!/usr/bin/env python3
"""
fast_simplify.py (fixed)

Uses mesh.simplify_vertex_clustering (fast C++) instead of a pointcloud voxel method.
Binary-searches a voxel_size to reach an approximate target vertex count,
then optionally does quadric decimation for quality.

Usage examples:
  python3 fast_simplify.py input.ply output.obj --reduction 60
  python3 fast_simplify.py input.ply output.obj --target_mb 50 --fast_only
"""

import argparse
from pathlib import Path
import sys
import open3d as o3d
import numpy as np


def load_mesh(path: Path):
    mesh = o3d.io.read_triangle_mesh(str(path))
    if mesh.is_empty():
        raise RuntimeError("Empty or invalid mesh.")
    return mesh


def write_mesh(mesh: o3d.geometry.TriangleMesh, out_path: Path, as_obj=True):
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    # OBJ is text-based; write_ascii=False still creates smaller output where supported.
    o3d.io.write_triangle_mesh(str(out_path), mesh, write_ascii=False)


def vertex_clustering_by_ratio(mesh, ratio, max_iters=25):
    """
    Fast vertex clustering on a TriangleMesh.
    Binary-search voxel_size to reduce vertex count to ~ratio * original_vertices.
    Returns the clustered mesh.
    """
    if ratio >= 1.0:
        return mesh

    verts = np.asarray(mesh.vertices)
    n_verts = len(verts)
    if n_verts == 0:
        return mesh

    target_vertices = max(100, int(n_verts * ratio))

    # bounding box diag
    bbox = verts.max(axis=0) - verts.min(axis=0)
    diag = np.linalg.norm(bbox)
    if diag == 0:
        return mesh

    low = 0.0
    high = diag * 0.5  # coarse upper bound
    best_mesh = mesh
    best_diff = abs(n_verts - target_vertices)

    for i in range(max_iters):
        mid = (low + high) / 2.0
        if mid <= 0:
            mid = high / 2.0
        try:
            clustered = mesh.simplify_vertex_clustering(
                voxel_size=mid,
                contraction=o3d.geometry.SimplificationContraction.Average
            )
        except Exception as e:
            # if clustering fails for this size (rare), expand search
            low = mid
            continue

        nv = len(clustered.vertices)
        diff = abs(nv - target_vertices)

        if diff < best_diff:
            best_mesh = clustered
            best_diff = diff

        # adjust binary search: want nv close to target_vertices
        if nv > target_vertices:
            # clustering too coarse (keeps too many vertices) -> increase voxel to merge more -> move low up
            low = mid
        else:
            # too few vertices -> decrease voxel -> move high down
            high = mid

        # exit early if close enough
        if best_diff <= max(1, int(0.01 * target_vertices)):
            break

    return best_mesh


def simplify_quadric(mesh, target_triangles):
    if target_triangles >= len(mesh.triangles):
        return mesh
    try:
        simplified = mesh.simplify_quadric_decimation(target_number_of_triangles=int(target_triangles))
    except Exception as e:
        print("Quadric decimation failed:", e, file=sys.stderr)
        return mesh
    return simplified


def estimate_triangles_for_filesize(input_path: Path, target_mb):
    current_bytes = input_path.stat().st_size
    target_bytes = max(1, int(target_mb * 1024 * 1024))
    ratio = target_bytes / float(current_bytes)
    return ratio


def parse_args():
    p = argparse.ArgumentParser(description="Fast mesh simplifier using vertex clustering + optional quadric decimation.")
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--reduction", type=float, help="Keep this percent of triangles (e.g. 20 = keep 20%%).")
    grp.add_argument("--target_mb", type=float, help="Approx target output file size in MB (heuristic).")
    p.add_argument("--fast_only", action="store_true", help="Only do vertex clustering (fast).")
    p.add_argument("--smoothing_iters", type=int, default=0, help="Optional Taubin smoothing iterations before simplify.")
    p.add_argument("--max_cluster_iters", type=int, default=25, help="Binary search iterations for voxel size.")
    return p.parse_args()


def main():
    args = parse_args()
    mesh = load_mesh(args.input)
    print(f"Loaded mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")

    # optional smoothing
    if args.smoothing_iters > 0:
        print(f"Applying {args.smoothing_iters} Taubin smoothing iterations (optional)...")
        mesh = mesh.filter_smooth_taubin(number_of_iterations=args.smoothing_iters)

    if args.reduction is not None:
        keep_fraction = float(args.reduction) / 100.0
    else:
        ratio = estimate_triangles_for_filesize(args.input, args.target_mb)
        keep_fraction = max(0.01, min(0.99, ratio))

    print(f"Target keep fraction ~= {keep_fraction:.6f}")

    # 1) fast vertex clustering to quickly reduce geometry
    voxel_stage_fraction = min(0.9, max(0.02, np.sqrt(keep_fraction)))
    print(f"Using vertex clustering to ~{voxel_stage_fraction*100:.2f}% of vertices (fast stage)")
    reduced = vertex_clustering_by_ratio(mesh, voxel_stage_fraction, max_iters=args.max_cluster_iters)
    print(f"After clustering: {len(reduced.vertices)} vertices, {len(reduced.triangles)} triangles")

    if args.fast_only:
        write_mesh(reduced, args.output)
        print("Wrote fast-only reduced mesh.")
        return

    # 2) final quadric decimation to reach the requested target triangle count (operates on reduced mesh)
    target_triangles = int(len(mesh.triangles) * keep_fraction)
    print(f"Final target triangles (approx): {target_triangles}")
    final = simplify_quadric(reduced, target_triangles)
    print(f"After quadric decimation: {len(final.triangles)} triangles, {len(final.vertices)} vertices")

    write_mesh(final, args.output)
    print("Wrote final simplified mesh to:", args.output)


if __name__ == "__main__":
    main()
