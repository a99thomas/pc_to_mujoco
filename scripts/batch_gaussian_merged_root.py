#!/usr/bin/env python3
"""
batch_gaussian_merged.py

Batch convert PLY point clouds -> gaussian voxel density -> marching cubes -> mesh.
Includes Open3D-based smoothing + quadric decimation as simplify_mesh_o3d().

Usage:
    python3 batch_gaussian_merged.py /path/to/plys /path/to/out --workers 2
    # For scene layout (frame/mask/seg.ply):
    python3 batch_gaussian_merged.py /path/to/scene_root /path/to/out --seg-layout --workers 4
"""
from pathlib import Path
from math import ceil
import numpy as np
import argparse
import time
import json
import traceback
import multiprocessing as mp
import gzip
import shutil

# Optional dependencies (unchanged)...
try:
    from skimage import measure
    SKIMAGE_OK = True
except Exception as e:
    SKIMAGE_OK = False
    print("warning: scikit-image not available (marching cubes required).", e)

try:
    import open3d as o3d
    OPEN3D_OK = True
except Exception:
    OPEN3D_OK = False

# ----------------- Default parameters (unchanged) -----------------
DEFAULT_TARGET_VOXEL_DIM = 250
DEFAULT_BASE_VOXEL_DIM = DEFAULT_TARGET_VOXEL_DIM
DEFAULT_VOXEL_REF_SIZE = 1.0
DEFAULT_ISO_LEVEL = 0.01
DEFAULT_USE_RELATIVE_ISO = True
DEFAULT_SIGMA_OVERRIDE = None
DEFAULT_N_SIGMA = 3.0
DEFAULT_MAX_POINTS = 500000
DEFAULT_SIGMA_K = 8
DEFAULT_SIGMA_CLIP_MIN_FACTOR = 0.5
DEFAULT_SIGMA_CLIP_MAX_FACTOR = 5.0
DEFAULT_NORMALIZE_GAUSSIANS = True
DEFAULT_SIGMA_MULTIPLIER = None  # auto
DEFAULT_DECIMATE_FRACTION = 0.05  # keep 5% of triangles by default
DEFAULT_WRITE_GZIP = False

# ----------------- I/O helpers (unchanged) -----------------
def save_obj(vertices, faces, out_path, vert_normals=None):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    verts = np.asarray(vertices)
    faces = np.asarray(faces, dtype=np.int64)
    norms = np.asarray(vert_normals) if vert_normals is not None else None
    with open(out_path, "w") as f:
        f.write("# OBJ exported (no vertex colors)\n")
        f.write("g mesh\n")
        for v in verts:
            f.write("v {:.6f} {:.6f} {:.6f}\n".format(v[0], v[1], v[2]))
        if norms is not None:
            for n in norms:
                f.write("vn {:.6f} {:.6f} {:.6f}\n".format(n[0], n[1], n[2]))
        if norms is not None:
            for face in faces:
                a, b, c = int(face[0]) + 1, int(face[1]) + 1, int(face[2]) + 1
                f.write("f {0}//{0} {1}//{1} {2}//{2}\n".format(a, b, c))
        else:
            for face in faces:
                a, b, c = int(face[0]) + 1, int(face[1]) + 1, int(face[2]) + 1
                f.write("f {} {} {}\n".format(a, b, c))
    print(f"Saved OBJ to {out_path}")

def save_ply_mesh(vertices, faces, path, binary=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    verts = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)
    if binary:
        with open(path, "wb") as f:
            hdr = "ply\nformat binary_little_endian 1.0\n"
            hdr += f"element vertex {len(verts)}\n"
            hdr += "property float x\nproperty float y\nproperty float z\n"
            hdr += f"element face {len(faces)}\n"
            hdr += "property list uchar int vertex_indices\n"
            hdr += "end_header\n"
            f.write(hdr.encode("ascii"))
            verts.tofile(f)
            for face in faces:
                f.write(np.array([3], dtype=np.uint8).tobytes())
                f.write(np.array(face, dtype=np.int32).tobytes())
    else:
        with open(path, "w") as f:
            f.write("ply\nformat ascii 1.0\n")
            f.write(f"element vertex {len(verts)}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            f.write(f"element face {len(faces)}\n")
            f.write("property list uchar int vertex_indices\n")
            f.write("end_header\n")
            for v in verts:
                f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            for face in faces:
                f.write(f"3 {int(face[0])} {int(face[1])} {int(face[2])}\n")
    print(f"Saved PLY to {path} (binary={binary})")

def gzip_file(src_path, remove_original=False):
    src = Path(src_path)
    dst = src.with_suffix(src.suffix + ".gz")
    with open(src, "rb") as f_in, gzip.open(dst, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    if remove_original:
        src.unlink()
    print("Compressed", src, "->", dst)
    return dst

# ----------------- PLY loaders (unchanged) -----------------
def read_ply_fallback(path):
    with open(path, "rb") as f:
        header_lines = []
        num_verts = 0
        format_binary = False
        little_endian = True
        while True:
            line = f.readline()
            if not line:
                break
            try:
                s = line.decode("utf-8").rstrip("\n")
            except Exception:
                s = line.decode("latin-1").rstrip("\n")
            header_lines.append(s)
            if s.startswith("element vertex"):
                num_verts = int(s.split()[-1])
            if s.startswith("format"):
                if "binary_little_endian" in s:
                    format_binary = True
                    little_endian = True
                elif "binary_big_endian" in s:
                    format_binary = True
                    little_endian = False
            if s == "end_header":
                break

        if format_binary:
            try:
                buf = f.read()
                import struct
                endian = "<" if little_endian else ">"
                fmt = endian + "f" * 3
                vert_size = struct.calcsize(fmt)
                pts = []
                for i in range(num_verts):
                    base = i * vert_size
                    if base + vert_size > len(buf):
                        break
                    x, y, z = struct.unpack_from(fmt, buf, base)
                    pts.append((x, y, z))
                return np.array(pts, dtype=np.float32)
            except Exception:
                f.seek(0)
                for _ in header_lines:
                    f.readline()

        pts = []
        for i in range(num_verts):
            line = f.readline().decode('utf-8', errors='ignore').strip()
            if not line:
                break
            parts = line.split()
            if len(parts) >= 3:
                x, y, z = map(float, parts[:3])
                pts.append((x, y, z))
        return np.array(pts, dtype=np.float32)

def load_points(ply_path, return_colors=False):
    ply_path = str(ply_path)
    if OPEN3D_OK:
        try:
            pcd = o3d.io.read_point_cloud(ply_path)
            pts = np.asarray(pcd.points, dtype=np.float32)
            if return_colors:
                cols = np.asarray(pcd.colors, dtype=np.float32) if np.asarray(pcd.colors).size > 0 else None
                return (pts, cols)
            return pts
        except Exception as e:
            print("Open3D read failed:", e)

    try:
        from plyfile import PlyData
        ply = PlyData.read(ply_path)
        if 'vertex' in ply.elements:
            vert = ply['vertex'].data
            names = vert.dtype.names
            if all(n in names for n in ('x', 'y', 'z')):
                x = np.asarray(vert['x'], dtype=np.float32)
                y = np.asarray(vert['y'], dtype=np.float32)
                z = np.asarray(vert['z'], dtype=np.float32)
                pts = np.vstack((x, y, z)).T
                if return_colors:
                    cand_fields = [('red','green','blue'), ('r','g','b')]
                    color_names = None
                    for cand in cand_fields:
                        if all(c in names for c in cand):
                            color_names = cand
                            break
                    if color_names is not None:
                        r = np.asarray(vert[color_names[0]])
                        g = np.asarray(vert[color_names[1]])
                        b = np.asarray(vert[color_names[2]])
                        if np.issubdtype(r.dtype, np.integer) or r.max() > 1.0:
                            cols = np.vstack((r, g, b)).T.astype(np.float32) / 255.0
                        else:
                            cols = np.vstack((r, g, b)).T.astype(np.float32)
                        return (pts, cols)
                    return (pts, None)
                return pts
    except Exception as e:
        print("plyfile loader unavailable or failed:", e)

    pts = read_ply_fallback(ply_path)
    if return_colors:
        return (pts, None)
    return pts

# ----------------- KDTree smoothing, simplify_mesh_o3d, process_one etc. (unchanged except small out_name addition) -----------------

# ----------------- KDTree neighbor-average smoothing fallback -----------------
def smooth_points_kdtree(points, k=8, iterations=1):
    """Simple KDTree neighbor-average smoothing (vectorized when possible)."""
    pts = np.asarray(points, dtype=np.float32)
    try:
        from scipy.spatial import cKDTree as KDTree
    except Exception:
        return pts
    n = len(pts)
    if n <= 1:
        return pts
    for _ in range(max(1, iterations)):
        tree = KDTree(pts)
        kq = min(k + 1, n)
        dists, idxs = tree.query(pts, k=kq)
        if idxs.ndim == 1:
            break
        neigh = idxs[:, 1:kq]  # exclude self
        try:
            neighbors = pts[neigh]    # (n, k, 3)
            pts = neighbors.mean(axis=1)
        except Exception:
            new_pts = np.empty_like(pts)
            for i in range(n):
                new_pts[i] = pts[neigh[i]].mean(axis=0)
            pts = new_pts
    return pts

# ----------------- Mesh simplify / smooth (Open3D) -----------------
def simplify_mesh_o3d(verts_world, faces, out_base_path,
                      taubin_iters=10, taubin_lambda=0.5, taubin_mu=-0.53,
                      decimate_fraction=DEFAULT_DECIMATE_FRACTION,
                      final_smooth_iters=2,
                      write_binary_ply=True):
    """
    Build an Open3D mesh from verts+faces, apply Taubin smoothing and quadric decimation,
    then write outputs:
      - binary PLY: {out_base}_gaussian_smoothed.ply
      - OBJ: {out_base}_gaussian_smoothed.obj
    Returns dict with paths and stats.
    """
    if not OPEN3D_OK:
        return {"status": "skipped", "reason": "open3d not available"}

    try:
        mesh_o3d = o3d.geometry.TriangleMesh()
        mesh_o3d.vertices = o3d.utility.Vector3dVector(verts_world)
        mesh_o3d.triangles = o3d.utility.Vector3iVector(faces.astype(np.int32))
        mesh_o3d.compute_vertex_normals()
        initial_tris = np.asarray(mesh_o3d.triangles).shape[0]

        # Taubin smoothing (robust kw/positional handling)
        try:
            try:
                mesh_o3d = mesh_o3d.filter_smooth_taubin(number_of_iterations=taubin_iters,
                                                          lambda_filter=taubin_lambda,
                                                          mu=taubin_mu)
            except TypeError:
                mesh_o3d = mesh_o3d.filter_smooth_taubin(taubin_iters, taubin_lambda, taubin_mu)
            mesh_o3d.compute_vertex_normals()
            print(f"Taubin smoothing applied (iters={taubin_iters})")
        except Exception as e:
            print("Taubin smoothing failed:", e)

        # Decimation
        target_fraction = float(np.clip(decimate_fraction, 0.0, 1.0))
        target_triangles = max(100, int(initial_tris * target_fraction))
        try:
            mesh_dec = mesh_o3d.simplify_quadric_decimation(target_number_of_triangles=target_triangles)
            mesh_dec.compute_vertex_normals()
            print(f"Decimated mesh: {initial_tris} -> {len(mesh_dec.triangles)} triangles (target {target_triangles})")
        except Exception as e:
            print("Quadric decimation failed:", e)
            mesh_dec = mesh_o3d

        # Final light smoothing (robust call)
        try:
            try:
                mesh_dec = mesh_dec.filter_smooth_taubin(number_of_iterations=final_smooth_iters,
                                                         lambda_filter=0.5, mu=-0.53)
            except TypeError:
                mesh_dec = mesh_dec.filter_smooth_taubin(final_smooth_iters, 0.5, -0.53)
            mesh_dec.compute_vertex_normals()
        except Exception:
            pass

        # Save outputs (safe filename construction)
        base = Path(out_base_path)
        base_dir = base.parent
        base_name = base.name
        ply_out = base_dir / (base_name + "_smoothed.ply")
        obj_out = base_dir / (base_name + "_smoothed.obj")

        # write OBJ (we intentionally save OBJ; writing binary PLY via o3d can be flaky cross-platform)
        save_obj(np.asarray(mesh_dec.vertices), np.asarray(mesh_dec.triangles), obj_out, vert_normals=np.asarray(mesh_dec.vertex_normals))

        return {"status": "done", "method": "open3d", "ply": str(ply_out), "obj": str(obj_out),
                "initial_tris": int(initial_tris), "final_tris": int(len(mesh_dec.triangles))}
    except Exception as e:
        tb = traceback.format_exc()
        return {"status": "error", "exception": str(e), "traceback": tb}

# --- IMPORTANT: process_one now accepts out_name override so seg.ply files can produce unique filenames ---
def process_one(ply_path, out_dir,
                target_voxel_dim=DEFAULT_TARGET_VOXEL_DIM,
                iso_level=DEFAULT_ISO_LEVEL,
                use_relative_iso=DEFAULT_USE_RELATIVE_ISO,
                sigma_override=DEFAULT_SIGMA_OVERRIDE,
                n_sigma=DEFAULT_N_SIGMA,
                max_points_for_bruteforce=DEFAULT_MAX_POINTS,
                sigma_k=DEFAULT_SIGMA_K,
                sigma_clip_min_factor=DEFAULT_SIGMA_CLIP_MIN_FACTOR,
                sigma_clip_max_factor=DEFAULT_SIGMA_CLIP_MAX_FACTOR,
                normalize_gaussians=DEFAULT_NORMALIZE_GAUSSIANS,
                sigma_multiplier=DEFAULT_SIGMA_MULTIPLIER,
                decimate_fraction=DEFAULT_DECIMATE_FRACTION,
                write_gzip=DEFAULT_WRITE_GZIP,
                do_simplify=True,
                auto_voxel=False,
                voxel_ref_size=DEFAULT_VOXEL_REF_SIZE,
                out_name: str = None):
    """
    Process a single PLY file and write mesh outputs into out_dir (base name preserved unless out_name given).
    Returns a result dict for logging.
    """
    ply_path = Path(ply_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # choose safe output stem: either provided out_name or ply filename stem
    stem = ply_path.stem
    if out_name is not None and len(str(out_name).strip()) > 0:
        # sanitize to avoid path separators
        safe_name = Path(str(out_name)).name
        stem = safe_name
    out_prefix = out_dir / stem

    try:
        pts_cols = load_points(ply_path, return_colors=True)
        if isinstance(pts_cols, tuple):
            pts, cols = pts_cols
        else:
            pts = pts_cols
            cols = None

        if pts is None or len(pts) == 0:
            return {"file": str(ply_path), "status": "error", "reason": "no points loaded"}

        points = pts.copy()
        N = len(points)

        # compute average color (if colors available)
        avg_color = None
        if cols is not None:
            try:
                if len(cols) == len(pts):
                    avg = np.nanmean(cols, axis=0)
                    avg = np.clip(avg, 0.0, 1.0)
                    avg_color = [float(avg[0]), float(avg[1]), float(avg[2])]
                    print(f"Average point color (rgb) = {avg_color}")
            except Exception:
                avg_color = None

        # ---------- Robust Open3D preprocess ----------
        if OPEN3D_OK and N > 0:
            try:
                pcd_tmp = o3d.geometry.PointCloud()
                pcd_tmp.points = o3d.utility.Vector3dVector(points)

                # statistical outlier removal if available
                if hasattr(pcd_tmp, "remove_statistical_outlier"):
                    try:
                        cl, ind = pcd_tmp.remove_statistical_outlier(nb_neighbors=30, std_ratio=5.0)
                        points = np.asarray(cl.points, dtype=np.float32)
                        print(f"After statistical outlier removal: {len(points)} points")
                    except Exception as e:
                        print("remove_statistical_outlier raised:", e)
                        cl = pcd_tmp
                else:
                    print("Open3D: remove_statistical_outlier not available; skipping outlier removal.")
                    cl = pcd_tmp

                # smoothing: try Taubin first; then simple if available; else KDTree fallback
                smoothing_done = False
                if hasattr(cl, "filter_smooth_taubin"):
                    try:
                        pcd_sm = cl.filter_smooth_taubin(number_of_iterations=1)
                        points = np.asarray(pcd_sm.points, dtype=np.float32)
                        smoothing_done = True
                        print("Applied Taubin smoothing (1 iteration) to point cloud.")
                    except Exception as e:
                        print("Taubin smoothing raised:", e)

                if not smoothing_done and hasattr(cl, "filter_smooth_simple"):
                    try:
                        pcd_sm = cl.filter_smooth_simple(number_of_iterations=1)
                        points = np.asarray(pcd_sm.points, dtype=np.float32)
                        smoothing_done = True
                        print("Applied Open3D simple smoothing (1 iteration) to point cloud.")
                    except Exception as e:
                        print("Open3D simple smoothing raised:", e)

                if not smoothing_done:
                    try:
                        points = smooth_points_kdtree(points, k=8, iterations=1)
                        print("Applied KDTree neighbor-average smoothing (1 iter) to point cloud (fallback).")
                    except Exception as e:
                        print("KDTree smoothing fallback failed:", e)
            except Exception as e:
                print("Open3D preprocess failed (non-fatal):", e)

        N = len(points)
        if N == 0:
            return {"file": str(ply_path), "status": "error", "reason": "no points after preprocessing"}

        if N > max_points_for_bruteforce:
            idx = np.random.choice(N, max_points_for_bruteforce, replace=False)
            points = points[idx]
            N = len(points)

        mins = points.min(axis=0)
        maxs = points.max(axis=0)
        bbox = maxs - mins
        diag = float(np.linalg.norm(bbox))
        if diag == 0:
            return {"file": str(ply_path), "status": "error", "reason": "degenerate bbox"}

        # handle base target dimension + auto-voxel scaling
        base_target_voxel_dim = int(max(8, float(target_voxel_dim)))
        if auto_voxel:
            bbox_max = float(bbox.max())
            if voxel_ref_size <= 0:
                voxel_ref_size = DEFAULT_VOXEL_REF_SIZE
            local_target_voxel_dim = max(8, int(ceil(base_target_voxel_dim * (bbox_max / voxel_ref_size))))
            target_voxel_dim = local_target_voxel_dim
            print(f"Auto-voxel enabled: bbox_max={bbox_max:.6g}, voxel_ref_size={voxel_ref_size:.6g}, "
                  f"base_dim={base_target_voxel_dim} -> local_dim={target_voxel_dim}")
        else:
            target_voxel_dim = base_target_voxel_dim

        voxel_guess = bbox.max() / float(max(1, int(target_voxel_dim)))

        # ----------------- sigma estimation -----------------
        if sigma_override is not None:
            sigmas = np.ones(N, dtype=np.float32) * float(sigma_override)
        else:
            try:
                from scipy.spatial import cKDTree as KDTree
            except Exception:
                KDTree = None

            if sigma_k == 0:
                auto_k = int(max(2, min(256, max(2, N // 200))))
                sigma_k_used = min(auto_k, N - 1)
            else:
                sigma_k_used = int(sigma_k)

            if KDTree is not None and N >= 2:
                tree = KDTree(points)
                density_k = min(8, max(1, N - 1))
                dists_small, _ = tree.query(points, k=density_k + 1)
                if dists_small.ndim == 2 and dists_small.shape[1] > 1:
                    avg_nn = float(np.median(dists_small[:, 1]))
                else:
                    avg_nn = float(np.median(dists_small))
                scale_frac = avg_nn / max(1e-12, diag)
                auto_sigma_multiplier = float(np.clip(0.6 + scale_frac * 10.0, 0.4, 1.5))
                if sigma_multiplier is not None and float(sigma_multiplier) > 0.0:
                    sigma_multiplier_used = float(sigma_multiplier)
                else:
                    sigma_multiplier_used = auto_sigma_multiplier
                k_query = max(2, min(sigma_k_used + 1, N))
                dists, _ = tree.query(points, k=k_query)
                if dists.ndim == 2 and dists.shape[1] > 1:
                    kth = dists[:, -1]
                else:
                    kth = dists
                sigmas = kth.astype(np.float32) * float(sigma_multiplier_used)
                small_mask = sigmas <= 0
                if small_mask.any():
                    sigmas[small_mask] = diag / 100.0
            else:
                sigmas = np.ones(N, dtype=np.float32) * (diag / 100.0)

            # Robust clipping and outlier handling (improved from single_gaussian)
            sigma_min = voxel_guess * sigma_clip_min_factor
            sigma_max_grid = voxel_guess * sigma_clip_max_factor
            p50 = float(np.median(sigmas))
            p95 = float(np.percentile(sigmas, 95))
            p99 = float(np.percentile(sigmas, 99))
            outlier_mask = sigmas > (p95 * 4.0)
            if outlier_mask.any():
                print(f"[sigma outliers] {outlier_mask.sum()} sigmas > p95*4. replacing with p95*2")
                sigmas[outlier_mask] = p95 * 2.0
            sigma_max = min(sigma_max_grid, max(p99 * 3.0, sigma_max_grid))
            sigma_min = max(sigma_min, voxel_guess * 0.1)
            sigmas = np.clip(sigmas, sigma_min, sigma_max)
            print(f"[sigma robust] p50={p50:.6g}, p95={p95:.6g}, p99={p99:.6g}, sigma_min={sigma_min:.6g}, sigma_max={sigma_max:.6g}")

            p95_sigma = float(np.percentile(sigmas, 95))
            hard_sigma_cut = max(voxel_guess * 12.0, p95_sigma * 4.0)
            outlier_mask = sigmas > hard_sigma_cut
            if outlier_mask.any():
                print(f"Filtering {outlier_mask.sum()} sigma-outliers (> {hard_sigma_cut:.6g})")
                keep_mask = ~outlier_mask
                points = points[keep_mask]
                sigmas = sigmas[keep_mask]
                # recompute domain stats
                mins = points.min(axis=0); maxs = points.max(axis=0)
                bbox = maxs - mins; diag = float(np.linalg.norm(bbox))
                voxel_guess = bbox.max() / float(max(1, int(target_voxel_dim)))

        # ----------------- pad grid and compute voxel grid dims -----------------
        max_sigma = float(sigmas.max())
        n_sigma = max(2.5, float(n_sigma))
        pad = n_sigma * max_sigma + voxel_guess
        mins_p = mins - pad
        maxs_p = maxs + pad
        bbox_p = maxs_p - mins_p
        voxel_size = bbox_p.max() / float(max(1, target_voxel_dim))
        nx = max(8, int(ceil(bbox_p[0] / voxel_size)))
        ny = max(8, int(ceil(bbox_p[1] / voxel_size)))
        nz = max(8, int(ceil(bbox_p[2] / voxel_size)))
        inv_voxel = 1.0 / voxel_size

        print(f"Processing {ply_path.name}: N={N}, voxel_size={voxel_size:.6g}, grid=({nx},{ny},{nz}), pad={pad:.6g}")

        # ----------------- rasterize density -----------------
        density = np.zeros((nx, ny, nz), dtype=np.float32)
        skipped = 0
        for i, p in enumerate(points):
            sigma = float(sigmas[i])
            r = n_sigma * sigma
            min_corner = p - r
            max_corner = p + r
            ix_min = max(0, int(np.floor((min_corner[0] - mins_p[0]) * inv_voxel)))
            iy_min = max(0, int(np.floor((min_corner[1] - mins_p[1]) * inv_voxel)))
            iz_min = max(0, int(np.floor((min_corner[2] - mins_p[2]) * inv_voxel)))
            ix_max = min(nx - 1, int(np.ceil((max_corner[0] - mins_p[0]) * inv_voxel)))
            iy_max = min(ny - 1, int(np.ceil((max_corner[1] - mins_p[1]) * inv_voxel)))
            iz_max = min(nz - 1, int(np.ceil((max_corner[2] - mins_p[2]) * inv_voxel)))
            if ix_min > ix_max or iy_min > iy_max or iz_min > iz_max:
                skipped += 1
                continue
            xs = (np.arange(ix_min, ix_max + 1) + 0.5) * voxel_size + mins_p[0]
            ys = (np.arange(iy_min, iy_max + 1) + 0.5) * voxel_size + mins_p[1]
            zs = (np.arange(iz_min, iz_max + 1) + 0.5) * voxel_size + mins_p[2]
            gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='xy')
            dx = gx - p[0]
            dy = gy - p[1]
            dz = gz - p[2]
            r2 = dx * dx + dy * dy + dz * dz
            exponent = -0.5 * r2 / (sigma * sigma + 1e-20)
            g = np.exp(exponent)
            if normalize_gaussians:
                g = g / (sigma ** 3 + 1e-12)
            g_reordered = np.transpose(g, (1, 0, 2))
            density[ix_min:ix_max+1, iy_min:iy_max+1, iz_min:iz_max+1] += g_reordered.astype(np.float32)
            if (i + 1) % 5000 == 0:
                print(f"  rasterized {i+1}/{N} points...")

        print("Finished rasterization. Density stats: min {:.6g}, max {:.6g}, mean {:.6g}".format(
              float(density.min()), float(density.max()), float(density.mean())))
        print(f"Rasterization skipped {skipped}/{N} points (outside padded grid).")

        # ----------------- robust marching cubes threshold -----------------
        if not SKIMAGE_OK:
            return {"file": str(ply_path), "status": "error", "reason": "scikit-image required for marching cubes"}

        dens_max = float(density.max())
        dens_mean = float(density.mean())
        nzvals = density[density > 0]
        if nzvals.size > 0:
            p95 = float(np.percentile(nzvals, 95))
            p99 = float(np.percentile(nzvals, 99))
        else:
            p95 = p99 = dens_mean

        spike_ratio = (dens_max / max(p95, 1e-12)) if p95 > 0 else np.inf
        if spike_ratio > 10:
            thresh = max(p95 * 0.12, dens_mean * 1e-3, 1e-12)
            reason = f"percentile-based (spike_ratio={spike_ratio:.1f})"
        else:
            if use_relative_iso:
                rel = float(iso_level) if (iso_level is not None and iso_level > 0.0) else 0.005
                thresh = rel * dens_max
                reason = "relative-peak"
            else:
                if iso_level is None or iso_level <= 0.0:
                    thresh = max(p95 * 0.05, dens_mean * 1e-3)
                    reason = "absolute-percentile-fallback"
                else:
                    thresh = float(iso_level)
                    reason = "absolute-user"

        thresh = float(max(thresh, dens_max * 1e-12, 1e-12))
        print(f"Density stats: max={dens_max:.6g}, mean={dens_mean:.6g}, p95={p95:.6g}, p99={p99:.6g}")
        print(f"Chosen marching-cubes threshold = {thresh:.6g} (method={reason})")

        vol_for_mc = np.transpose(density, (2, 1, 0))
        verts_mc, faces, normals_mc, values = measure.marching_cubes(vol_for_mc, level=thresh,
                                                                     spacing=(voxel_size, voxel_size, voxel_size))

        verts_world = verts_mc[:, [2, 1, 0]] + mins_p[np.newaxis, :]
        normals = normals_mc[:, [2, 1, 0]] if normals_mc is not None else None

        # save raw mesh outputs (safe filenames)
        base_obj = out_prefix.with_suffix(".obj")
        base_ply = out_prefix.parent / (out_prefix.name + "_gaussian.ply")

        # write OBJ and PLY (raw gaussian mesh) - ensure we attempt to save even if simplify is skipped
        # try:
        #     save_obj(verts_world, faces, base_obj, vert_normals=normals)
        # except Exception as e:
        #     print("save_obj failed:", e)
        # try:
        #     save_ply_mesh(verts_world, faces, base_ply, binary=True)
        # except Exception as e:
        #     print("save_ply_mesh failed:", e)

        if write_gzip:
            try:
                gzip_file(str(base_ply), remove_original=False)
            except Exception as e:
                print("Gzip failed:", e)

        # postprocess (smooth + decimate) if requested
        simplify_result = None
        if do_simplify and OPEN3D_OK:
            simplify_result = simplify_mesh_o3d(verts_world, faces, out_prefix,
                                                taubin_iters=10, taubin_lambda=0.5, taubin_mu=-0.53,
                                                decimate_fraction=decimate_fraction,
                                                final_smooth_iters=2,
                                                write_binary_ply=True)
        else:
            print("Skipping postprocess simplify (Open3D not available or disabled).")

        return {"file": str(ply_path), "status": "done", "verts": int(len(verts_world)), "faces": int(len(faces)),
                "skipped_points": int(skipped), "avg_color": avg_color, "simplify": simplify_result}

    except Exception as e:
        tb = traceback.format_exc()
        return {"file": str(ply_path), "status": "error", "exception": str(e), "traceback": tb}

# ----------------- Batch runner with seg-layout handling -----------------
def batch_worker(args_tuple):
    (ply_path, out_dir, params) = args_tuple
    try:
        # propagate optional out_name if present in params
        res = process_one(ply_path, out_dir,
                          target_voxel_dim=params.get("target_voxel_dim", DEFAULT_TARGET_VOXEL_DIM),
                          iso_level=params.get("iso_level", DEFAULT_ISO_LEVEL),
                          use_relative_iso=params.get("use_relative_iso", DEFAULT_USE_RELATIVE_ISO),
                          sigma_override=params.get("sigma_override", DEFAULT_SIGMA_OVERRIDE),
                          n_sigma=params.get("n_sigma", DEFAULT_N_SIGMA),
                          max_points_for_bruteforce=params.get("max_points_for_bruteforce", DEFAULT_MAX_POINTS),
                          sigma_k=params.get("sigma_k", DEFAULT_SIGMA_K),
                          sigma_clip_min_factor=params.get("sigma_clip_min_factor", DEFAULT_SIGMA_CLIP_MIN_FACTOR),
                          sigma_clip_max_factor=params.get("sigma_clip_max_factor", DEFAULT_SIGMA_CLIP_MAX_FACTOR),
                          normalize_gaussians=params.get("normalize_gaussians", DEFAULT_NORMALIZE_GAUSSIANS),
                          sigma_multiplier=params.get("sigma_multiplier", DEFAULT_SIGMA_MULTIPLIER),
                          decimate_fraction=params.get("decimate_fraction", DEFAULT_DECIMATE_FRACTION),
                          write_gzip=params.get("write_gzip", DEFAULT_WRITE_GZIP),
                          do_simplify=params.get("do_simplify", True),
                          auto_voxel=params.get("auto_voxel", False),
                          voxel_ref_size=params.get("voxel_ref_size", DEFAULT_VOXEL_REF_SIZE),
                          out_name=params.get("out_name", None))
        return res
    except Exception as e:
        return {"file": str(ply_path), "status": "error", "exception": str(e), "traceback": traceback.format_exc()}

def run_batch(ply_dir, out_dir, workers=1, recursive=False, params=None, seg_layout=False):
    ply_dir = Path(ply_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    params = params or {}

    tasks = []
    files = []

    if seg_layout:
        # Find all seg.ply files under ply_dir (recursive)
        found = sorted([p for p in ply_dir.rglob("seg.ply") if p.is_file()])
        files = found
        if not files:
            print("No seg.ply files found in scene root", ply_dir)
            return []
        # For each seg.ply, compute an out_name using its parent directories (frame_idx and mask_idx)
        for p in files:
            # try to find two-level parent structure: .../<frame_idx>/<mask_idx>/seg.ply
            parent = p.parent
            frame = parent.parent.name if parent.parent is not None else "frame"
            mask = parent.name
            # create a compact unique name (sanitize)
            out_name = f"{frame}_{mask}"
            # optionally include original folder names further up if duplicates happen; keep simple for now
            params_local = dict(params)
            params_local["out_name"] = out_name
            tasks.append((str(p), str(out_dir), params_local))
    else:
        pattern = "**/*.ply" if recursive else "*.ply"
        files = sorted([p for p in ply_dir.glob(pattern) if p.is_file()])
        if not files:
            print("No .ply files found in", ply_dir)
            return []
        tasks = [(str(p), str(out_dir), dict(params)) for p in files]

    print(f"Found {len(tasks)} .ply files. workers={workers}  seg_layout={seg_layout}")
    start = time.time()

    results = []
    if workers <= 1:
        for t in tasks:
            res = batch_worker(t)
            print(f"[{res.get('status')}] {res.get('file')}")
            if res.get("status") == "error":
                print("  error:", res.get("exception", res.get("reason")))
            results.append(res)
    else:
        pool = mp.Pool(workers)
        try:
            for res in pool.imap_unordered(batch_worker, tasks):
                print(f"[{res.get('status')}] {res.get('file')}")
                if res.get("status") == "error":
                    print("  error:", res.get("exception", res.get("reason")))
                results.append(res)
        finally:
            pool.close()
            pool.join()

    elapsed = time.time() - start
    print(f"Batch finished in {elapsed:.1f}s — processed {len(results)} files.")
    (out_dir / "batch_results.json").write_text(json.dumps(results, indent=2))
    print("Wrote batch_results.json")
    return results

# ----------------- CLI -----------------
def parse_args():
    p = argparse.ArgumentParser(description="Batch convert PLY point clouds to gaussian meshes.")
    p.add_argument("ply_dir", type=str)
    p.add_argument("out_dir", type=str)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--recursive", action="store_true")
    p.add_argument("--voxel_dim", type=int, default=DEFAULT_TARGET_VOXEL_DIM,
                   help="base target voxel dim (used if --auto-voxel is not set)")
    p.add_argument("--base-voxel-dim", type=int, default=DEFAULT_BASE_VOXEL_DIM,
                   help="base voxel dimension used with --auto-voxel")
    p.add_argument("--voxel-ref-size", type=float, default=DEFAULT_VOXEL_REF_SIZE,
                   help="reference size (world units) for auto voxel scaling")
    p.add_argument("--auto-voxel", action="store_true",
                   help="scale per-file voxel dimension proportional to part size (bbox max extent)")
    p.add_argument("--no-simplify", action="store_true", help="skip Open3D simplify/smooth step")
    p.add_argument("--decimate_fraction", type=float, default=DEFAULT_DECIMATE_FRACTION,
                   help="fraction of triangles to keep (0.0-1.0)")
    p.add_argument("--gzip", action="store_true", help="gzip PLY outputs")
    p.add_argument("--seg-layout", action="store_true",
                   help="treat ply_dir as scene root with <frame_idx>/<mask_idx>/seg.ply layout; find all seg.ply")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    params = {
        "target_voxel_dim": args.voxel_dim,
        "base_voxel_dim": args.base_voxel_dim,
        "voxel_ref_size": args.voxel_ref_size,
        "auto_voxel": args.auto_voxel,
        "decimate_fraction": args.decimate_fraction,
        "write_gzip": args.gzip,
        "do_simplify": not args.no_simplify
    }
    run_batch(args.ply_dir, args.out_dir, workers=args.workers, recursive=args.recursive, params=params, seg_layout=args.seg_layout)
