#!/usr/bin/env python3
"""
o3d_viewer.py - unified Open3D viewer with hinge arrow visualization (cylinder + cone tip).
"""
from pathlib import Path
import argparse
import numpy as np
import open3d as o3d
import json
import math
import sys
import time

def parse_args():
    p = argparse.ArgumentParser(description="Open3D unified viewer: image, gaussians, pcd, obj from same perspective.")
    p.add_argument("--rgb", type=str, default=None, help="Path to RGB image (will be shown as a textured quad).")
    p.add_argument("--rgb-quad-size", type=float, default=1.0, help="Size (width) of image quad in world units.")
    p.add_argument("--gaussian", type=int, default=0, help="Number of random Gaussian spheres to create (if >0).")
    p.add_argument("--gaussian-file", type=str, default=None, help="JSON file with list of gaussians: [{pos:[x,y,z], sigma:..., color:[r,g,b]}]")
    p.add_argument("--pcd", type=str, default=None, help="Point cloud file (PLY/PCD/xyz) or numpy .npy with Nx3 array.")
    p.add_argument("--obj", type=str, default=None, help="OBJ file to load as mesh.")
    p.add_argument("--obj-dir", type=str, default=None, help="Directory containing .obj files to load as a scene.")
    p.add_argument("--colormap", type=str, default=None, help="JSON mapping stem -> [r,g,b] (0..1) to color meshes.")
    p.add_argument("--lookat", type=float, nargs=3, default=None, help="Optional look-at point (x y z).")
    p.add_argument("--distance", type=float, default=None, help="Optional camera distance from lookat.")
    p.add_argument("--mesh-scale", type=float, nargs=3, default=None, help="Scale applied to mesh/pcd when computing bbox (sx sy sz).")
    p.add_argument("--dist-mult", type=float, default=5.0, help="Multiplier for camera distance relative to scene radius.")
    p.add_argument("--elevation", type=float, default=-20.0, help="Camera elevation in degrees (negative looks down).")
    p.add_argument("--azimuth", type=float, default=0.0, help="Camera azimuth in degrees.")
    p.add_argument("--point-size", type=float, default=3.0, help="Point size for point cloud rendering (pixels).")
    p.add_argument("--fov-frac", type=float, default=1.0, help="Fraction of scene radius used to compute effective horizontal FOV (0..1).")
    # hinge visual options
    p.add_argument("--hinge-file", type=str, default=None, help="JSON file containing hinge data (frames -> hinges).")
    p.add_argument("--hinge-frame", type=int, default=None, help="Frame index to load hinges from (defaults to first frame).")
    p.add_argument("--hinge-radius", type=float, default=0.03, help="Shaft radius (meters) of the hinge arrow.")
    p.add_argument("--hinge-tip-scale", type=float, default=0.2, help="Fraction of hinge length used by the cone tip (0..1).")
    return p.parse_args()

def read_point_cloud_any(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    if p.suffix.lower() == ".npy":
        pts = np.load(str(p))
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(pts.reshape(-1,3))
        return pc
    else:
        pc = o3d.io.read_point_cloud(str(p))
        return pc

def read_mesh_any(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    mesh = o3d.io.read_triangle_mesh(str(p))
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    return mesh

def create_image_quad(image_path, width=1.0, center=(0.0,0.0,0.0), normal=(0,1,0)):
    import PIL.Image
    img = PIL.Image.open(image_path).convert("RGBA")
    w_px, h_px = img.size
    aspect = h_px / float(w_px)
    width = float(width)
    height = width * aspect
    hw = width / 2.0
    hh = height / 2.0
    verts = np.array([[-hw, -hh, 0.0],
                      [ hw, -hh, 0.0],
                      [ hw,  hh, 0.0],
                      [-hw,  hh, 0.0]], dtype=np.float64)
    tris = np.array([[0,1,2],[0,2,3]], dtype=np.int32)
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.triangles = o3d.utility.Vector3iVector(tris)
    mesh.triangle_uvs = o3d.utility.Vector2dVector(np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ] * 2))
    mesh.textures = [o3d.geometry.Image(np.asarray(img))]
    mesh.compute_vertex_normals()
    cur = np.array([0.0,0.0,1.0])
    tgt = np.array(normal, dtype=float)
    tgt = tgt / (np.linalg.norm(tgt) + 1e-12)
    if np.allclose(cur, tgt, atol=1e-8):
        R = np.eye(3)
    else:
        v = np.cross(cur, tgt)
        s = np.linalg.norm(v)
        c = np.dot(cur, tgt)
        vx = np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
        R = np.eye(3) + vx + vx.dot(vx) * ((1 - c) / (s*s + 1e-12))
    verts_rot = (R @ verts.T).T
    verts_rot += np.array(center, dtype=float)
    mesh.vertices = o3d.utility.Vector3dVector(verts_rot)
    return mesh

def load_avg_colors(batch_json_path):
    p = Path(batch_json_path)
    if not p.exists():
        return {}
    with open(p, "r") as f:
        data = json.load(f)
    avg_colors = {}
    for entry in data:
        objpath = None
        if isinstance(entry.get("simplify"), dict):
            objpath = entry["simplify"].get("obj")
        if not objpath:
            objpath = entry.get("file")
        if not objpath:
            continue
        stem = Path(objpath).stem
        color = entry.get("avg_color")
        if color and len(color) >= 3:
            try:
                r = float(color[0]); g = float(color[1]); b = float(color[2])
                r = max(0.0, min(1.0, r))
                g = max(0.0, min(1.0, g))
                b = max(0.0, min(1.0, b))
                avg_colors[stem] = (r, g, b)
            except Exception:
                continue
    return avg_colors

def make_gaussian_sphere(pos, sigma=0.05, color=(1.0,0.2,0.2), resolution=16):
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=resolution)
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color(color)
    mesh.scale(sigma, center=(0,0,0))
    mesh.translate(pos)
    return mesh

def compute_scene_bbox(geometries, mesh_scale=None):
    min_x = min_y = min_z = None
    max_x = max_y = max_z = None
    sx = sy = sz = 1.0
    if mesh_scale:
        sx, sy, sz = mesh_scale
    for g in geometries:
        if g is None:
            continue
        try:
            bbox = g.get_axis_aligned_bounding_box()
            a = np.asarray(bbox.get_min_bound())
            b = np.asarray(bbox.get_max_bound())
            a = a * np.array([sx,sy,sz])
            b = b * np.array([sx,sy,sz])
        except Exception:
            try:
                pts = np.asarray(g.points)
                if pts.size == 0:
                    continue
                a = pts.min(axis=0) * np.array([sx,sy,sz])
                b = pts.max(axis=0) * np.array([sx,sy,sz])
            except Exception:
                continue
        if min_x is None:
            min_x, min_y, min_z = a.tolist()
            max_x, max_y, max_z = b.tolist()
        else:
            min_x = min(min_x, a[0]); max_x = max(max_x, b[0])
            min_y = min(min_y, a[1]); max_y = max(max_y, b[1])
            min_z = min(min_z, a[2]); max_z = max(max_z, b[2])
    if min_x is None:
        return (0.0, 0.0, 0.0, 0.5)
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    cz = 0.5 * (min_z + max_z)
    dx = max(abs(max_x - cx), abs(min_x - cx))
    dy = max(abs(max_y - cy), abs(min_y - cy))
    dz = max(abs(max_z - cz), abs(min_z - cz))
    radius = math.sqrt(dx*dx + dy*dy + dz*dz)
    return (cx, cy, cz, radius)

def apply_colormap_to_mesh(mesh, colormap, mesh_path):
    if colormap is None:
        return mesh
    p = Path(mesh_path)
    stem = p.stem
    if stem in colormap:
        rgb = colormap[stem][:3]
        mesh.paint_uniform_color(rgb)
    return mesh

def compute_effective_fov(params, cam_pos, lookat_world, scene_radius, frac=1.0):
    extr = params.extrinsic
    R_wc = extr[:3, :3].T
    right_world = R_wc[:, 0]
    half_span = float(scene_radius) * float(frac) * 0.5
    p_left = lookat_world - right_world * half_span
    p_right = lookat_world + right_world * half_span
    v1 = p_left - cam_pos
    v2 = p_right - cam_pos
    n1 = v1 / (np.linalg.norm(v1) + 1e-12)
    n2 = v2 / (np.linalg.norm(v2) + 1e-12)
    dot = float(np.clip(np.dot(n1, n2), -1.0, 1.0))
    ang_rad = math.acos(dot)
    ang_deg = math.degrees(ang_rad)
    return ang_deg

# -------------------------
# Arrow builder: cylinder shaft + cone tip
# -------------------------
def make_mesh_arrow(p0, p1, shaft_radius=0.01, tip_radius=None, tip_length_frac=0.12, resolution=20, color=(1.0,0.0,0.0)):
    """
    Create a TriangleMesh arrow composed of cylinder + cone from p0 -> p1.
    - p0, p1: 3-element world coords (base -> tip)
    - shaft_radius: radius of cylinder shaft
    - tip_radius: cone base radius (if None, set to shaft_radius * 1.8)
    - tip_length_frac: fraction of total length allocated to cone tip (0..1)
    """
    p0 = np.array(p0, dtype=float)
    p1 = np.array(p1, dtype=float)
    v = p1 - p0
    L = np.linalg.norm(v)
    if L < 1e-9:
        # degenerate: draw small sphere
        s = o3d.geometry.TriangleMesh.create_sphere(radius=max(shaft_radius, 0.002), resolution=12)
        s.paint_uniform_color(color)
        s.compute_vertex_normals()
        s.translate(p0)
        return s

    if tip_radius is None:
        tip_radius = shaft_radius * 1.8
    tip_len = max(1e-6, float(tip_length_frac) * L)
    shaft_len = max(1e-6, L - tip_len)

    # create cylinder and cone
    cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=1.0, height=1.0, resolution=resolution, split=4)
    cone = o3d.geometry.TriangleMesh.create_cone(radius=1.0, height=1.0, resolution=resolution)
    cyl.compute_vertex_normals(); cone.compute_vertex_normals()

    # scale cylinder to desired radius and height (initial cylinder height = 1 centered at z in [-0.5,0.5])
    # we'll first scale to radius (x,y) and height 1 -> then scale z to shaft_len and translate so base at z=0
    verts_cyl = np.asarray(cyl.vertices).copy()
    # scale x,y by shaft_radius and z by shaft_len
    verts_cyl[:,0] *= shaft_radius
    verts_cyl[:,1] *= shaft_radius
    verts_cyl[:,2] *= shaft_len  # now spans [-0.5*shaft_len, +0.5*shaft_len]
    # shift so base at z=0 (currently center at 0)
    verts_cyl[:,2] += (0.5 * shaft_len)
    cyl.vertices = o3d.utility.Vector3dVector(verts_cyl)

    # scale cone: initial cone height=1 with base in circle at z=0 and tip at z=1
    verts_cone = np.asarray(cone.vertices).copy()
    verts_cone[:,0] *= tip_radius
    verts_cone[:,1] *= tip_radius
    verts_cone[:,2] *= tip_len
    # translate cone so its base touches cylinder top at z = shaft_len
    verts_cone[:,2] += shaft_len
    cone.vertices = o3d.utility.Vector3dVector(verts_cone)

    # combine meshes
    arrow = cyl + cone
    arrow.compute_vertex_normals()
    arrow.paint_uniform_color(color)

    # align arrow (+Z in local arrow coordinates) to vector v and translate base to p0
    v_norm = v / L
    z = np.array([0.0, 0.0, 1.0], dtype=float)
    if np.allclose(v_norm, z):
        R = np.eye(3)
    elif np.allclose(v_norm, -z):
        R = np.array([[1,0,0],[0,-1,0],[0,0,-1]], dtype=float)
    else:
        axis = np.cross(z, v_norm)
        axis = axis / (np.linalg.norm(axis) + 1e-12)
        angle = math.acos(np.clip(np.dot(z, v_norm), -1.0, 1.0))
        K = np.array([[0, -axis[2], axis[1]],
                      [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]], dtype=float)
        R = np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)

    verts = np.asarray(arrow.vertices)
    verts = (R @ verts.T).T
    verts += p0  # arrow base at p0
    arrow.vertices = o3d.utility.Vector3dVector(verts)
    arrow.compute_vertex_normals()
    return arrow

def main():
    args = parse_args()
    geometries = []

    # optional colormap
    colormap = None
    if args.colormap:
        try:
            with open(args.colormap, "r") as f:
                colormap = json.load(f)
        except Exception as e:
            print("Warning: failed to read colormap JSON:", e)

    # collect meshes if provided (obj_dir or single obj)
    if args.obj:
        try:
            mesh = read_mesh_any(args.obj)
            geometries.append(mesh)
        except Exception as e:
            print("Failed to load obj:", e)

    if args.obj_dir:
        obj_dir = Path(args.obj_dir)
        if not obj_dir.exists():
            print("OBJ directory not found:", obj_dir)
        else:
            # optional color_map (user path can be edited)
            try:
                color_map = load_avg_colors("/Users/aaronthomas/Downloads/3DGS Living Room/seg/meshes3/batch_results.json")
            except Exception:
                color_map = {}
            for mesh_path in sorted(obj_dir.glob("*.obj")):
                try:
                    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
                    stem = mesh_path.stem
                    if stem in color_map:
                        mesh.paint_uniform_color(color_map[stem])
                    mesh.compute_vertex_normals()
                    geometries.append(mesh)
                except Exception as e:
                    print(f"Failed to load mesh {mesh_path}: {e}")

    # load point cloud
    if args.pcd:
        try:
            pc = read_point_cloud_any(args.pcd)
            if args.mesh_scale:
                pts = np.asarray(pc.points) * np.array(args.mesh_scale)
                pc.points = o3d.utility.Vector3dVector(pts)
            geometries.append(pc)
        except Exception as e:
            print("Failed to load point cloud:", e)

    # gaussian spheres
    if args.gaussian_file:
        try:
            with open(args.gaussian_file, "r") as f:
                gaus = json.load(f)
            for g in gaus:
                pos = g.get("pos",[0,0,0])
                sigma = g.get("sigma", 0.05)
                color = g.get("color", [1.0,0.2,0.2])
                geometries.append(make_gaussian_sphere(pos, sigma=sigma, color=color))
        except Exception as e:
            print("Failed to load gaussian file:", e)
    else:
        for i in range(args.gaussian):
            pos = np.random.uniform(-0.5,0.5,size=3).tolist()
            sigma = 0.02 + float(np.random.rand())*0.08
            color = np.random.uniform(0.2,1.0,size=3).tolist()
            geometries.append(make_gaussian_sphere(pos, sigma=sigma, color=color))

    # image quad (temporarily at origin; reposition later)
    img_quad = None
    if args.rgb:
        try:
            img_quad = create_image_quad(args.rgb, width=args.rgb_quad_size, center=(0,0,0), normal=(0,0,1))
            geometries.append(img_quad)
        except Exception as e:
            print("Failed to add image quad:", e)
            img_quad = None

    # compute scene bbox from geometries
    cx, cy, cz, radius = compute_scene_bbox(geometries, mesh_scale=tuple(args.mesh_scale) if args.mesh_scale else None)
    if args.lookat is not None:
        lookat = np.array(args.lookat, dtype=float)
    else:
        lookat = np.array([cx, cy, cz], dtype=float)
    if args.distance is not None:
        cam_dist = float(args.distance)
    else:
        cam_dist = max(0.5, radius * args.dist_mult)
    az_rad = math.radians(float(args.azimuth))
    el_rad = math.radians(float(args.elevation))
    cam_x = lookat[0] + cam_dist * math.cos(el_rad) * math.sin(az_rad)
    cam_y = lookat[1] - cam_dist * math.cos(el_rad) * math.cos(az_rad)
    cam_z = lookat[2] + cam_dist * math.sin(el_rad)
    cam_pos = np.array([cam_x, cam_y, cam_z], dtype=float)
    front = lookat - cam_pos
    front = front / (np.linalg.norm(front) + 1e-12)
    up = np.array([0.0, 0.0, 1.0], dtype=float)

    # ---- hinge visualization (arrow = cylinder + cone) ----
    # if args.hinge_file:
    #     try:
    #         p = Path(args.hinge_file)
    #         if p.exists():
    #             hinge_json = json.loads(p.read_text())
    #             frames = hinge_json.get("frames", [])
    #             chosen_frame = None
    #             if args.hinge_frame is not None:
    #                 for fr in frames:
    #                     if int(fr.get("frame_index", -1)) == int(args.hinge_frame):
    #                         chosen_frame = fr
    #                         break
    #             if chosen_frame is None and len(frames) > 0:
    #                 chosen_frame = frames[0]
    #             if chosen_frame is None:
    #                 print("No frames found in hinge file.")
    #             else:
    #                 hinges = chosen_frame.get("hinges", [])
    #                 for h in hinges:
    #                     p0 = h.get("start_3d") or h.get("start") or None
    #                     p1 = h.get("end_3d") or h.get("end") or None
    #                     if p0 is None or p1 is None:
    #                         continue
    #                     try:
    #                         arrow_mesh = make_mesh_arrow(p0, p1,
    #                                                      shaft_radius=args.hinge_radius,
    #                                                      tip_radius=args.hinge_radius * 1.8,
    #                                                      tip_length_frac=args.hinge_tip_scale,
    #                                                      resolution=20,
    #                                                      color=(1.0, 0.0, 0.0))
    #                         geometries.append(arrow_mesh)
    #                     except Exception as e:
    #                         print("Failed to create arrow mesh for hinge:", e)
    #                 print(f"Added {len(hinges)} hinge arrows from {args.hinge_file} (frame {chosen_frame.get('frame_index', 'N/A')})")
    #         else:
    #             print("Hinge file not found:", args.hinge_file)
    #     except Exception as e:
    #         print("Failed to load hinge file:", e)

    if args.hinge_file:
        try:
            p = Path(args.hinge_file)
            if p.exists():
                hinge_json = json.loads(p.read_text())
                frames = hinge_json.get("frames", [])
                total = 0
                for chosen_frame in frames:
                    hinges = chosen_frame.get("hinges", [])
                    for h in hinges:
                        p0 = h.get("start_3d") or h.get("start")
                        p1 = h.get("end_3d") or h.get("end")
                        if p0 is None or p1 is None:
                            continue
                        try:
                            arrow_mesh = make_mesh_arrow(p0, p1,
                                                        shaft_radius=args.hinge_radius,
                                                        tip_radius=args.hinge_radius * 1.8,
                                                        tip_length_frac=args.hinge_tip_scale,
                                                        resolution=20,
                                                        color=(1.0, 0.0, 0.0))
                            geometries.append(arrow_mesh)
                            total += 1
                        except Exception as e:
                            print("Failed to create arrow mesh for hinge:", e)
                print(f"Added {total} hinge arrows from {args.hinge_file}")
            else:
                print("Hinge file not found:", args.hinge_file)
        except Exception as e:
            print("Failed to load hinge file:", e)


    # position image quad (if present) so it faces the camera
    if img_quad is not None:
        quad_center = lookat + (cam_pos - lookat) * 0.4
        normal = (cam_pos - quad_center)
        normal = normal / (np.linalg.norm(normal) + 1e-12)
        try:
            geometries.remove(img_quad)
        except Exception:
            pass
        try:
            img_quad = create_image_quad(args.rgb, width=args.rgb_quad_size, center=quad_center.tolist(), normal=normal.tolist())
            geometries.append(img_quad)
        except Exception:
            pass

    # Visualizer
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="o3d_viewer", width=1280, height=720)
    for g in geometries:
        try:
            vis.add_geometry(g)
        except Exception as e:
            print("Warning: failed to add geometry to visualizer:", e)

    ctr = vis.get_view_control()
    ctr.set_lookat(lookat.tolist())
    ctr.set_front(front.tolist())
    ctr.set_up(up.tolist())

    zoom = 0.7 * (1.0 / (cam_dist + 1e-6))
    zoom = float(max(0.03, min(2.0, zoom*3.0)))
    ctr.set_zoom(zoom)

    opt = vis.get_render_option()
    opt.point_size = float(args.point_size)
    opt.show_coordinate_frame = False
    opt.background_color = np.asarray([0.05, 0.05, 0.05])

    _initial_params = ctr.convert_to_pinhole_camera_parameters()
    width = _initial_params.intrinsic.width
    height = _initial_params.intrinsic.height
    _last_print = 0.0

    def print_camera_info(vis):
        nonlocal _last_print
        now = time.time()
        if now - _last_print < 0.5:
            return True
        ctr = vis.get_view_control()
        params = ctr.convert_to_pinhole_camera_parameters()
        extr = params.extrinsic
        R = extr[:3, :3]
        t = extr[:3, 3]
        cam_pos_local = -R.T @ t
        try:
            lookat_world = np.array(ctr.get_lookat())
        except Exception:
            lookat_world = np.array(lookat)
        fx = float(params.intrinsic.intrinsic_matrix[0, 0])
        fy = float(params.intrinsic.intrinsic_matrix[1, 1])
        w = params.intrinsic.width
        h = params.intrinsic.height
        fov_x_intr = math.degrees(2 * math.atan(w / (2 * fx)))
        fov_y_intr = math.degrees(2 * math.atan(h / (2 * fy)))
        dist = float(np.linalg.norm(cam_pos_local - lookat_world))
        eff_fov_h = compute_effective_fov(params, cam_pos_local, lookat_world, radius, frac=1.0)
        print(f"[CAM] pos={cam_pos_local.tolist()}, dist={dist:.3f}, "
              f"intrinsicFOV=(h={fov_x_intr:.2f}°, v={fov_y_intr:.2f}°), "
              f"effective_hFOV={eff_fov_h:.2f}°")
        _last_print = now
        return True

    vis.register_animation_callback(print_camera_info)
    vis.run()
    vis.destroy_window()

if __name__ == "__main__":
    main()
