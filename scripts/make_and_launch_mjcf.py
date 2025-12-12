#!/usr/bin/env python3
"""
make_and_launch_mjcf_fixed.py

Like make_and_launch_mjcf.py but validates/fixes OBJ meshes before writing MJCF and launching.
Fixes include:
 - remove vertices with NaN/Inf
 - remove faces that reference removed verts
 - triangulate n-gons (via trimesh if installed, else fan triangulation)
 - optionally scale extremely large meshes
Fixed files are written to a 'fixed_meshes' subdirectory next to the original mesh dir.

Usage:
    python3 make_and_launch_mjcf.py --mesh-dir /Users/aaronthomas/Downloads/3DGS\ Living\ Room/seg/meshes2 --out /Users/aaronthomas/Downloads/seg/world.xml --fix --color-mode "random"

Options:
  --fix            Attempt fixes for problematic OBJ files (default: enabled).
  --max-abs N      Consider coords > N as "huge" and rescale (default 1e6).
  --backend X      mujoco | mujoco-py | auto | none  (default auto)
  --use-collision  Mark geoms for collision (contype/conaffinity=1)
  --dynamic        Create bodies with free joints instead of static geoms
  --scale sx sy sz Apply scale attribute to all mesh assets
  --rgba r g b a   Default RGBA color for created geoms
"""

from pathlib import Path
import argparse
import sys
import math
import traceback
import tempfile
import shutil
import random
import json
import re
from collections import defaultdict

# Try to import trimesh for robust fixes (optional)
try:
    import trimesh
    TRIMESH_OK = True
except Exception:
    TRIMESH_OK = False

def find_obj_files(mesh_dir):
    p = Path(mesh_dir)
    if not p.exists():
        raise FileNotFoundError(f"mesh_dir not found: {mesh_dir}")
    files = sorted([f for f in p.glob("*.obj") if f.is_file()])
    return files

# ----------------- OBJ validation / fixer utilities -----------------
def parse_obj_vertices_faces(path):
    verts = []
    faces = []
    other_lines = []
    with open(path, "r", errors="ignore") as f:
        for i, line in enumerate(f, start=1):
            if not line:
                continue
            line = line.rstrip("\n")
            if line.startswith("v "):
                parts = line.split()
                if len(parts) < 4:
                    yield ("bad_v_line", i, line)
                    continue
                try:
                    x = float(parts[1])
                    y = float(parts[2])
                    z = float(parts[3])
                    verts.append((x, y, z))
                except Exception:
                    yield ("v_not_float", i, line)
            elif line.startswith("f "):
                toks = line.split()[1:]
                idxs = []
                malformed = False
                for t in toks:
                    if "/" in t:
                        vi = t.split("/")[0]
                    else:
                        vi = t
                    try:
                        vi_int = int(vi)
                        idxs.append(vi_int)
                    except Exception:
                        malformed = True
                        break
                if malformed or len(idxs) == 0:
                    yield ("bad_f_line", i, line)
                else:
                    faces.append(idxs)
            else:
                other_lines.append((i, line))
    yield ("verts", verts)
    yield ("faces", faces)
    yield ("others", other_lines)

def validate_obj(path, max_abs_threshold=1e6):
    issues = []
    try:
        parsed = list(parse_obj_vertices_faces(path))
    except Exception as e:
        return [("parse_exception", str(e))]

    bad_lines = [p for p in parsed if p[0] in ("bad_v_line", "v_not_float", "bad_f_line")]
    for b in bad_lines:
        issues.append(("malformed_line", {"line_no": b[1], "text": b[2], "type": b[0]}))

    verts = []
    faces = []
    for p in parsed:
        if p[0] == "verts":
            verts = p[1]
        elif p[0] == "faces":
            faces = p[1]

    # check finiteness & magnitude
    for vi, v in enumerate(verts, start=1):
        x, y, z = v
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            issues.append(("non_finite_vertex", {"index": vi, "coord": v}))
        if abs(x) > max_abs_threshold or abs(y) > max_abs_threshold or abs(z) > max_abs_threshold:
            issues.append(("huge_vertex", {"index": vi, "coord": v, "threshold": max_abs_threshold}))

    nverts = len(verts)
    for fi, f in enumerate(faces, start=1):
        for idx in f:
            if idx < 0:
                resolved = nverts + 1 + idx
            else:
                resolved = idx
            if resolved < 1 or resolved > nverts:
                issues.append(("face_refs_missing_vertex", {"face_index": fi, "face": f, "resolved_index": resolved}))
        if len(f) < 3:
            issues.append(("degenerate_face", {"face_index": fi, "face": f}))
        if len(f) > 3:
            issues.append(("non_tri_face", {"face_index": fi, "face": f, "n": len(f)}))
    return issues

def fix_obj(path, out_path, rescales_if_too_large=True, max_abs_threshold=1e6):
    """
    Attempt to fix an OBJ and write to out_path. Returns True on success.
    """
    parsed = list(parse_obj_vertices_faces(path))
    bad_lines = [p for p in parsed if p[0] in ("bad_v_line", "v_not_float", "bad_f_line")]
    if bad_lines:
        # we'll skip malformed lines
        pass

    verts = []
    faces = []
    for p in parsed:
        if p[0] == "verts":
            verts = p[1]
        elif p[0] == "faces":
            faces = p[1]

    # filter non-finite verts
    keep = []
    old_to_new = {}
    new_idx = 1
    for old_idx, v in enumerate(verts, start=1):
        x, y, z = v
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            continue
        keep.append((x, y, z))
        old_to_new[old_idx] = new_idx
        new_idx += 1

    if len(keep) == 0:
        raise RuntimeError(f"All vertices removed in {path}; cannot fix")

    # rebuild faces, skip ones referencing removed verts
    new_faces = []
    for f in faces:
        new_f = []
        valid = True
        for idx in f:
            if idx < 0:
                resolved = len(verts) + 1 + idx
            else:
                resolved = idx
            if resolved not in old_to_new:
                valid = False
                break
            new_f.append(old_to_new[resolved])
        if not valid or len(new_f) < 3:
            continue
        new_faces.append(new_f)

    # if no faces remain, write vertices-only OBJ (MuJoCo may still error but we keep going)
    if not new_faces:
        print(f"  Warning: no valid faces remain for {path} after removing bad vertices/faces.")

    # If trimesh is available, prefer it for robust repair + triangulation + scaling
    if TRIMESH_OK:
        try:
            tm = trimesh.Trimesh(vertices=keep, faces=[[i-1 for i in f] for f in new_faces], process=True)
            tm.remove_degenerate_faces()
            tm.remove_duplicate_faces()
            max_abs = float(abs(tm.vertices).max()) if tm.vertices.size else 0.0
            if rescales_if_too_large and max_abs > max_abs_threshold:
                scale = 1.0 / max_abs
                tm.apply_scale(scale)
                print(f"  Scaled mesh by {scale:.6g} because max_abs {max_abs} > {max_abs_threshold}.")
            tm.export(out_path)
            return True
        except Exception as e:
            print("  trimesh repair failed:", e)
            # fall back to manual write

    # Manual write with fan-triangulation for n-gons
    max_abs = max((abs(c) for v in keep for c in v), default=0.0)
    scale = 1.0
    if rescales_if_too_large and max_abs > max_abs_threshold:
        scale = 1.0 / max_abs
        print(f"  Scaling down coordinates by {scale:.6g} (max_abs {max_abs} > {max_abs_threshold})")

    with open(out_path, "w") as fout:
        for v in keep:
            fout.write("v {:.9g} {:.9g} {:.9g}\n".format(v[0]*scale, v[1]*scale, v[2]*scale))
        for f in new_faces:
            if len(f) == 3:
                fout.write("f {} {} {}\n".format(f[0], f[1], f[2]))
            else:
                a = f[0]
                for j in range(1, len(f)-1):
                    fout.write("f {} {} {}\n".format(a, f[j], f[j+1]))
    return True

def hsv_to_rgb(h, s, v):
    """Convert HSV in [0,1] to RGB in [0,1]."""
    if s == 0.0:
        return (v, v, v)
    i = int(h * 6.0)  # sector 0..5
    f = (h * 6.0) - i
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    i = i % 6
    if i == 0:
        r, g, b = v, t, p
    elif i == 1:
        r, g, b = q, v, p
    elif i == 2:
        r, g, b = p, v, t
    elif i == 3:
        r, g, b = p, q, v
    elif i == 4:
        r, g, b = t, p, v
    else:
        r, g, b = v, p, q
    return (r, g, b)

# ----------------- helper: object type extraction -----------------
def _extract_object_type(stem: str) -> str:
    """
    Extracts the object name (like 'stool', 'chair', 'power_outlet')
    from filenames such as:
        segmented_object_1_stool_gaussian_smoothed
    Rules:
      - remove 'segmented', 'object', numeric tokens, and 'gaussian'/'smoothed' suffixes
      - pick the remaining meaningful middle token
    """
    parts = stem.split('_')
    filtered = [
        p for p in parts
        if p and not p.isdigit() and
           p.lower() not in ('segmented', 'object', 'gaussian', 'smoothed', 'mesh', 'fixed')
    ]
    if not filtered:
        return stem
    obj = filtered[-1]
    obj = re.sub(r'[^0-9A-Za-z_]', '_', obj)
    return obj

# ----------------- MJCF generation and launching -----------------
def generate_mjcf(mesh_files, out_xml_path,
                  use_collision=False, dynamic=False,
                  mesh_scale=None, default_rgba=(0.9,0.9,0.9,1.0),
                  color_mode="none", color_seed=None,
                  add_floor=False, floor_size=(5.0,5.0),
                  floor_rgba=(0.5,0.5,0.5,1.0),
                  floor_pos=(0.0,0.0,0.0),
                  floor_grid=False, 
                  floor_texrepeat=(5.0,5.0), floor_reflectance=0.1,
                  batch_json_path=None):
    """
    Generates MJCF scene.

    If batch_json_path is provided, this function attempts to read "avg_color" per object
    and use that as the RGBA for the corresponding mesh. The JSON entries are matched
    by the OBJ stem (preferentially the 'simplify.obj' stem in the JSON, falling back to the 'file' stem).
    """
    out_xml_path = Path(out_xml_path)
    assets_lines = []
    world_lines = []

    # --- Load average colors from batch_results.json if provided ---
    avg_colors = {}  # map: stem -> (r,g,b)
    if batch_json_path is not None:
        try:
            bjp = Path(batch_json_path)
            if bjp.exists():
                with open(bjp, "r") as jf:
                    data = json.load(jf)
                for entry in data:
                    # Prefer the simplify.obj stem (often *_gaussian_smoothed.obj)
                    objpath = None
                    if isinstance(entry.get("simplify"), dict):
                        objpath = entry["simplify"].get("obj", None)
                    if not objpath:
                        objpath = entry.get("file", None)
                    if not objpath:
                        continue
                    s = Path(objpath).stem
                    color = entry.get("avg_color", None)
                    if color and len(color) >= 3:
                        try:
                            r = float(color[0]); g = float(color[1]); b = float(color[2])
                            r = max(0.0, min(1.0, r))
                            g = max(0.0, min(1.0, g))
                            b = max(0.0, min(1.0, b))
                            avg_colors[s] = (r, g, b)
                        except Exception:
                            pass
                print(f"Loaded {len(avg_colors)} average colors from {batch_json_path}")
            else:
                print(f"batch_json_path provided but file not found: {batch_json_path}")
        except Exception as e:
            print(f"Warning: failed to read {batch_json_path} ({e})")

    # Map object type -> count for numbering
    type_counts = defaultdict(int)
    mesh_name_map = {}

    for mesh in mesh_files:
        obj_type = _extract_object_type(mesh.stem)
        obj_type = re.sub(r'[^0-9A-Za-z_]', '_', obj_type)
        count = type_counts[obj_type]
        type_counts[obj_type] += 1
        mesh_short = f"{obj_type}_{count:02d}"
        mesh_name_map[mesh] = mesh_short

    # --- asset section ---
    assets_lines.append("  <asset>")
    # if we will add a floor, inject the checker texture + material
    if add_floor:
        # default checker colors kept as before; you can extend CLI if you want to change them
        assets_lines.append(
            '    <texture name="grid" type="2d" builtin="checker" width="512" height="512"'
            ' rgb1="0.9 0.9 0.9" rgb2="0.7 0.7 0.7"/>'
        )
        tx, ty = floor_texrepeat
        assets_lines.append(
            f'    <material name="gridplane" texture="grid" texrepeat="{tx:.6g} {ty:.6g}" reflectance="{float(floor_reflectance):.3f}"/>'
        )

    for mesh in mesh_files:
        name = mesh_name_map[mesh]
        file_path = mesh.as_posix()
        scale_attr = ""
        if mesh_scale is not None:
            sx, sy, sz = mesh_scale
            scale_attr = f' scale="{sx} {sy} {sz}"'
        assets_lines.append(f'    <mesh name="{name}" file="{file_path}"{scale_attr}/>')
    assets_lines.append("  </asset>")

    world_lines.append("  <worldbody>")

    # deterministic color seed
    rng = None
    if color_seed is not None:
        try:
            seed_int = int(color_seed)
        except Exception:
            seed_int = abs(hash(str(color_seed))) % (2**32)
        rng = random.Random(seed_int)

    n = len(mesh_files)
    for i, mesh in enumerate(mesh_files):
        name = mesh_name_map[mesh]
        body_name = f"{name}_body"
        geom_name = f"{name}_geom"
        joint_name = f"{name}_joint"

        # try to match by mesh.stem exactly to avg_colors
        chosen_source = "default"
        if mesh.stem in avg_colors:
            r, g, b = avg_colors[mesh.stem]
            a = float(default_rgba[3])
            rgba_t = (r, g, b, a)
            chosen_source = "batch_avg_color"
        else:
            # Also try some fallbacks: strip common suffixes like "_gaussian_smoothed" or "_gaussian"
            fallback_stem = mesh.stem
            for suf in ("_gaussian_smoothed", "_gaussian", "_smoothed"):
                if fallback_stem.endswith(suf):
                    fallback_candidate = fallback_stem[: -len(suf)]
                    if fallback_candidate in avg_colors:
                        r, g, b = avg_colors[fallback_candidate]
                        a = float(default_rgba[3])
                        rgba_t = (r, g, b, a)
                        chosen_source = f"batch_avg_color ({fallback_candidate})"
                        break
            else:
                # no JSON color found -> use color_mode
                if color_mode == "none":
                    rgba_t = default_rgba
                    chosen_source = "default"
                elif color_mode == "cycle":
                    hue = float(i) / max(1, n)
                    r, g, b = hsv_to_rgb(hue, 0.7, 0.95)
                    rgba_t = (r, g, b, float(default_rgba[3]))
                    chosen_source = "cycle"
                elif color_mode == "random":
                    if rng is None:
                        rng = random.Random()
                    rr = rng.random()
                    gg = rng.random()
                    bb = rng.random()
                    r, g, b = hsv_to_rgb((rr + 0.1) % 1.0, 0.6 + 0.4*rr, 0.7 + 0.3*gg)
                    rgba_t = (r, g, b, float(default_rgba[3]))
                    chosen_source = "random"
                else:
                    rgba_t = default_rgba
                    chosen_source = "default"

        rgba = f"{rgba_t[0]:.3f} {rgba_t[1]:.3f} {rgba_t[2]:.3f} {rgba_t[3]:.3f}"
        contype = ' contype="1" conaffinity="1"' if use_collision else ' contype="0" conaffinity="1"'

        # add geom/body lines
        if dynamic:
            world_lines.append(f'    <body name="{body_name}" pos="0 0 0">')
            world_lines.append(f'      <joint type="free" name="{joint_name}"/>')
            world_lines.append(f'      <geom type="mesh" name="{geom_name}" mesh="{name}" rgba="{rgba}"{contype}/>') 
            world_lines.append(f'    </body>')
        else:
            world_lines.append(f'    <geom type="mesh" name="{geom_name}" mesh="{name}" rgba="{rgba}"{contype}/>')

        # print info for debugging / user feedback
        print(f"{mesh.name}: color_source={chosen_source}, rgba={rgba}")

    # --- Floor: single textured plane (checker) ---
    if add_floor:
        if floor_grid:
            print("Warning: --grid-floor is deprecated/ignored. Using single textured plane instead.")
        fx, fy = floor_size
        fr, fg, fb, fa = floor_rgba
        px, py, pz = floor_pos

        # material "gridplane" is added to assets when add_floor==True
        cont = ' contype="1" conaffinity="1"' if use_collision else ' contype="1" conaffinity="1"'
        # we include rgba so user can tint the material if they wish; material still provides texture
        world_lines.append(
            f'    <geom name="ground" type="plane" pos="{px:.6f} {py:.6f} {pz:.6f}" '
            f'size="{fx} {fy} 0.1" material="gridplane" rgba="{fr:.3f} {fg:.3f} {fb:.3f} {fa:.3f}"{cont}/>'
        )

    world_lines.append("  </worldbody>")

    options_lines = [
        '  <option timestep="0.002" iterations="50"/>',
        '  <size njmax="200000" nconmax="200000"/>'
    ]

    xml_lines = ['<mujoco model="batch_obj_scene">']
    xml_lines.append("<default> <joint damping='2'/> </default>")
    xml_lines += assets_lines
    xml_lines += world_lines
    xml_lines += options_lines
    xml_lines.append("</mujoco>")

    out_xml_path.write_text("\n".join(xml_lines))
    print(f"Wrote MJCF to: {out_xml_path} (assets: {len(mesh_files)}), color_mode={color_mode}, floor_grid={floor_grid}")
    return out_xml_path

def try_launch_with_mujoco(xml_path):
    try:
        import mujoco
        from mujoco.viewer import launch
    except Exception as e:
        print("New 'mujoco' bindings not available:", e)
        return False

    print("Launching with new 'mujoco' bindings...")
    try:
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        data = mujoco.MjData(model)
        launch(model, data)
    except Exception as e:
        print("New mujoco launch failed:", e)
        return False
    return True

def try_launch_with_mujoco_py(xml_path):
    try:
        from mujoco_py import load_model_from_path, MjSim, MjViewer
    except Exception as e:
        print("mujoco-py not available:", e)
        return False
    print("Launching with mujoco-py...")
    try:
        model = load_model_from_path(str(xml_path))
        sim = MjSim(model)
        viewer = MjViewer(sim)
        while True:
            sim.step()
            viewer.render()
    except Exception as e:
        print("mujoco-py launch failed:", e)
        return False
    return True

# ----------------- Main flow -----------------
def main():
    p = argparse.ArgumentParser(description="Generate MuJoCo MJCF scene from a directory of .obj meshes (validate & fix).")
    p.add_argument("--mesh-dir", "-m", required=True, help="Directory containing .obj files")
    p.add_argument("--out", "-o", default="scene_all.xml", help="Output MJCF path")
    p.add_argument("--backend", choices=["mujoco", "mujoco-py", "auto", "none"], default="auto",
                   help="Which Python backend to use for launching. 'auto' tries mujoco then mujoco-py. 'none' writes XML only.")
    p.add_argument("--fix", action="store_true", help="Attempt to fix files (writes to fixed_meshes/)")
    p.add_argument("--max-abs", type=float, default=1e6, help="Threshold for huge coordinates (suggest 1e3..1e6)")
    p.add_argument("--use-collision", action="store_true", help="Mark geoms for collision (contype/conaffinity=1). Expensive.")
    p.add_argument("--dynamic", action="store_true", help="Create dynamic bodies with free joints instead of static geoms.")
    p.add_argument("--scale", type=float, nargs=3, metavar=("SX","SY","SZ"), help="Optional mesh scale to apply to all meshes.")
    p.add_argument("--rgba", type=float, nargs=4, metavar=("R","G","B","A"), default=(0.9,0.9,0.9,1.0), help="Default RGBA for geoms (visual).")
    p.add_argument("--color-mode", choices=["none", "cycle", "random"], default="none",
                help="Per-object coloring mode: none (default), cycle (even hues), random (seedable).")
    p.add_argument("--color-seed", default=None,
                help="Optional seed for random colors (integer or string). Useful for reproducibility.")
    p.add_argument("--floor", action="store_true",
                   help="Add a flat floor plane at z=0 to the world.")
    p.add_argument("--floor-size", type=float, nargs=2, metavar=("X","Y"), default=(0.0, 0.0),
                   help="Half extents (x,y) of the floor plane in world units (default: 0x0 for infinite plane).")
    p.add_argument("--floor-rgba", type=float, nargs=4, metavar=("R","G","B","A"), default=(0.7,0.7,0.7,1.0),
                   help="RGBA color of the floor (default gray).")
    p.add_argument("--floor-pos", type=float, nargs=3, metavar=("X","Y","Z"),
                   default=(0.0, 0.0, 0.0),
                   help="Position of the floor geom (default 0 0 0).")
    p.add_argument("--floor-texrepeat", type=float, nargs=2, metavar=("TX","TY"), default=(1.0, 1.0),
                   help="Texture repeat for the checker texture (texrepeat) — two values (tx ty).")
    p.add_argument("--floor-reflectance", type=float, default=0.1,
                   help="Reflectance for material applied to floor (default 0.1).")
    
    p.add_argument("--batch-json", type=str, default=None,
                   help="Optional path to batch_results.json (loads avg_color per object and uses it for RGBA).")
    args = p.parse_args()

    mesh_dir = Path(args.mesh_dir)
    if not mesh_dir.exists():
        print("mesh_dir not found:", mesh_dir)
        return 2

    files = find_obj_files(mesh_dir)
    if not files:
        print("No .obj files found in", mesh_dir)
        return 1

    fixed_dir = mesh_dir / "fixed_meshes"
    fixed_dir.mkdir(parents=True, exist_ok=True)

    fixed_files = []
    problems = {}
    for pth in files:
        try:
            issues = validate_obj(pth, max_abs_threshold=args.max_abs)
            if issues:
                problems[pth] = issues
                print(f"[ISSUES] {pth.name}: {len(issues)} problems (showing up to 3):")
                for it in issues[:3]:
                    print("   ", it)
                if args.fix:
                    out_p = fixed_dir / pth.name
                    try:
                        ok = fix_obj(pth, out_p, rescales_if_too_large=True, max_abs_threshold=args.max_abs)
                        if ok:
                            print("  Fixed ->", out_p.name)
                            fixed_files.append(out_p)
                        else:
                            print("  Fix attempted but reported failure for", pth.name)
                    except Exception as e:
                        print("  Fix failed for", pth, ":", e)
                else:
                    print("  (use --fix to attempt automated repair)")
            else:
                # copy a clean file into fixed_dir for uniformity
                out_p = fixed_dir / pth.name
                shutil.copy2(pth, out_p)
                fixed_files.append(out_p)
                print(f"[OK] {pth.name} -> copied to fixed_meshes/")
        except Exception as e:
            print("Error validating", pth, ":", e)
            problems[pth] = [("validate_exception", str(e))]
            if args.fix:
                try:
                    out_p = fixed_dir / pth.name
                    shutil.copy2(pth, out_p)
                    fixed_files.append(out_p)
                    print("  Copied original to fixed_meshes despite validation error (manual inspect recommended).")
                except Exception:
                    pass

    if not fixed_files:
        print("No fixed files produced; aborting MJCF generation.")
        return 3

    # generate MJCF using fixed_files
    out_xml = Path(args.out)
    batch_json = args.batch_json
    # If user didn't pass --batch-json, try common locations (mesh_dir / mesh_dir.parent)
    if batch_json is None:
        cand1 = mesh_dir / "batch_results.json"
        cand2 = mesh_dir.parent / "batch_results.json"
        if cand1.exists():
            batch_json = str(cand1)
        elif cand2.exists():
            batch_json = str(cand2)
        else:
            batch_json = None

    generate_mjcf(
        fixed_files, out_xml,
        use_collision=args.use_collision,
        dynamic=args.dynamic,
        mesh_scale=tuple(args.scale) if args.scale else None,
        default_rgba=tuple(args.rgba),
        color_mode=args.color_mode,
        color_seed=args.color_seed,
        add_floor=args.floor,
        floor_size=tuple(args.floor_size),
        floor_rgba=tuple(args.floor_rgba),
        floor_pos=tuple(args.floor_pos),
        floor_texrepeat=tuple(args.floor_texrepeat),
        floor_reflectance=args.floor_reflectance,
        batch_json_path=batch_json
    )


    backend = args.backend
    if backend == "auto":
        launched = try_launch_with_mujoco(out_xml)
        if not launched:
            launched = try_launch_with_mujoco_py(out_xml)
            if not launched:
                print("No compatible MuJoCo Python backend available or both failed. XML created but not launched.")
    elif backend == "mujoco":
        if not try_launch_with_mujoco(out_xml):
            print("Failed to launch with mujoco.")
    elif backend == "mujoco-py":
        if not try_launch_with_mujoco_py(out_xml):
            print("Failed to launch with mujoco-py.")
    else:
        print("XML generated; not launching (backend=none).")

    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Interrupted by user.")