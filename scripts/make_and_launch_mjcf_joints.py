#!/usr/bin/env python3
"""
make_and_launch_mjcf_fixed.py

Like make_and_launch_mjcf.py but validates/fixes OBJ meshes before writing MJCF and launching.
Also: can create joints based on a CSV where nearest1 is the child and nearest2 is the parent,
and (optionally) emit actuators for those joints.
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
import csv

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

def compute_min_z(mesh_files, mesh_scale=None):
    """
    Compute the minimum Z coordinate across a list of OBJ files.

    mesh_files: iterable of Path objects pointing to OBJ files (fixed files).
    mesh_scale: optional tuple (sx,sy,sz) applied to vertices before computing min.
    Returns a float (min z). Raises RuntimeError if no vertices found.
    """
    min_z = None
    sx = sy = sz = 1.0
    if mesh_scale is not None:
        sx, sy, sz = mesh_scale

    for mesh in mesh_files:
        try:
            parsed = list(parse_obj_vertices_faces(mesh))
        except Exception:
            # skip unreadable files but warn
            print(f"  Warning: failed to parse {mesh}; skipping for floor height computation.")
            continue

        # find the "verts" item
        for p in parsed:
            if p[0] == "verts":
                verts = p[1]
                for v in verts:
                    z = v[2] * sz
                    if min_z is None or z < min_z:
                        min_z = z
                break

    if min_z is None:
        # no vertices found in any mesh; safe fallback to 0.0
        raise RuntimeError("No vertices found in meshes when computing floor height.")
    return float(min_z)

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

# ----------------- Joints CSV parsing -----------------
def _try_parse_float(s):
    try:
        return float(s)
    except Exception:
        return None

def _truthy(s):
    if s is None:
        return False
    s = str(s).strip().lower()
    return s in ("1", "true", "yes", "y", "t")

def parse_joints_csv(csv_path):
    """
    Parse CSV and return a mapping child_stem -> dict(parent=parent_stem, type=..., axis=..., anchor=...,
    actuate=bool, actuator_type='motor'|'position', ctrl_min, ctrl_max, gear, kp, kd)
    Expects CSV columns 'nearest1' (child) and 'nearest2' (parent). Other optional columns:
      - 'type' (e.g. 'hinge' default),
      - 'axis' (string: "x y z"),
      - 'anchor' (string: "x y z") OR numeric columns 'center_x','center_y','center_z' (preferred).
      - 'actuate' (truthy -> create actuator)
      - 'actuator_type' ('motor' or 'position')
      - 'ctrl_min', 'ctrl_max', 'gear', 'kp', 'kd'
    """
    mapping = {}
    try:
        with open(csv_path, newline='') as cf:
            reader = csv.DictReader(cf)
            if not reader.fieldnames:
                return mapping
            for row in reader:
                # case-insensitive access
                row_l = {k.lower(): (v.strip() if v is not None else "") for k, v in row.items()}
                child_raw = row_l.get('nearest1') or row_l.get('child') or ''
                parent_raw = row_l.get('nearest2') or row_l.get('parent') or ''
                if not child_raw:
                    continue
                child = Path(child_raw).stem
                parent = Path(parent_raw).stem if parent_raw else ''
                joint_type = (row_l.get('type') or 'hinge').strip() or 'hinge'
                axis = (row_l.get('axis') or '').strip()
                # prefer numeric center_x/y/z if available
                cx = _try_parse_float(row_l.get('center_x', '')) if 'center_x' in row_l else None
                cy = _try_parse_float(row_l.get('center_y', '')) if 'center_y' in row_l else None
                cz = _try_parse_float(row_l.get('center_z', '')) if 'center_z' in row_l else None
                anchor_text = (row_l.get('anchor') or '').strip()
                anchor = ''
                if cx is not None and cy is not None and cz is not None:
                    anchor = f"{cx} {cy} {cz}"
                elif anchor_text:
                    anchor = anchor_text
                # actuators
                actuate = _truthy(row_l.get('actuate', '')) if 'actuate' in row_l else False
                actuator_type = (row_l.get('actuator_type') or 'motor').strip() or 'motor'
                ctrl_min = _try_parse_float(row_l.get('ctrl_min', '')) if 'ctrl_min' in row_l else None
                ctrl_max = _try_parse_float(row_l.get('ctrl_max', '')) if 'ctrl_max' in row_l else None
                gear = _try_parse_float(row_l.get('gear', '')) if 'gear' in row_l else None
                kp = _try_parse_float(row_l.get('kp', '')) if 'kp' in row_l else None
                kd = _try_parse_float(row_l.get('kd', '')) if 'kd' in row_l else None

                mapping[child] = {
                    'parent': parent,
                    'type': joint_type,
                    'axis': axis,
                    'anchor': anchor,
                    'actuate': actuate,
                    'actuator_type': actuator_type,
                    'ctrl_min': ctrl_min,
                    'ctrl_max': ctrl_max,
                    'gear': gear,
                    'kp': kp,
                    'kd': kd
                }
    except Exception as e:
        print(f"Warning: failed to parse joints CSV {csv_path}: {e}")
    return mapping

def compute_scene_bbox(mesh_files, mesh_scale=None):
    """
    Compute axis-aligned bounding box across mesh_files.

    Returns (center_x, center_y, center_z, radius) where radius is the max distance
    from the center to any vertex (used to size the camera distance).
    Applies mesh_scale (sx,sy,sz) to vertex coords if provided.
    Raises RuntimeError if no vertices found.
    """
    min_x = min_y = min_z = None
    max_x = max_y = max_z = None
    sx = sy = sz = 1.0
    if mesh_scale is not None:
        sx, sy, sz = mesh_scale

    for mesh in mesh_files:
        try:
            parsed = list(parse_obj_vertices_faces(mesh))
        except Exception:
            print(f"  Warning: failed to parse {mesh}; skipping for bbox computation.")
            continue

        for p in parsed:
            if p[0] == "verts":
                for (x0, y0, z0) in p[1]:
                    x = x0 * sx
                    y = y0 * sy
                    z = z0 * sz
                    if min_x is None:
                        min_x = max_x = x
                        min_y = max_y = y
                        min_z = max_z = z
                    else:
                        if x < min_x: min_x = x
                        if x > max_x: max_x = x
                        if y < min_y: min_y = y
                        if y > max_y: max_y = y
                        if z < min_z: min_z = z
                        if z > max_z: max_z = z
                break

    if min_x is None:
        raise RuntimeError("No vertices found in meshes when computing scene bbox.")

    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    cz = 0.5 * (min_z + max_z)

    # radius: max distance from center to any bbox corner (conservative)
    dx = max(abs(max_x - cx), abs(min_x - cx))
    dy = max(abs(max_y - cy), abs(min_y - cy))
    dz = max(abs(max_z - cz), abs(min_z - cz))
    radius = math.sqrt(dx*dx + dy*dy + dz*dz)

    return (cx, cy, cz, radius)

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
                  batch_json_path=None,
                  joints_csv=None,
                  actuate=False):
    """
    Generates MJCF scene.

    If batch_json_path is provided, this function attempts to read "avg_color" per object
    and use that as the RGBA for the corresponding mesh.

    If joints_csv is provided, create joints between child (nearest1) and parent (nearest2).
    If actuate==True or a joints CSV entry has actuate=True, actuators will be emitted for the corresponding joint.
    """
    out_xml_path = Path(out_xml_path)
    assets_lines = []
    world_lines = []
    actuator_entries = []
    visual_lines = [
        "  <visual>",
        # disable shadows; tune znear/zfar as needed for camera/render quality
        '    <quality shadowsize="0"/>',
        '    <map znear="0.01" zfar="50"/>',
        # optional headlight ambient/diffuse to raise baseline brightness
        '    <headlight ambient="0.4 0.4 0.4" diffuse="0.9 0.9 0.9"/>',
        '    <global fovy="89.16" offwidth="1280" offheight="720" azimuth="-150" elevation="-40"/>',
        "  </visual>",
    ]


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

    # --- Load joints CSV mapping if provided ---
    joints_map = {}
    if joints_csv:
        jc = Path(joints_csv)
        if jc.exists():
            joints_map = parse_joints_csv(jc)
            print(f"Loaded {len(joints_map)} joint mappings from {joints_csv}")
        else:
            print(f"joints_csv provided but file not found: {joints_csv}")

    # Map object type -> count for numbering
    type_counts = defaultdict(int)
    # map stem -> mesh Path and name
    mesh_by_stem = {}
    mesh_name_map = {}

    for mesh in mesh_files:
        stem = mesh.stem
        obj_type = _extract_object_type(stem)
        obj_type = re.sub(r'[^0-9A-Za-z_]', '_', obj_type)
        count = type_counts[obj_type]
        type_counts[obj_type] += 1
        mesh_short = f"{obj_type}_{count:02d}"
        mesh_by_stem[stem] = mesh
        mesh_name_map[stem] = mesh_short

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

    for stem, mesh in mesh_by_stem.items():
        name = mesh_name_map[stem]
        file_path = mesh.as_posix()
        scale_attr = ""
        if mesh_scale is not None:
            sx, sy, sz = mesh_scale
            scale_attr = f' scale="{sx} {sy} {sz}"'
        assets_lines.append(f'    <mesh name="{name}" file="{file_path}"{scale_attr}/>')
    assets_lines.append("  </asset>")

    # We'll build a parent->children tree for bodies if joint CSV is provided; but to keep behavior predictable,
    # we create a body for each mesh (instead of top-level geoms) so joints can be nested/attached.
    parent_of = {}
    children_of = defaultdict(list)
    if joints_map:
        for child_stem, info in joints_map.items():
            parent_stem = info.get('parent', '')
            parent_of[child_stem] = parent_stem

    # If a child has parent that is itself a child in mapping, we'll nest accordingly. For any mesh not in map, parent is root (world).
    for stem in mesh_by_stem.keys():
        p = parent_of.get(stem, '')
        if p and p in mesh_by_stem:
            children_of[p].append(stem)
        else:
            # attach to world root
            children_of[None].append(stem)

    # prepare color RNG
    rng = None
    if color_seed is not None:
        try:
            seed_int = int(color_seed)
        except Exception:
            seed_int = abs(hash(str(color_seed))) % (2**32)
        rng = random.Random(seed_int)

    # Keep track of joint names we created (child_stem -> joint_name)
    created_joint_names = {}

    # helper: produce the XML for a body and recursively its children
    def emit_body_recursive(stem, depth=1):
        """
        Emit the <body> XML for mesh with given stem, including geom and nested children bodies.
        If a joints_map entry exists for this child, emit the joint inside the child body (connecting to the parent owner).
        """
        indent = "  " * depth
        name = mesh_name_map[stem]
        body_name = f"{name}_body"
        geom_name = f"{name}_geom"
        joint_name_free = f"{name}_freejoint"
        # start body
        lines = []
        lines.append(f'{indent}<body name="{body_name}" pos="0 0 0">')
        # if dynamic is set, add free joint for the body
        if dynamic:
            lines.append(f'{indent}  <joint type="free" name="{joint_name_free}"/>')

        # choose color for this mesh
        chosen_source = "default"
        if stem in avg_colors:
            r, g, b = avg_colors[stem]
            a = float(default_rgba[3])
            rgba_t = (r, g, b, a)
            chosen_source = "batch_avg_color"
        else:
            # fallback stems
            fallback_stem = stem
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
                if color_mode == "none":
                    rgba_t = default_rgba
                    chosen_source = "default"
                elif color_mode == "cycle":
                    # simple deterministic cycle by index of stem in sorted keys
                    all_stems = sorted(mesh_by_stem.keys())
                    i = all_stems.index(stem)
                    hue = float(i) / max(1, len(all_stems))
                    r, g, b = hsv_to_rgb(hue, 0.7, 0.95)
                    rgba_t = (r, g, b, float(default_rgba[3]))
                    chosen_source = "cycle"
                elif color_mode == "random":
                    if rng is None:
                        rng_local = random.Random()
                    else:
                        rng_local = rng
                    rr = rng_local.random()
                    gg = rng_local.random()
                    bb = rng_local.random()
                    r, g, b = hsv_to_rgb((rr + 0.1) % 1.0, 0.6 + 0.4*rr, 0.7 + 0.3*gg)
                    rgba_t = (r, g, b, float(default_rgba[3]))
                    chosen_source = "random"
                else:
                    rgba_t = default_rgba
                    chosen_source = "default"

        rgba = f"{rgba_t[0]:.3f} {rgba_t[1]:.3f} {rgba_t[2]:.3f} {rgba_t[3]:.3f}"
        contype = ' contype="1" conaffinity="1"' if use_collision else ' contype="0" conaffinity="1"'
        mesh_ref = mesh_name_map[stem]
        # geom inside the body
        lines.append(f'{indent}  <geom type="mesh" name="{geom_name}" mesh="{mesh_ref}" rgba="{rgba}"{contype}/>')

        # if there is a joint mapping that says this body is a child, then emit the joint inside this child body;
        # joints_map keys use CSV child->parent, we only need to emit joint in child body
        if joints_map and stem in joints_map:
            info = joints_map[stem]
            jtype = info.get('type', 'hinge') or 'hinge'
            axis = info.get('axis', '') or ''
            anchor = info.get('anchor', '') or ''
            parent_name = info.get('parent') or 'world'
            # create a unique joint name
            joint_local_name = f"{mesh_ref}_to_{parent_name}_joint"
            # ensure uniqueness if duplicates appear
            ndup = 1
            base_name = joint_local_name
            while joint_local_name in created_joint_names.values():
                ndup += 1
                joint_local_name = f"{base_name}_{ndup}"
            created_joint_names[stem] = joint_local_name

            jparts = [f'{indent}  <joint type="{jtype}" name="{joint_local_name}"']
            if axis:
                jparts.append(f' axis="{axis}"')
            if anchor:
                jparts.append(f' pos="{anchor}"')
            jparts.append('/>')
            lines.append("".join(jparts))
            chosen_source = f"joint_spec ({jtype})"

        # emit children bodies recursively
        for child in sorted(children_of.get(stem, [])):
            lines += emit_body_recursive(child, depth=depth+1)

        lines.append(f'{indent}</body>')
        # print debug info
        print(f"{mesh_by_stem[stem].name}: color_source={chosen_source}, rgba={rgba}")
        return lines

    # Emit top-level worldbody. For each stem attached to world (children_of[None]) we emit bodies recursively.
    world_lines.append("  <worldbody>")
    # world_lines.append('<quality shadowsize="0" />')

    # insert lighting (three-point)
    world_lines.append('    <light name="key" pos="0 -2 50000" dir="0 0 -1" directional="false" '
                    'ambient="0.15 0.15 0.15" diffuse="0.5 0.5 0.5" specular="0.2 0.2 0.2"/>')
    # world_lines.append('    <light name="fill" pos="1.5 1 1" dir="0 0 -1" directional="false" '
    #                 'ambient="0.3 0.3 0.3" diffuse="0.5 0.5 0.5" specular="0.05 0.05 0.05"/>')
    # world_lines.append('    <light name="back" pos="0 0 4" dir="0 0 -1" directional="true" '
    #                 'ambient="0.02 0.02 0.02" diffuse="0.5 0.4 0.4" specular="0.1 0.1 0.1"/>')

    for top in sorted(children_of.get(None, [])):
        world_lines += emit_body_recursive(top, depth=2)

    # --- Floor: single textured plane (checker) ---
    if add_floor:
        if floor_grid:
            print("Warning: --grid-floor is deprecated/ignored. Using single textured plane instead.")
        fx, fy = floor_size
        fr, fg, fb, fa = floor_rgba
        px, py, pz = floor_pos

        # material "gridplane" is added to assets when add_floor==True
        cont = ' contype="1" conaffinity="1"' if use_collision else ' contype="1" conaffinity="1"'
        world_lines.append(
            f'    <geom name="ground" type="plane" pos="{px:.6f} {py:.6f} {pz:.6f}" '
            f'size="{fx} {fy} 0.1" material="gridplane" rgba="{fr:.3f} {fg:.3f} {fb:.3f} {fa:.3f}"{cont}/>'
        )

    world_lines.append("  </worldbody>")

    # --- Actuator block (if requested) ---
    actuator_lines = []
    # Decide whether to create actuators: either global 'actuate' True or per-joint CSV says actuate.
    want_actuators = actuate or any(info.get('actuate') for info in joints_map.values()) if joints_map else actuate

    if want_actuators:
        # For each created joint, look up joints_map entry for that child if present and emit actuator info
        for child_stem, joint_name in created_joint_names.items():
            info = joints_map.get(child_stem, {}) if joints_map else {}
            per_actuate = info.get('actuate', False)
            do_actuate = actuate or per_actuate
            if not do_actuate:
                # skip creating actuator for this joint
                continue
            actuator_type = (info.get('actuator_type') or 'motor').lower()
            gear = info.get('gear') if info.get('gear') is not None else 1.0
            ctrl_min = info.get('ctrl_min')
            ctrl_max = info.get('ctrl_max')
            kp = info.get('kp')
            kd = info.get('kd')

            # default tags:
            if actuator_type == 'position':
                # position actuator
                parts = [f'    <position name="{joint_name}_act" joint="{joint_name}" gear="{float(gear):.6g}"']
                if ctrl_min is not None and ctrl_max is not None:
                    parts.append(f' ctrllimited="true" ctrlrange="{float(ctrl_min):.6g} {float(ctrl_max):.6g}"')
                # optional kp/kd
                if kp is not None:
                    parts.append(f' kp="{float(kp):.6g}"')
                if kd is not None:
                    parts.append(f' kd="{float(kd):.6g}"')
                parts.append('/>')
                actuator_lines.append("".join(parts))
            else:
                # motor actuator
                parts = [f'    <position name="{joint_name}_act" joint="{joint_name}" kp="500" kv="150" ctrlrange="-1.57 1.57"']
                if ctrl_min is not None and ctrl_max is not None:
                    parts.append(f' ctrllimited="true" ctrlrange="{float(ctrl_min):.6g} {float(ctrl_max):.6g}"')
                parts.append('/>')
                actuator_lines.append("".join(parts))

        if actuator_lines:
            actuator_block = ["  <actuator>"] + actuator_lines + ["  </actuator>"]
        else:
            actuator_block = []
    else:
        actuator_block = []

    options_lines = [
        '  <option timestep="0.002" iterations="50"/>',
        '  <size njmax="200000" nconmax="200000"/>'
    ]
        # ----------------------------
    # Compute statistic center/extent/meansize from meshes
    # ----------------------------
    try:
        # compute scene bbox center and radius (uses compute_scene_bbox defined above)
        cx, cy, cz, scene_radius = compute_scene_bbox(mesh_files, mesh_scale=mesh_scale)
        # cx, cy, cz = 2.5, 1.0, -0.7
        # derive extent and meansize from radius with sensible defaults
        # statistic_extent = max(0.1, scene_radius * 2.0)   # cover the full diameter as extent
        statistic_extent = 3.8
        statistic_meansize = max(0.01, scene_radius * 0.25)  # a modest scale for "meansize"
        statistic_line = (f'  <statistic center="{cx:.6f} {cy:.6f} {cz:.6f}" '
                          f'extent="{statistic_extent:.6f}" meansize="{statistic_meansize:.6f}"/>')
        print(f"Computed statistic center: {cx:.6f} {cy:.6f} {cz:.6f} (radius {scene_radius:.6f})")
    except Exception as e:
        # Fallback: use origin if bbox computation failed
        statistic_line = '  <statistic center="0 0 0" extent="1.0" meansize="1.0"/>'
        print(f"Warning: failed to compute statistic center from meshes ({e}); using default statistic.")


    xml_lines = ['<mujoco model="batch_obj_scene">']
    xml_lines.append(statistic_line)
    xml_lines.append("<default> <joint damping='2'/> </default>")
    xml_lines += visual_lines
    xml_lines += assets_lines
    xml_lines += world_lines
    xml_lines += actuator_block
    xml_lines += options_lines
    xml_lines.append("</mujoco>")

    out_xml_path.write_text("\n".join(xml_lines))
    print(f"Wrote MJCF to: {out_xml_path} (assets: {len(mesh_files)}), color_mode={color_mode}, actuators={'yes' if actuator_block else 'no'}")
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
                   default=None,
                   help="Position of the floor geom (default: auto-computed when --floor is used; otherwise none).")
    p.add_argument("--floor-texrepeat", type=float, nargs=2, metavar=("TX","TY"), default=(1.0, 1.0),
                   help="Texture repeat for the checker texture (texrepeat) — two values (tx ty).")
    p.add_argument("--floor-reflectance", type=float, default=0.1,
                   help="Reflectance for material applied to floor (default 0.1).")
    p.add_argument("--batch-json", type=str, default=None,
                   help="Optional path to batch_results.json (loads avg_color per object and uses it for RGBA).")
    p.add_argument("--joints-csv", type=str, default=None,
                   help="Optional path to CSV that maps child (nearest1) to parent (nearest2) to create joints.")
    p.add_argument("--actuate", action="store_true",
                   help="Emit actuators for joints (use CSV per-joint 'actuate' column or this flag to enable all).")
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

    joints_csv = args.joints_csv
    if joints_csv is None:
        candj = mesh_dir / "hinge_matches.csv"
        if candj.exists():
            joints_csv = str(candj)

    # Decide floor_pos: if user passed --floor-pos use it; if user wants a floor
    # but didn't pass --floor-pos, compute from meshes (lowest Z minus 0.02m).
    floor_pos_to_send = None
    if args.floor:
        if args.floor_pos is not None:
            floor_pos_to_send = tuple(args.floor_pos)
        else:
            try:
                # try compute minimum z across fixed_files (respect user mesh scale if any)
                mesh_scale_tuple = tuple(args.scale) if args.scale else None
                min_z = compute_min_z(fixed_files, mesh_scale=mesh_scale_tuple)
                floor_z = float(min_z) - 0.02
                floor_pos_to_send = (0.0, 0.0, floor_z)
                print(f"Auto floor position set to z={floor_z:.6f} (lowest mesh z={min_z:.6f} - 0.02).")
            except Exception as e:
                # fallback: keep floor at z=0 and warn the user
                print(f"Warning: failed to auto-compute floor position ({e}); using z=0.0")
                floor_pos_to_send = (0.0, 0.0, 0.0)
    else:
        # user did not request a floor: keep original default behavior (no floor)
        floor_pos_to_send = tuple(args.floor_pos) if args.floor_pos is not None else (0.0, 0.0, 0.0)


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
        floor_pos=tuple(floor_pos_to_send),
        floor_texrepeat=tuple(args.floor_texrepeat),
        floor_reflectance=args.floor_reflectance,
        batch_json_path=batch_json,
        joints_csv=joints_csv,
        actuate=args.actuate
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
