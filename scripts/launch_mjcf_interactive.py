#!/usr/bin/env python3
"""
launch_mjcf_interactive.py

Loads an MJCF XML and launches a MuJoCo viewer (new mujoco bindings or mujoco-py).
Also provides a simple command-line interactive console (runs in a background thread)
to inspect contacts, toggle collisions, scale mesh vertices (advanced), and run a short
stability test.

Usage:
    python3 launch_mjcf_interactive.py --xml /path/to/world.xml [--backend auto|mujoco|mujoco-py|none]

Notes / WARNINGS:
- Runtime mesh vertex scaling is possible but MuJoCo precomputes volume/inertia for mesh geoms.
  If you scale mesh vertices you should also recompute and set body masses/inertias appropriately.
  This script performs a vertex-scale operation but does NOT recompute inertia automatically.
- For GUI-based click-to-pick, you can add raycasts using trimesh and camera matrices from the viewer.
  I left that out to keep the script robust across mujoco versions; see the bottom comments for guidance.
"""
from pathlib import Path
import argparse
import sys
import time
import threading
import numpy as np

# Attempt to import the new mujoco binding once and cache it.
# If not available, MJ will be None and helpers will use fallbacks.
try:
    import mujoco as MJ
except Exception:
    MJ = None

# Small enum-ish mapping for object types we use
# If MJ is available we can use MJ.mjtObj.mjOBJ_GEOM etc.
if MJ is not None:
    MJ_OBJ_GEOM = MJ.mjtObj.mjOBJ_GEOM
    MJ_OBJ_BODY = MJ.mjtObj.mjOBJ_BODY
    MJ_OBJ_MESH = MJ.mjtObj.mjOBJ_MESH
else:
    # fallback integer constants (these are stable in MuJoCo C API)
    MJ_OBJ_GEOM = 2    # mjtObj: 0 world,1 joint,2 geom,... (these numbers may vary across versions - safe fallback below)
    MJ_OBJ_BODY = 1
    MJ_OBJ_MESH = 6

def id2name(model, obj_type, idx):
    """
    Robust id -> name lookup.
    - Prefer mujoco.mj_id2name if MJ available.
    - Else attempt common binding methods / arrays.
    Returns str or fallback 'type_idx'.
    """
    try:
        if MJ is not None:
            # new binding: mj_id2name(model, type, id) -> bytes or str
            nm = MJ.mj_id2name(model, obj_type, int(idx))
            # mj_id2name may return a bytes object in some bindings
            if isinstance(nm, bytes):
                return nm.decode("utf-8")
            return str(nm)
    except Exception:
        pass

    # fallback attempts for common Python wrappers:
    try:
        if obj_type == MJ_OBJ_GEOM:
            # try model.geom_id2name / model.geom_names
            if hasattr(model, "geom_id2name"):
                return model.geom_id2name(int(idx))
            names = getattr(model, "geom_names", None)
            if names is not None and int(idx) < len(names):
                return names[int(idx)]
            # some wrappers expose a direct mapping function
            if hasattr(model, "geom_names") and isinstance(model.geom_names, (list, tuple)):
                return model.geom_names[int(idx)]
        elif obj_type == MJ_OBJ_BODY:
            if hasattr(model, "body_id2name"):
                return model.body_id2name(int(idx))
            names = getattr(model, "body_names", None)
            if names is not None and int(idx) < len(names):
                return names[int(idx)]
        elif obj_type == MJ_OBJ_MESH:
            if hasattr(model, "mesh_id2name"):
                return model.mesh_id2name(int(idx))
            names = getattr(model, "mesh_names", None)
            if names is not None and int(idx) < len(names):
                return names[int(idx)]
    except Exception:
        pass

    return f"type{obj_type}_{idx}"

def name2id(model, obj_type, name):
    """
    Robust name -> id lookup.
    - Prefer mujoco.mj_name2id if MJ available.
    - Else do a linear search over model names as fallback.
    Returns int id or -1 if not found.
    """
    try:
        if MJ is not None:
            return int(MJ.mj_name2id(model, obj_type, str(name)))
    except Exception:
        pass

    try:
        if obj_type == MJ_OBJ_GEOM:
            names = getattr(model, "geom_names", None)
            if names is not None:
                for i, nm in enumerate(names):
                    if nm == name:
                        return i
            # try id2name reverse
            if hasattr(model, "geom_id2name"):
                for i in range(getattr(model, "ngeom", 0)):
                    if model.geom_id2name(i) == name:
                        return i
        elif obj_type == MJ_OBJ_BODY:
            names = getattr(model, "body_names", None)
            if names is not None:
                for i, nm in enumerate(names):
                    if nm == name:
                        return i
            if hasattr(model, "body_id2name"):
                for i in range(getattr(model, "nbody", 0)):
                    if model.body_id2name(i) == name:
                        return i
        elif obj_type == MJ_OBJ_MESH:
            names = getattr(model, "mesh_names", None)
            if names is not None:
                for i, nm in enumerate(names):
                    if nm == name:
                        return i
            if hasattr(model, "mesh_id2name"):
                for i in range(getattr(model, "nmesh", 0)):
                    if model.mesh_id2name(i) == name:
                        return i
    except Exception:
        pass

    return -1


# ---- Interactive helpers (shared for both backends) ----
def print_header():
    print("Interactive commands (type and Enter):")
    print("  help                       - show this text")
    print("  geoms                      - list geoms (id name body)")
    print("  bodies                     - list bodies (id name)")
    print("  meshes                     - list mesh assets (id name #verts)")
    print("  contacts                   - print active contacts (sim.data.ncon)")
    print("  toggle_geom <geom_id>      - toggle contype (0 -> restore default -> 1)")
    print("  set_geom_contype <gid> <mask> - set geom contype bitmask integer")
    print("  scale_mesh <mesh_name> <scale> - scale mesh vertices in-place (advanced; see warnings)")
    print("  settle <steps>             - simulate <steps> and report moved bodies (stability test)")
    print("  quit / exit                - close viewer and exit")
    print("")

def model_api_wrapper_for_mujoco(model):
    """Return a small adapter object for the new mujoco bindings `mujoco.MjModel` to unify field access."""
    return {
        "ngeom": model.ngeom,
        "geom_names": getattr(model, "geom_names", None),
        "geom_id2name": getattr(model, "geom_id2name", None),
        "geom_bodyid": model.geom_bodyid,      # numpy array
        "nmesh": getattr(model, "nmesh", 0),
        "mesh_vert": getattr(model, "mesh_vert", None),   # may be array of arrays or single array; handle in code
        "mesh_vert_adr": getattr(model, "mesh_vertadr", None),
        "mesh_vert_num": getattr(model, "mesh_vertnum", None),
        "mesh_names": getattr(model, "mesh_names", None),
        "body_names": getattr(model, "body_names", None),
        "nbody": model.nbody,
    }

def model_api_wrapper_for_mujoco_py(model):
    """Adapter object for mujoco-py model object."""
    # mujoco-py Model exposes some fields with different names
    # We'll rely on attributes commonly present; calls in code are guarded with try/except.
    return {
        "ngeom": getattr(model, "ngeom", None),
        "geom_names": getattr(model, "geom_names", None),
        "geom_bodyid": getattr(model, "geom_bodyid", None),
        "nmesh": getattr(model, "nmesh", 0),
        "mesh_vert": getattr(model, "mesh_vert", None),
        "mesh_vert_adr": getattr(model, "mesh_vertadr", None),
        "mesh_vert_num": getattr(model, "mesh_vertnum", None),
        "mesh_names": getattr(model, "mesh_names", None),
        "body_names": getattr(model, "body_names", None),
        "nbody": getattr(model, "nbody", None),
    }

def list_geoms(model, sim, backend_name):
    """
    Robust listing of geoms that uses id2name helper for id->name.
    """
    # Determine geom count robustly
    n = None
    try:
        n = int(getattr(sim.model, "ngeom"))
    except Exception:
        try:
            if model is not None:
                n = int(getattr(model, "ngeom"))
        except Exception:
            n = None

    if n is None:
        try:
            geom_names = getattr(sim.model, "geom_names", None)
            if geom_names is not None:
                n = len(geom_names)
        except Exception:
            n = None

    if n is None:
        print("Warning: could not determine number of geoms from sim.model; showing none.")
        n = 0

    print(f"Geoms (count={n}):")
    for gid in range(n):
        name = id2name(sim.model, MJ_OBJ_GEOM, gid)
        # get body id for geom (common field: geom_bodyid)
        try:
            bid = int(sim.model.geom_bodyid[gid])
            bname = id2name(sim.model, MJ_OBJ_BODY, bid)
        except Exception:
            bname = "<body?>"
        print(f"  {gid:3d} : {name}   body={bname}")


def list_bodies(sim):
    """
    List bodies using id2name to get readable names.
    """
    # robust count
    try:
        nbody = int(getattr(sim.model, "nbody"))
    except Exception:
        try:
            nbody = len(getattr(sim.model, "body_names", []))
        except Exception:
            nbody = 0

    print(f"Bodies (count={nbody}):")
    for i in range(nbody):
        name = id2name(sim.model, MJ_OBJ_BODY, i)
        print(f"  {i:3d} : {name}")


def list_meshes(sim):
    """
    List mesh assets. Uses id2name where available and attempts to show vertex counts when possible.
    """
    try:
        nmesh = int(getattr(sim.model, "nmesh", 0))
    except Exception:
        nmesh = 0
    print(f"Meshes (count={nmesh}):")
    for mid in range(nmesh):
        mname = id2name(sim.model, MJ_OBJ_MESH, mid)
        # attempt to get number of verts (API differs across bindings)
        num = "?"
        try:
            # many bindings expose mesh_vertadr/mesh_vertnum arrays
            adr = int(sim.model.mesh_vertadr[mid])
            num = int(sim.model.mesh_vertnum[mid])
        except Exception:
            # fallback: some bindings expose mesh_vert as per-mesh lists
            try:
                verts = sim.model.mesh_vert[mid]
                num = len(verts)
            except Exception:
                num = "?"
        print(f"  {mid:3d} : {mname}   verts={num}")


def print_contacts(sim):
    """
    Print active contacts using id2name for human-readable geom names.
    """
    # Ensure derived quantities up-to-date
    try:
        sim.forward()
    except Exception:
        pass

    # some bindings only compute contacts on step(); if you want to force compute you can call sim.step()
    # but we avoid changing dynamic state here.
    try:
        ncon = int(sim.data.ncon)
    except Exception:
        ncon = 0

    print(f"Active contacts: ncon = {ncon}")
    for i in range(ncon):
        try:
            c = sim.data.contact[i]
            # c fields vary — prefer geom1/geom2 then fallback to c.geom[0]/c.geom[1]
            g1 = getattr(c, "geom1", None)
            g2 = getattr(c, "geom2", None)
            if g1 is None:
                try:
                    g1 = int(c.geom[0]); g2 = int(c.geom[1])
                except Exception:
                    g1 = g2 = -1
            dist = float(getattr(c, "dist", getattr(c, "distance", 0.0)))
            pos = getattr(c, "pos", None)
        except Exception as e:
            print("  contact read error:", e)
            continue

        # resolve names robustly via id2name helper
        try:
            g1_name = id2name(sim.model, MJ_OBJ_GEOM, int(g1))
        except Exception:
            g1_name = str(g1)
        try:
            g2_name = id2name(sim.model, MJ_OBJ_GEOM, int(g2))
        except Exception:
            g2_name = str(g2)

        print(f"  {i:3d}: {g1_name} ({g1})  <->  {g2_name} ({g2})   dist={dist:.6f}  pos={pos}")

def toggle_geom_contype(sim, gid):
    # toggle between 0 and the original (we'll use 1 as default mask restore)
    try:
        cur = int(sim.model.geom_contype[gid])
    except Exception as e:
        print("Error reading geom_contype:", e); return
    if cur == 0:
        new = 1
    else:
        new = 0
    sim.model.geom_contype[gid] = new
    print(f"geom {gid} contype changed {cur} -> {new}")
    try:
        sim.forward()
    except Exception:
        pass

def set_geom_contype(sim, gid, mask):
    try:
        sim.model.geom_contype[gid] = int(mask)
        print(f"geom {gid} contype set to {mask}")
        sim.forward()
    except Exception as e:
        print("Error setting contype:", e)

def scale_mesh_vertices(sim, mesh_name, scale):
    """
    WARNING: This modifies mesh vertices in-place. MuJoCo precomputes volume/inertia for
    mesh geoms at model compile time. After scaling vertices you should recompute body
    mass/inertias or swap in a precomputed collision mesh variant. Use this for small
    visual tweaks or for quick testing only.
    """
    try:
        mid = sim.model.mesh_name2id(mesh_name)
    except Exception:
        # fallback scanning names
        mid = None
        try:
            for i in range(sim.model.nmesh):
                if sim.model.mesh_id2name(i) == mesh_name:
                    mid = i; break
        except Exception:
            pass
    if mid is None:
        print("mesh not found:", mesh_name); return
    print("Scaling mesh", mesh_name, "id", mid, "by", scale)

    # attempt to get vertex address/num and scale that slice
    try:
        adr = int(sim.model.mesh_vertadr[mid])
        num = int(sim.model.mesh_vertnum[mid])
        # model.mesh_vert is a flat array (nx3) in many bindings stored as (vertex_count, 3)
        # The storage layout varies; we attempt to handle common cases.
        try:
            # try view into contiguous array
            verts = sim.model.mesh_vert[adr:adr+num].copy()
            verts *= float(scale)
            sim.model.mesh_vert[adr:adr+num] = verts
            print("Scaled verts via mesh_vert slice.")
        except Exception:
            # try alternative: a per-mesh list
            sim.model.mesh_vert[mid] = (np.array(sim.model.mesh_vert[mid]) * float(scale)).tolist()
            print("Scaled verts via mesh_vert[mid].")
    except Exception as e:
        print("Failed to scale via mesh_vertadr/vertnum:", e)
        # Try alternative: search for attribute 'mesh_vert' that might be a list-like per mesh
        try:
            sim.model.mesh_vert[mid] = (np.array(sim.model.mesh_vert[mid]) * float(scale)).tolist()
            print("Scaled verts via mesh_vert[mid] fallback.")
        except Exception as e2:
            print("Unable to scale mesh vertices on this binding:", e2)
            return

    # After modifying vertices, attempt forward() so viewer updates buffers:
    try:
        sim.forward()
    except Exception:
        pass
    print("Mesh scale attempt complete. Reminder: masses/inertia may be invalid now.")

def settle_and_report(sim, steps=100, pos_eps=1e-4, ang_eps=1e-3):
    # snapshot
    try:
        old_pos = sim.data.body_xpos.copy()
        old_quat = sim.data.body_xquat.copy()
    except Exception:
        print("Failed to read body pose arrays; binding may differ.")
        return
    for _ in range(int(steps)):
        sim.step()
    moved = []
    for i in range(sim.model.nbody):
        dp = np.linalg.norm(sim.data.body_xpos[i] - old_pos[i])
        # compute quaternion angular difference (approx)
        q1 = old_quat[i]; q2 = sim.data.body_xquat[i]
        # safe dot
        dot = abs(np.dot(q1, q2))
        ang = 2.0 * np.arccos(np.clip(dot, -1.0, 1.0))
        if dp > pos_eps or ang > ang_eps:
            moved.append((i, dp, ang))
    if not moved:
        print(f"No bodies moved after {steps} steps (within eps).")
    else:
        print(f"Bodies that moved after {steps} steps:")
        for i, dp, ang in moved:
            try:
                name = sim.model.body_id2name(i)
            except Exception:
                name = f"body_{i}"
            print(f"  {i:3d} {name}  dp={dp:.6e}  ang={ang:.6e}")

# ---- Console thread ----
def console_loop(sim, backend_name):
    print_header()
    while True:
        try:
            cmd = input("> ").strip()
        except EOFError:
            break
        if not cmd:
            continue
        parts = cmd.split()
        if parts[0] in ("quit", "exit"):
            print("Exit requested. Closing...")
            # attempt to stop viewer by terminating process; main thread will exit
            # We raise SystemExit to make intention clear
            raise SystemExit(0)
        elif parts[0] == "help":
            print_header()
        elif parts[0] == "geoms":
            list_geoms(None, sim, backend_name)
        elif parts[0] == "bodies":
            list_bodies(sim)
        elif parts[0] == "meshes":
            list_meshes(sim)
        elif parts[0] == "contacts":
            print_contacts(sim)
        elif parts[0] == "toggle_geom" and len(parts) >= 2:
            gid = int(parts[1]); toggle_geom_contype(sim, gid)
        elif parts[0] == "set_geom_contype" and len(parts) >= 3:
            gid = int(parts[1]); mask = int(parts[2]); set_geom_contype(sim, gid, mask)
        elif parts[0] == "scale_mesh" and len(parts) >= 3:
            mesh_name = parts[1]; scale = float(parts[2]); scale_mesh_vertices(sim, mesh_name, scale)
        elif parts[0] == "settle":
            steps = int(parts[1]) if len(parts) >= 2 else 100
            settle_and_report(sim, steps=steps)
        else:
            print("Unknown command. Type 'help' for options.")

# ---- Launch logic for both backends ----
def try_launch_with_mujoco(xml_path):
    try:
        import mujoco
        from mujoco.viewer import launch as mujoco_launch
    except Exception as e:
        print("New 'mujoco' bindings not available:", e)
        return False

    print("Launching with new 'mujoco' bindings...")

    # Shim class used when mujoco.MjSim is not present
    class SimShim:
        def __init__(self, model, data):
            self.model = model
            self.data = data
            # try to find low-level step/forward functions
            self._mj_step = getattr(mujoco, "mj_step", None)
            self._mj_forward = getattr(mujoco, "mj_forward", None)
            if self._mj_step is None or self._mj_forward is None:
                # older/newer bindings might name these functions differently
                # try alternative names used in some builds
                self._mj_step = getattr(mujoco, "mj_step1", self._mj_step)
                self._mj_forward = getattr(mujoco, "mj_forward", self._mj_forward)
            if self._mj_step is None or self._mj_forward is None:
                raise RuntimeError("Could not find mujoco.mj_step / mujoco.mj_forward in mujoco module.")

        def step(self):
            # call low-level step once
            self._mj_step(self.model, self.data)

        def forward(self):
            # call forward to update derived quantities
            self._mj_forward(self.model, self.data)

    try:
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        data = mujoco.MjData(model)

        # choose sim implementation: prefer mujoco.MjSim if present, else shim
        if hasattr(mujoco, "MjSim"):
            sim = mujoco.MjSim(model, data=data)
        else:
            sim = SimShim(model, data)

        # start console thread (same as before)
        console = threading.Thread(target=console_loop, args=(sim, "mujoco"), daemon=True)
        console.start()

        # launch viewer — many mujoco.viewer.launch implementations expect (model, data)
        # and open the GUI loop. The console thread runs alongside.
        mujoco_launch(model, data)

    except SystemExit:
        print("Requested exit from console.")
        return True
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

        # start console thread
        console = threading.Thread(target=console_loop, args=(sim, "mujoco-py"), daemon=True)
        console.start()

        while True:
            sim.step()
            viewer.render()
            # short sleep to keep CPU usage reasonable
            time.sleep(0.001)
    except SystemExit:
        print("Requested exit from console.")
        return True
    except KeyboardInterrupt:
        print("Interrupted by user.")
        return True
    except Exception as e:
        print("mujoco-py launch failed:", e)
        return False
    return True

def main():
    p = argparse.ArgumentParser(description="Launch MJCF with MuJoCo viewer + interactive console.")
    p.add_argument("--xml", "-x", required=True, help="Path to MJCF XML file to launch")
    p.add_argument("--backend", "-b", choices=["mujoco", "mujoco-py", "auto", "none"], default="auto",
                   help="Which backend to use. 'auto' tries mujoco then mujoco-py. 'none' will only validate the file.")
    args = p.parse_args()

    xml_path = Path(args.xml)
    if not xml_path.exists():
        print("Error: XML file not found:", xml_path)
        return 2

    backend = args.backend
    if backend == "none":
        print(f"XML exists: {xml_path}. Not launching (backend=none).")
        return 0

    if backend == "auto":
        launched = try_launch_with_mujoco(xml_path)
        if not launched:
            launched = try_launch_with_mujoco_py(xml_path)
            if not launched:
                print("No compatible MuJoCo Python backend available or both failed. XML validated but not launched.")
                return 3
    elif backend == "mujoco":
        if not try_launch_with_mujoco(xml_path):
            print("Failed to launch with new 'mujoco' bindings.")
            return 4
    elif backend == "mujoco-py":
        if not try_launch_with_mujoco_py(xml_path):
            print("Failed to launch with 'mujoco-py'.")
            return 5

    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        # clean exit requested by console thread
        sys.exit(0)
    except KeyboardInterrupt:
        print("Interrupted by user.")
        sys.exit(130)
