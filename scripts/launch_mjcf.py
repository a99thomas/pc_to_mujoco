#!/usr/bin/env python3
"""
view_mjcf.py

Minimal MJCF viewer using the new `mujoco` python package.

Usage:
    python3 view_mjcf.py --xml /path/to/model.xml
"""

import argparse
import sys
import os
import time
import logging

try:
    import mujoco
    from mujoco import viewer
except Exception as e:
    print("ERROR: Could not import mujoco Python package.")
    print("Make sure you have the new `mujoco` package installed (pip install mujoco).")
    print("Import error:", e)
    sys.exit(1)


def main():
    p = argparse.ArgumentParser(description="Simple MJCF viewer using mujoco.viewer.launch")
    p.add_argument("--xml", "-x", required=True, help="Path to MJCF/MJCF XML file")
    p.add_argument("--dt", type=float, default=0.002, help="physics timestep (s)")
    p.add_argument("--realtime", action="store_true", help="run in realtime (instead of stepping as fast as possible)")
    p.add_argument("--headless", action="store_true", help="only simulate without opening a window (for debugging)")
    args = p.parse_args()

    xml_path = os.path.expanduser(args.xml)
    if not os.path.exists(xml_path):
        print(f"ERROR: File not found: {xml_path}")
        sys.exit(2)

    # Logging
    logging.basicConfig(level=logging.INFO)
    logging.info("Loading model from: %s", xml_path)

    # Load model and create data
    try:
        model = mujoco.MjModel.from_xml_path(xml_path)
        data = mujoco.MjData(model)
    except Exception as e:
        print("ERROR: Failed to load model/data. MuJoCo may have rejected the XML or the mesh file path.")
        print("Exception:", e)
        sys.exit(3)

    # Option: headless quick sanity simulate loop (no window)
    if args.headless:
        print("Headless mode: stepping the model a few hundred steps for a quick sanity check...")
        for i in range(500):
            mujoco.mj_step(model, data)
        print("Headless simulation done.")
        return

    # Preferred viewer API:
    # viewer.launch(model, data) opens an interactive window and runs its own loop.
    # We wrap it in try/except to give helpful guidance if the viewer fails to start.
    try:
        logging.info("Launching viewer (this will open a window). Press ESC or close window to exit.")
        # viewer.launch will block until window is closed.
        viewer.launch(model, data)
        logging.info("Viewer exited cleanly.")
        return
    except Exception as e:
        # Provide actionable guidance for common issues (GLFW/Mac environment)
        print("ERROR: viewer.launch failed with exception:")
        print(e)
        print()
        print("Common fixes:")
        print(" - Ensure you have an OpenGL backend available. On macOS try setting MUJOCO_GL=osmesa or MUJOCO_GL=egl")
        print(" - Install glfw (pip install glfw) and ensure it can create an OpenGL context.")
        print(" - If you are running remotely, ensure X forwarding or use headless rendering (OSMesa).")
        print()
        print("Falling back to a simple manual stepping loop (no on-screen render).")
        # As a fallback, step and print a short status to confirm physics runs:
        try:
            t0 = time.time()
            steps = 0
            while steps < 500:
                mujoco.mj_step(model, data)
                steps += 1
            dt = time.time() - t0
            print(f"Stepped {steps} steps in {dt:.3f}s (fallback).")
        except Exception as e2:
            print("Fallback stepping also failed:", e2)
            sys.exit(4)


if __name__ == "__main__":
    main()
