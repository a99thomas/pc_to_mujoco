#!/usr/bin/env python3
"""
mesh_projections.py

Render 2D projection plots (XY, XZ, YZ) of one or more meshes to help locate
features (hinge edges, seams) by coordinates.

Usage:
    python3 mesh_viewer.py meshA.obj [meshB.obj ...] [--center] [--out fig.png] [--dpi 200]

Options:
    --center        Center all meshes to the origin (subtract combined centroid)
    --out PATH      Save output image (PNG). If omitted, displays the figure window.
    --dpi N         DPI for saved image (default 200).
    --size W H      Figure size in inches (default 15x5)
    --alpha A       vertex scatter alpha (default 0.2)
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import trimesh
import sys
import os

def load_mesh(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    m = trimesh.load(path, force='mesh')
    if m.is_empty:
        raise RuntimeError("Empty mesh: " + path)
    return m

def collect_geometry(meshes):
    # return arrays of vertices and list of edges (pairs of vertex indices) for drawing contours
    all_verts = []
    all_edges = []  # each entry: (verts array shape (N,3), edges list of index pairs)
    for m in meshes:
        v = np.asarray(m.vertices)
        # build unique edges from faces
        faces = np.asarray(m.faces, dtype=np.int64)
        if faces.size == 0:
            edges = np.empty((0,2), dtype=int)
        else:
            e1 = faces[:, [0,1]]
            e2 = faces[:, [1,2]]
            e3 = faces[:, [2,0]]
            edges = np.vstack([e1, e2, e3])
            # deduplicate undirected edges (sort indices along axis=1 then unique)
            edges = np.sort(edges, axis=1)
            edges = np.unique(edges, axis=0)
        all_verts.append(v)
        all_edges.append(edges)
    return all_verts, all_edges

def compute_combined_centroid(all_verts):
    # centroid of combined bounding boxes
    mins = np.vstack([v.min(axis=0) for v in all_verts])
    maxs = np.vstack([v.max(axis=0) for v in all_verts])
    overall_min = mins.min(axis=0)
    overall_max = maxs.max(axis=0)
    return 0.5*(overall_min + overall_max)

def project_and_plot(all_verts, all_edges, ax, plane="XY", show_edges=True, colors=None, alpha=0.15, markersize=1):
    # plane: "XY" (top), "XZ" (front), "YZ" (side)
    assert plane in ("XY","XZ","YZ")
    # mapping from plane -> which coordinate indices to keep
    if plane == "XY":
        i0, i1 = 0, 1
        xlabel, ylabel = "X", "Y"
    elif plane == "XZ":
        i0, i1 = 0, 2
        xlabel, ylabel = "X", "Z"
    else: # YZ
        i0, i1 = 1, 2
        xlabel, ylabel = "Y", "Z"

    # collect ranges for autoscale
    all_x = []
    all_y = []

    for idx, verts in enumerate(all_verts):
        x = verts[:, i0]
        y = verts[:, i1]
        all_x.append(x)
        all_y.append(y)
        c = colors[idx] if colors is not None else None
        ax.scatter(x, y, s=markersize, alpha=alpha, color=c, linewidths=0)

        if show_edges and all_edges[idx].size:
            edges = all_edges[idx]
            # edges are indices into verts array
            for e in edges:
                a = verts[e[0]]
                b = verts[e[1]]
                ax.plot([a[i0], b[i0]], [a[i1], b[i1]], color=(0.0,0.0,0.0,0.4), linewidth=0.5)

    # axis labels + grid
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle=':', linewidth=0.6)

    # autoscale with small margin
    X = np.hstack(all_x) if all_x else np.array([0.0])
    Y = np.hstack(all_y) if all_y else np.array([0.0])
    xmin, xmax = X.min(), X.max()
    ymin, ymax = Y.min(), Y.max()
    dx = max(1e-3, (xmax - xmin))
    dy = max(1e-3, (ymax - ymin))
    margin_x = dx * 0.08
    margin_y = dy * 0.08
    ax.set_xlim(xmin - margin_x, xmax + margin_x)
    ax.set_ylim(ymin - margin_y, ymax + margin_y)

    ax.set_aspect('equal', adjustable='box')

    # show ticks with reasonable spacing
    ax.locator_params(axis='both', nbins=8)
    return ax

def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("meshes", nargs="+", help="OBJ/PLY mesh paths")
    p.add_argument("--center", action="store_true", help="Center combined meshes at origin")
    p.add_argument("--out", default=None, help="Save figure to PNG file instead of showing")
    p.add_argument("--dpi", type=int, default=200, help="DPI for saved PNG")
    p.add_argument("--size", type=float, nargs=2, metavar=("W","H"), default=(15.0, 5.0), help="Figure size in inches")
    p.add_argument("--alpha", type=float, default=0.18, help="vertex scatter alpha")
    args = p.parse_args(argv)

    meshes = []
    for path in args.meshes:
        m = load_mesh(path)
        meshes.append(m)

    all_verts, all_edges = collect_geometry(meshes)

    # if args.center:
    #     c = compute_combined_centroid(all_verts)
    #     for i in range(len(all_verts)):
    #         all_verts[i] = all_verts[i] - c

    # color palette
    n = len(all_verts)
    colors = plt.get_cmap("tab10")(np.arange(n) % 10)[:n,:3]

    fig, axs = plt.subplots(1, 3, figsize=tuple(args.size))
    project_and_plot(all_verts, all_edges, axs[0], plane="XY", colors=colors, alpha=args.alpha)
    axs[0].set_title("Top-down (XY)")

    project_and_plot(all_verts, all_edges, axs[1], plane="XZ", colors=colors, alpha=args.alpha)
    axs[1].set_title("Front (XZ)")

    project_and_plot(all_verts, all_edges, axs[2], plane="YZ", colors=colors, alpha=args.alpha)
    axs[2].set_title("Side (YZ)")

    plt.tight_layout()

    if args.out:
        fig.savefig(args.out, dpi=args.dpi)
        print("Saved projection figure:", args.out)
    else:
        plt.show()

def load_mesh(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    try:
        m = trimesh.load(path, force='mesh')
    except Exception as e:
        raise RuntimeError(f"Failed to load {path}: {e}")
    if m.is_empty:
        raise RuntimeError("Empty mesh: " + path)
    # ensure vertices and faces are numpy arrays
    m.vertices = np.asarray(m.vertices)
    if hasattr(m, "faces") and m.faces is not None:
        m.faces = np.asarray(m.faces, dtype=np.int64)
    else:
        m.faces = np.empty((0,3), dtype=np.int64)
    return m

if __name__ == "__main__":
    main(sys.argv[1:])
