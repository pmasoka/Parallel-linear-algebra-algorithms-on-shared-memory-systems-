"""
generate_graph.py
Variant 11: pixel adjacency graph of a synthetic satellite image.

The image is a small multi-band raster (e.g. 4 bands: R, G, B, NIR).
A pixel-adjacency graph is built on a selected mask (e.g. cloud-free land):
edges connect 4-neighbours (up/down/left/right) whose spectral distance
is below a threshold. The graph is exported as a sparse adjacency matrix.

Weights w_ij = exp(-||x_i - x_j||^2 / (2*sigma^2))  (Gaussian similarity),
which is the standard affinity for spectral segmentation / graph Laplacians.
"""
import numpy as np
import os
import scipy.sparse as sp

def make_synthetic_image(h=64, w=64, bands=4, seed=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, bands), dtype=np.float32)
    # background (soil)
    img[:] = rng.normal(0.35, 0.05, size=(h, w, bands))
    # a "water" patch (low NIR, low red)
    img[10:25, 10:30, 0] = 0.05
    img[10:25, 10:30, 3] = 0.02
    # a "vegetation" patch (high NIR)
    img[35:55, 30:55, 3] = 0.85
    img[35:55, 30:55, 0] = 0.10
    # additive noise
    img += rng.normal(0, 0.01, size=img.shape)
    return np.clip(img, 0, 1)

def pixel_adjacency_graph(img, sigma=0.25, eps=1e-3):
    """Return CSR adjacency matrix W (n_pixels x n_pixels)."""
    h, w, _ = img.shape
    n = h * w
    flat = img.reshape(n, -1)
    rows, cols, vals = [], [], []
    for i in range(h):
        for j in range(w):
            u = i * w + j
            for di, dj in ((1, 0), (0, 1)):  # upper triangle only -> symmetric fill
                ni, nj = i + di, j + dj
                if ni < h and nj < w:
                    v = ni * w + nj
                    d2 = float(np.sum((flat[u] - flat[v]) ** 2))
                    wgt = np.exp(-d2 / (2 * sigma ** 2))
                    if wgt > eps:
                        rows += [u, v]
                        cols += [v, u]
                        vals += [wgt, wgt]
    W = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    return W

def save_csr(W, prefix):
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    sp.save_npz(prefix + "_W.npz", W)
    n = W.shape[0]
    x = np.linspace(0.0, 1.0, n, dtype=np.float64)
    np.save(prefix + "_x.npy", x)
    print(f"Saved {prefix}_W.npz  (n={n}, nnz={W.nnz})")

if __name__ == "__main__":
    img = make_synthetic_image()
    W = pixel_adjacency_graph(img)
    save_csr(W, "../results/graph")