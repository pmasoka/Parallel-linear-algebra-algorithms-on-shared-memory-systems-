"""
visualize_graph.py
Loads the generated pixel adjacency graph and plots it without external graph libraries.
"""
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt

# 1. Load the saved data
print("Loading data...")
W = sp.load_npz("../results/graph_W.npz")
n = W.shape[0]
size = int(np.sqrt(n))  # 64x64 image

# 2. Prepare the figure
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# ==========================================
# PLOT 1: The Adjacency Matrix (Spy Plot)
# ==========================================
# This shows the CSR non-zero structure as a grid of dots
ax1.spy(W, markersize=0.5, color='blue')
ax1.set_title(f"CSR Adjacency Matrix\n(Nodes: {n}, Edges: {W.nnz})")
ax1.set_xlabel("Pixel Index (Column)")
ax1.set_ylabel("Pixel Index (Row)")

# ==========================================
# PLOT 2: Spatial Graph (Geometric Layout)
# ==========================================
# We will draw a subset of the graph (e.g., the first 300 pixels)
# Since the graph was built from a grid, we know exactly where the nodes are
limit = 300

# Get the upper triangle to avoid drawing every edge twice
W_upper = sp.triu(W[:limit, :limit]).tocoo()

for u, v, weight in zip(W_upper.row, W_upper.col, W_upper.data):
    # Calculate x, y coordinates from the 1D index (u = row * width + col)
    y1, x1 = divmod(u, size)
    y2, x2 = divmod(v, size)
    
    # Draw the edge (line)
    # Color intensity based on weight
    alpha = weight if weight > 0.1 else 0.1
    ax2.plot([x1, x2], [y1, y2], color='blue', alpha=alpha, linewidth=1.5)

# Draw the nodes (pixels)
for i in range(limit):
    y, x = divmod(i, size)
    ax2.plot(x, y, 'ro', markersize=4)

ax2.set_title(f"Graph Network Subset\n(First {limit} pixels)")
ax2.invert_yaxis()  # Invert Y so it looks like an image
ax2.set_aspect('equal')
ax2.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()

# Save and Show
plt.savefig("../results/graphs/graph_visualization.png", dpi=150)
print("Saved graph image to ../results/graphs/graph_visualization.png")
plt.show()