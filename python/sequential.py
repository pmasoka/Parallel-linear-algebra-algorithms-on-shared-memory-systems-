"""
sequential.py
Sequential CSR SpMV using the plain-list CSR arrays
produced by csr_matrix.create_pixel_graph / create_pixel_graph variants.
"""
from csr_matrix import create_pixel_graph, csr_spmv

def run_sequential(rows, cols, x):
    row_ptr, col_idx, values = create_pixel_graph(rows, cols)
    y = csr_spmv(row_ptr, col_idx, values, x)
    return row_ptr, col_idx, values, y

if __name__ == "__main__":
    rows, cols = 3, 3
    x = [10, 20, 30, 40, 50, 60, 70, 80, 90]

    row_ptr, col_idx, values, y = run_sequential(rows, cols, x)

    print("Pixel adjacency graph using CSR format")
    print("-------------------------------------")
    print("Row pointer:", row_ptr)
    print("Column indices:", col_idx)
    print("Values:", values)
    print("\nInput vector:", x)
    print("Result vector:", y)