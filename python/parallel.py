"""
parallel.py
Parallel CSR SpMV using multiprocessing + RawArray shared memory.
Works directly with the list-based CSR produced by
csr_matrix.create_pixel_graph.
"""
import multiprocessing as mp
from csr_matrix import create_pixel_graph, csr_spmv


def _worker(args):
    row_start, row_end, rows_sh, cols_sh, vals_sh, x_sh, y_sh = args
    for i in range(row_start, row_end):
        s = 0.0
        for p in range(rows_sh[i], rows_sh[i + 1]):
            s += vals_sh[p] * x_sh[cols_sh[p]]
        y_sh[i] = s


def spmv_parallel(row_ptr, col_idx, values, x, n_proc):
    n = len(row_ptr) - 1

    rows_sh = mp.RawArray("i", row_ptr)
    cols_sh = mp.RawArray("i", col_idx)
    vals_sh = mp.RawArray("d", values)
    x_sh    = mp.RawArray("d", x)
    y_sh    = mp.RawArray("d", n)

    chunk = (n + n_proc - 1) // n_proc
    work = [
        (p * chunk, min(n, (p + 1) * chunk),
         rows_sh, cols_sh, vals_sh, x_sh, y_sh)
        for p in range(n_proc) if p * chunk < n
    ]

    with mp.Pool(n_proc) as pool:
        pool.map(_worker, work)

    return list(y_sh)


if __name__ == "__main__":
    rows, cols = 3, 3
    x = [10, 20, 30, 40, 50, 60, 70, 80, 90]

    row_ptr, col_idx, values = create_pixel_graph(rows, cols)

    y_seq = csr_spmv(row_ptr, col_idx, values, x)
    y_par = spmv_parallel(row_ptr, col_idx, values, x, n_proc=2)

    print("Sequential result:", y_seq)
    print("Parallel   result:", y_par)
    print("Match:", y_seq == y_par)