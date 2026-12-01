"""
parallel.py — Windows-compatible parallel CSR SpMV.

Uses multiprocessing.shared_memory.SharedMemory so child processes
(spawned, not forked) can attach to the same buffers by name.
"""
import multiprocessing as mp
import numpy as np
from multiprocessing import shared_memory

from csr_matrix import create_pixel_graph, csr_spmv


def _worker(args):
    shm_name_rows, shm_name_cols, shm_name_vals, shm_name_x, shm_name_y, \
        n, row_start, row_end = args

    shm_rows = shared_memory.SharedMemory(name=shm_name_rows)
    shm_cols = shared_memory.SharedMemory(name=shm_name_cols)
    shm_vals = shared_memory.SharedMemory(name=shm_name_vals)
    shm_x    = shared_memory.SharedMemory(name=shm_name_x)
    shm_y    = shared_memory.SharedMemory(name=shm_name_y)

    row_ptr = np.ndarray((n + 1,), dtype=np.int32, buffer=shm_rows.buf)
    col_idx = np.ndarray((len(shm_cols.buf) // 4,), dtype=np.int32,
                         buffer=shm_cols.buf)
    values  = np.ndarray((len(shm_vals.buf) // 8,), dtype=np.float64,
                         buffer=shm_vals.buf)
    x       = np.ndarray((n,), dtype=np.float64, buffer=shm_x.buf)
    y       = np.ndarray((n,), dtype=np.float64, buffer=shm_y.buf)

    for i in range(row_start, row_end):
        s = 0.0
        for p in range(row_ptr[i], row_ptr[i + 1]):
            s += values[p] * x[col_idx[p]]
        y[i] = s

    # Close handles (do NOT unlink — parent owns lifetime)
    for shm in (shm_rows, shm_cols, shm_vals, shm_x, shm_y):
        shm.close()


def _mk_shared(arr, dtype):
    """Copy a numpy array into a SharedMemory block, return (shm, name)."""
    a = np.ascontiguousarray(arr, dtype=dtype)
    shm = shared_memory.SharedMemory(create=True, size=a.nbytes)
    np.ndarray(a.shape, dtype=a.dtype, buffer=shm.buf)[:] = a
    return shm, shm.name


def spmv_parallel(row_ptr, col_idx, values, x, n_proc):
    n = len(row_ptr) - 1

    # Allocate shared buffers
    shm_rows, name_rows = _mk_shared(row_ptr, np.int32)
    shm_cols, name_cols = _mk_shared(col_idx, np.int32)
    shm_vals, name_vals = _mk_shared(values,  np.float64)
    shm_x,    name_x    = _mk_shared(x,       np.float64)
    shm_y    = shared_memory.SharedMemory(create=True, size=n * 8)  # zero-init
    name_y   = shm_y.name

    try:
        chunk = (n + n_proc - 1) // n_proc
        work = [
            (name_rows, name_cols, name_vals, name_x, name_y,
             n, p * chunk, min(n, (p + 1) * chunk))
            for p in range(n_proc) if p * chunk < n
        ]

        with mp.Pool(n_proc) as pool:
            pool.map(_worker, work)

        y = np.ndarray((n,), dtype=np.float64, buffer=shm_y.buf).copy()
    finally:
        # Parent unlinks -> Windows deletes the named segment
        for shm in (shm_rows, shm_cols, shm_vals, shm_x, shm_y):
            shm.close()
            shm.unlink()

    return y.tolist()


if __name__ == "__main__":
    rows, cols = 3, 3
    x = [10, 20, 30, 40, 50, 60, 70, 80, 90]

    row_ptr, col_idx, values = create_pixel_graph(rows, cols)

    y_seq = csr_spmv(row_ptr, col_idx, values, x)
    y_par = spmv_parallel(row_ptr, col_idx, values, x, n_proc=2)

    print("Sequential result:", y_seq)
    print("Parallel   result:", y_par)
    print("Match:", y_seq == y_par)