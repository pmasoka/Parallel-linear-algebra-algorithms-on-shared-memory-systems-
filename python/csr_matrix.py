
def create_pixel_graph(rows, cols):
    """
    Create a pixel adjacency graph using CSR format.
    Each pixel is connected to its up, down, left and right neighbours.
    """

    row_ptr = [0]
    col_idx = []
    values = []

    for r in range(rows):
        for c in range(cols):

            neighbours = []

            # Upper neighbour
            if r > 0:
                neighbours.append((r - 1) * cols + c)

            # Lower neighbour
            if r < rows - 1:
                neighbours.append((r + 1) * cols + c)

            # Left neighbour
            if c > 0:
                neighbours.append(r * cols + (c - 1))

            # Right neighbour
            if c < cols - 1:
                neighbours.append(r * cols + (c + 1))

            # Sort neighbour indices
            neighbours.sort()

            # Store non-zero elements
            for neighbour in neighbours:
                col_idx.append(neighbour)
                values.append(1.0)

            # Update row pointer
            row_ptr.append(len(values))

    return row_ptr, col_idx, values


def csr_spmv(row_ptr, col_idx, values, x):
    """
    Sequential sparse matrix-vector multiplication using CSR format.
    """

    rows = len(row_ptr) - 1
    y = [0.0] * rows

    for i in range(rows):
        total = 0.0

        for p in range(row_ptr[i], row_ptr[i + 1]):
            total += values[p] * x[col_idx[p]]

        y[i] = total

    return y


if __name__ == "__main__":

    # Image dimensions
    rows = 3
    cols = 3

    # Step 1: Create pixel adjacency graph
    row_ptr, col_idx, values = create_pixel_graph(rows, cols)

    # Step 2: Define input vector
    x = [10, 20, 30, 40, 50, 60, 70, 80, 90]

    # Step 3: Perform matrix-vector multiplication
    y = csr_spmv(row_ptr, col_idx, values, x)

    # Step 4: Display results
    print("Pixel adjacency graph using CSR format")
    print("----------------------------------------")

    print("Row pointer:", row_ptr)
    print("Column indices:", col_idx)
    print("Values:", values)

    print("\nInput vector:")
    print(x)

    print("\nResult vector:")
    print(y)
