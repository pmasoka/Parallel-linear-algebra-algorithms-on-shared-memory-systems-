#include "csr.h"
#include <fstream>
#include <omp.h>
#include <cstring>
#include <cstdio>
#include <stdexcept>

static const char MAGIC[8] = {'C','S','R','B','0','0','0','1'};

void save_csr_bin(const std::string& path, const CSR& A) {
    std::ofstream f(path, std::ios::binary);
    f.write(MAGIC, 8);
    f.write((char*)&A.n, sizeof(A.n));
    f.write((char*)&A.nnz, sizeof(A.nnz));
    f.write((char*)A.values.data(),  A.nnz * sizeof(double));
    f.write((char*)A.col_idx.data(), A.nnz * sizeof(int32_t));
    f.write((char*)A.row_ptr.data(), (A.n + 1) * sizeof(int32_t));
}

CSR load_csr_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    char m[8];
    f.read(m, 8);
    if (std::memcmp(m, MAGIC, 8) != 0) throw std::runtime_error("bad magic");
    CSR A;
    f.read((char*)&A.n, sizeof(A.n));
    f.read((char*)&A.nnz, sizeof(A.nnz));
    A.values.resize(A.nnz);
    A.col_idx.resize(A.nnz);
    A.row_ptr.resize(A.n + 1);
    f.read((char*)A.values.data(),  A.nnz * sizeof(double));
    f.read((char*)A.col_idx.data(), A.nnz * sizeof(int32_t));
    f.read((char*)A.row_ptr.data(), (A.n + 1) * sizeof(int32_t));
    return A;
}

// ------------------- kernels -------------------
void spmv_seq(const CSR& A, const double* x, double* y) {
    for (int i = 0; i < A.n; ++i) {
        double s = 0.0;
        const int k0 = A.row_ptr[i];
        const int k1 = A.row_ptr[i + 1];
        for (int k = k0; k < k1; ++k) s += A.values[k] * x[A.col_idx[k]];
        y[i] = s;
    }
}

void spmv_omp_static(const CSR& A, const double* x, double* y, int threads) {
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int i = 0; i < A.n; ++i) {
        double s = 0.0;
        const int k0 = A.row_ptr[i];
        const int k1 = A.row_ptr[i + 1];
        for (int k = k0; k < k1; ++k) s += A.values[k] * x[A.col_idx[k]];
        y[i] = s;
    }
}

void spmv_omp_dynamic(const CSR& A, const double* x, double* y,
                      int threads, int chunk) {
    #pragma omp parallel for num_threads(threads) schedule(dynamic, chunk)
    for (int i = 0; i < A.n; ++i) {
        double s = 0.0;
        const int k0 = A.row_ptr[i];
        const int k1 = A.row_ptr[i + 1];
        for (int k = k0; k < k1; ++k) s += A.values[k] * x[A.col_idx[k]];
        y[i] = s;
    }
}

void spmv_omp_guided(const CSR& A, const double* x, double* y,
                     int threads, int chunk) {
    #pragma omp parallel for num_threads(threads) schedule(guided, chunk)
    for (int i = 0; i < A.n; ++i) {
        double s = 0.0;
        const int k0 = A.row_ptr[i];
        const int k1 = A.row_ptr[i + 1];
        for (int k = k0; k < k1; ++k) s += A.values[k] * x[A.col_idx[k]];
        y[i] = s;
    }
}