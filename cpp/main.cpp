#include "csr.h"
#include <omp.h>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <fstream>

using clk = std::chrono::high_resolution_clock;

static double now_s() {
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

static double max_abs_err(const std::vector<double>& a, const std::vector<double>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i]-b[i]));
    return m;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s W.csrbin x.bin out.csv\n", argv[0]);
        return 1;
    }
    std::string wpath  = argv[1];
    std::string xpath  = argv[2];
    std::string outcsv = argv[3];

    CSR A = load_csr_bin(wpath);

    std::vector<double> x(A.n);
    {
        std::ifstream f(xpath, std::ios::binary);
        f.read((char*)x.data(), A.n * sizeof(double));
    }

    std::vector<double> y_ref(A.n), y(A.n);

    // sequential reference (1 thread)
    double t0 = now_s();
    spmv_seq(A, x.data(), y_ref.data());
    double t_seq = now_s() - t0;

    std::printf("n=%d  nnz=%lld  nnz/row_avg=%.2f  seq_time=%.4f ms\n",
                A.n, A.nnz, double(A.nnz)/A.n, t_seq*1e3);

    std::ofstream csv(outcsv);
    csv << "variant,threads,schedule,chunk,time_ms,max_err\n";

    const int thread_list[] = {1,2,4,8};
    const int chunks[]      = {1,4,16,64};
    const char* sched[]     = {"static","dynamic","guided"};

    // Static: threads sweep
    for (int th : thread_list) {
        for (int rep = 0; rep < 3; ++rep) {
            t0 = now_s();
            spmv_omp_static(A, x.data(), y.data(), th);
            double dt = now_s() - t0;
            if (rep == 2) {
                double e = max_abs_err(y, y_ref);
                csv << "static,"<<th<<",static,0,"<<(dt*1e3)<<","<<e<<"\n";
                std::printf("static  th=%d  %.4f ms  err=%.2e\n", th, dt*1e3, e);
            }
        }
    }
    // Dynamic & guided: threads x chunk sweep
    for (const char* s : { "dynamic", "guided" }) {
        for (int th : thread_list) {
            for (int c : chunks) {
                double best = 1e9, err = 0.0;
                for (int rep = 0; rep < 3; ++rep) {
                    t0 = now_s();
                    if (!std::strcmp(s,"dynamic"))
                        spmv_omp_dynamic(A, x.data(), y.data(), th, c);
                    else
                        spmv_omp_guided (A, x.data(), y.data(), th, c);
                    double dt = now_s() - t0;
                    if (dt < best) { best = dt; err = max_abs_err(y, y_ref); }
                }
                csv << s<<","<<th<<","<<s<<","<<c<<","<<(best*1e3)<<","<<err<<"\n";
                std::printf("%-7s th=%d  chunk=%2d  %.4f ms  err=%.2e\n",
                            s, th, c, best*1e3, err);
            }
        }
    }
    csv.close();
    std::printf("CSV written to %s\n", outcsv.c_str());
    return 0;
}