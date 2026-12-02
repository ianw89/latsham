#pragma once

#include <cstdint>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>
#include <vector>
#include "latsham.hpp"
#include "reference_wp.hpp"

// Implemented in corrfunc_wp.c. Corrfunc's headers are C-only, so they are not included here.
extern "C" int latsham_countpairs_wp(double* x, double* y, double* z, int64_t n,
                                     double boxsize, int nthreads, const char* binfile, double pimax,
                                     int nbin, double* wp_out, uint64_t* npairs_out);

/**
 * Writes the projected-separation bins in the "rmin rmax" per line format expected by Corrfunc.
 */
inline bool write_rp_binfile(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) {
        LOG_ERROR("Failed to open rp binfile for writing: %s\n", path.c_str());
        return false;
    }
    for (int i = 0; i < reference_wp::N_RP_BINS; ++i)
        std::fprintf(f, "%.6f %.6f\n", reference_wp::RP_EDGES[i], reference_wp::RP_EDGES[i + 1]);
    std::fclose(f);
    return true;
}

/**
 * Computes wp(rp) in memory with Corrfunc for a set of galaxy positions.
 *
 * @param xyz      Interleaved positions (x0, y0, z0, x1, y1, z1, ...) in [0, boxsize].
 * @param binfile  Path to the rp binfile written by write_rp_binfile().
 * @param boxsize  Periodic box size [Mpc/h].
 * @param pimax    Line-of-sight integration limit [Mpc/h].
 * @param nthreads Number of threads for Corrfunc.
 * @return wp(rp) for each rp bin, or an empty vector on failure.
 */
inline std::vector<double> compute_wp(const std::vector<double>& xyz, const std::string& binfile,
                                      double boxsize, double pimax, int nthreads,
                                      std::vector<uint64_t>* npairs_out = nullptr) {
    if (npairs_out)
        npairs_out->clear();
    if (xyz.size() % 3 != 0) {
        LOG_ERROR("compute_wp: position array length %zu is not a multiple of 3\n", xyz.size());
        return {};
    }

    const size_t n = xyz.size() / 3;
    std::vector<double> X(n), Y(n), Z(n);
    for (size_t i = 0; i < n; ++i) {
        X[i] = xyz[3 * i];
        Y[i] = xyz[3 * i + 1];
        Z[i] = xyz[3 * i + 2];
        // Corrfunc asserts that all positions lie inside the periodic box.
        if (X[i] < 0.0 || X[i] > boxsize || Y[i] < 0.0 || Y[i] > boxsize || Z[i] < 0.0 || Z[i] > boxsize) {
            LOG_ERROR("compute_wp: galaxy %zu at (%g, %g, %g) is outside the box [0, %g]\n",
                      i, X[i], Y[i], Z[i], boxsize);
            return {};
        }
    }

    std::vector<double> wp(reference_wp::N_RP_BINS);
    std::vector<uint64_t> npairs(reference_wp::N_RP_BINS);
    int status = latsham_countpairs_wp(X.data(), Y.data(), Z.data(), static_cast<int64_t>(n),
                                       boxsize, nthreads, binfile.c_str(), pimax,
                                       reference_wp::N_RP_BINS, wp.data(), npairs.data());
    if (status != 0) {
        LOG_ERROR("compute_wp: countpairs_wp failed with status %d\n", status);
        return {};
    }
    if (npairs_out)
        *npairs_out = std::move(npairs);
    return wp;
}

/**
 * Propagates Corrfunc's Poisson pair-count uncertainty into wp.
 *
 * Corrfunc uses wp = 2 * pi_max * (DD / RR - 1), so with fixed RR this gives
 * sigma_wp = (2 * pi_max + wp) / sqrt(DD).
 */
inline std::vector<double> wp_pair_count_errors(
    const std::vector<double>& wp,
    const std::vector<uint64_t>& npairs,
    double pimax
) {
    if (wp.size() != npairs.size() || !std::isfinite(pimax) || pimax <= 0.0)
        return {};

    // TODO decide how to want to do mock's error bars and covariance for real
    std::vector<double> errors(wp.size());
    const double twice_pimax = 2.0 * pimax; 
    for (size_t i = 0; i < wp.size(); ++i) {
        const double numerator = twice_pimax + wp[i];
        if (!std::isfinite(wp[i]) || !std::isfinite(numerator) || numerator <= 0.0) {
            errors[i] = std::numeric_limits<double>::quiet_NaN();
        } else if (npairs[i] == 0) {
            errors[i] = std::numeric_limits<double>::infinity();
        } else {
            errors[i] = numerator / std::sqrt(static_cast<double>(npairs[i]));
        }
    }
    return errors;
}
