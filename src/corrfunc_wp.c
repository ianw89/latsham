/*
 * C wrapper around Corrfunc's countpairs_wp().
 *
 * Corrfunc's headers are C-only (struct field names clash with latsham's OMEGA_M/OMEGA_L
 * macros and use implicit void* conversions), so they are kept out of C++ translation units.
 */
#include <stdint.h>
#include <stdlib.h>

#include "countpairs_wp.h"

/*
 * Computes wp(rp) in memory for double-precision positions.
 *
 * x, y, z : positions in [0, boxsize], length n
 * wp_out  : caller-provided buffer of nbin doubles
 * Returns 0 on success, non-zero on failure.
 */
int latsham_countpairs_wp(double *x, double *y, double *z, int64_t n,
                          double boxsize, int nthreads, const char *binfile, double pimax,
                          int nbin, double *wp_out, uint64_t *npairs_out)
{
    struct config_options options = get_config_options();
    options.float_type = sizeof(double);
    options.verbose = 0;
    struct extra_options extra = get_extra_options(NONE);

    results_countpairs_wp results;
    int status = countpairs_wp(n, x, y, z, boxsize, nthreads, binfile, pimax,
                               &results, &options, &extra);
    if (status != EXIT_SUCCESS)
        return status;

    /*
     * Corrfunc reports nbin = (lines in binfile) + 1. Index 0 is an underflow sentinel;
     * the real bins are indices 1..nbin (see the loops `for (i = 1; i < results.nbin; ...)`
     * in Corrfunc's Python bindings and examples).
     */
    if (results.nbin != nbin + 1) {
        free_results_wp(&results);
        return 2;
    }

    for (int i = 0; i < nbin; ++i) {
        wp_out[i] = results.wp[i + 1];
        if (npairs_out != NULL)
            npairs_out[i] = results.npairs[i + 1];
    }

    free_results_wp(&results);
    return 0;
}
