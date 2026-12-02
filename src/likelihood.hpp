#pragma once

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#include <gsl/gsl_errno.h>
#include <gsl/gsl_linalg.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_vector.h>

/**
 * Result of fitting a bias factor from a mock to a reference.
 */
struct BiasFitResult {
    bool success = false;
    double bias = std::numeric_limits<double>::quiet_NaN();
    double error_low = std::numeric_limits<double>::quiet_NaN();
    double error_high = std::numeric_limits<double>::quiet_NaN();
    double fit_chi2 = std::numeric_limits<double>::quiet_NaN();
    double reduced_fit_chi2 = std::numeric_limits<double>::quiet_NaN();
    std::string error;
};

struct LikelihoodResult {
    bool success = false;
    double lnlike = -std::numeric_limits<double>::infinity();
    double chi2 = std::numeric_limits<double>::infinity();
    size_t sample_count = 0;
    std::string error;
};

struct BiasFitInput {
    bool success = false;
    std::vector<size_t> original_indices;
    std::vector<double> reference_wp;
    std::vector<double> reference_covariance;
    std::vector<double> mock_wp;
    std::vector<double> mock_wp_error;
    std::string error;
};

inline BiasFitInput select_bias_fit_bins(
    const std::vector<double>& reference_wp,
    const std::vector<double>& reference_covariance,
    const std::vector<double>& mock_wp,
    const std::vector<double>& mock_wp_error,
    const std::vector<uint64_t>& mock_npairs,
    uint64_t minimum_pair_count
) {
    BiasFitInput result;
    const size_t n = mock_wp.size();
    if (reference_wp.size() != n || mock_wp_error.size() != n
        || mock_npairs.size() != n || reference_covariance.size() != n * n) {
        result.error = "Cannot filter bias-fit bins because input dimensions do not match";
        return result;
    }

    for (size_t i = 0; i < n; ++i) {
        if (mock_npairs[i] >= minimum_pair_count)
            result.original_indices.push_back(i);
    }
    if (result.original_indices.size() < 2) {
        result.error = "Only " + std::to_string(result.original_indices.size())
            + " bias-fit bins have at least " + std::to_string(minimum_pair_count)
            + " pairs; at least 2 are required";
        return result;
    }

    const size_t retained_n = result.original_indices.size();
    result.reference_wp.reserve(retained_n);
    result.mock_wp.reserve(retained_n);
    result.mock_wp_error.reserve(retained_n);
    result.reference_covariance.reserve(retained_n * retained_n);
    for (const size_t i : result.original_indices) {
        result.reference_wp.push_back(reference_wp[i]);
        result.mock_wp.push_back(mock_wp[i]);
        result.mock_wp_error.push_back(mock_wp_error[i]);
        for (const size_t j : result.original_indices)
            result.reference_covariance.push_back(reference_covariance[i * n + j]);
    }
    result.success = true;
    return result;
}

inline std::string format_bias_fit_vector(const std::string& name, const std::vector<double>& values) {
    std::ostringstream output;
    output << name << "=[";
    output << std::setprecision(12);
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0)
            output << ", ";
        output << values[i];
    }
    output << "]";
    return output.str();
}

inline std::string bias_fit_inputs(
    const std::vector<double>& reference_wp,
    const std::vector<double>& reference_covariance,
    const std::vector<double>& mock_wp,
    const std::vector<double>& mock_wp_error
) {
    std::ostringstream output;
    output << "n_reference=" << reference_wp.size()
           << ", n_mock=" << mock_wp.size()
           << ", n_covariance=" << reference_covariance.size()
           << ", n_mock_error=" << mock_wp_error.size()
           << "; " << format_bias_fit_vector("reference_wp", reference_wp)
           << "; " << format_bias_fit_vector("mock_wp", mock_wp)
           << "; " << format_bias_fit_vector("mock_wp_error", mock_wp_error)
           << "; " << format_bias_fit_vector("reference_covariance", reference_covariance);
    return output.str();
}

inline BiasFitResult failure(const std::string& message, const std::string& debug = "") {
    BiasFitResult result;
    result.error = message;
    if (!debug.empty())
        result.error += "; " + debug;
    return result;
}

/**
 * Solve for a scalar bias factor for a mock's wp relative to a reference wp.
 * See python implementation as well: get_bias_closedform in clusteringtools.py of SelfCalGroupFinder.
 */
inline BiasFitResult fit_mock_bias(
    const std::vector<double>& reference_wp,
    const std::vector<double>& reference_covariance,
    const std::vector<double>& mock_wp,
    const std::vector<double>& mock_wp_error
) {
    const size_t n = mock_wp.size();
    const std::string input_debug = bias_fit_inputs(
        reference_wp, reference_covariance, mock_wp, mock_wp_error
    );
    if (n == 0 || reference_wp.size() != n || mock_wp_error.size() != n
        || reference_covariance.size() != n * n)
        return failure(
            "Bias fit input dimensions do not match; expected "
            + std::to_string(n * n) + " covariance entries for " + std::to_string(n)
            + " bins",
            input_debug
        );

    std::vector<double> total_covariance = reference_covariance;
    for (size_t i = 0; i < n; ++i) {
        const double mock_value = mock_wp[i];
        const double mock_error = mock_wp_error[i];
        if (!std::isfinite(mock_value) || !std::isfinite(reference_wp[i])
            || !std::isfinite(mock_error) || mock_error < 0.0)
            return failure(
                "Bias fit wp values and errors must be finite and errors non-negative at rp bin "
                + std::to_string(i),
                input_debug
            );
        total_covariance[i * n + i] += mock_error * mock_error;
    }

    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            const double a = total_covariance[i * n + j];
            const double b = total_covariance[j * n + i];
            if (!std::isfinite(a) || !std::isfinite(b)) {
                return failure(
                    "Combined wp covariance has a non-finite entry at ["
                    + std::to_string(i) + "," + std::to_string(j) + "]; a="
                    + std::to_string(a) + ", b=" + std::to_string(b),
                    input_debug + "; "
                    + format_bias_fit_vector("total_covariance", total_covariance)
                );
            }
            const double symmetry_tolerance =
                1e-10 * std::max(std::fabs(a), std::fabs(b));
            if (std::fabs(a - b) > symmetry_tolerance) {
                return failure(
                    "Combined wp covariance is not symmetric at ["
                    + std::to_string(i) + "," + std::to_string(j) + "]; a="
                    + std::to_string(a) + ", b=" + std::to_string(b)
                    + ", tolerance=" + std::to_string(symmetry_tolerance),
                    input_debug + "; "
                    + format_bias_fit_vector("total_covariance", total_covariance)
                );
            }
        }
    }

    std::vector<double> inverse_reference(n);
    std::vector<double> inverse_mock(n);
    auto covariance_view = gsl_matrix_view_array(total_covariance.data(), n, n);
    auto reference_rhs_view = gsl_vector_const_view_array(reference_wp.data(), n);
    auto mock_rhs_view = gsl_vector_const_view_array(mock_wp.data(), n);
    auto inverse_reference_view = gsl_vector_view_array(inverse_reference.data(), n);
    auto inverse_mock_view = gsl_vector_view_array(inverse_mock.data(), n);

    const int decomp_status = gsl_linalg_cholesky_decomp(&covariance_view.matrix);
    if (decomp_status != GSL_SUCCESS)
        return failure(
            "Combined wp covariance is not symmetric positive definite; Cholesky status="
            + std::to_string(decomp_status) + " (" + gsl_strerror(decomp_status) + ")",
            input_debug + "; "
            + format_bias_fit_vector("total_covariance", total_covariance)
        );

    const int reference_solve_status = gsl_linalg_cholesky_solve(
        &covariance_view.matrix, &reference_rhs_view.vector, &inverse_reference_view.vector
    );
    const int mock_solve_status = gsl_linalg_cholesky_solve(
        &covariance_view.matrix, &mock_rhs_view.vector, &inverse_mock_view.vector
    );
    if (reference_solve_status != GSL_SUCCESS || mock_solve_status != GSL_SUCCESS)
        return failure(
            "Combined wp covariance solve failed; reference status="
            + std::to_string(reference_solve_status) + " ("
            + gsl_strerror(reference_solve_status) + "), mock status="
            + std::to_string(mock_solve_status) + " ("
            + gsl_strerror(mock_solve_status) + ")",
            input_debug + "; "
            + format_bias_fit_vector("total_covariance", total_covariance)
        );

    double a = 0.0;
    double b = 0.0;
    double c = 0.0;
    for (size_t i = 0; i < n; ++i) {
        a += reference_wp[i] * inverse_reference[i];
        b += reference_wp[i] * inverse_mock[i];
        c += mock_wp[i] * inverse_mock[i];
    }
    if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c) || a <= 0.0)
        return failure(
            "Invalid bias-fit denominator; a=" + std::to_string(a)
            + ", b=" + std::to_string(b) + ", c=" + std::to_string(c),
            input_debug
            + "; " + format_bias_fit_vector("inverse_reference", inverse_reference)
            + "; " + format_bias_fit_vector("inverse_mock", inverse_mock)
        );

    const double amplitude = b / a;
    const double amplitude_error = 1.0 / std::sqrt(a);
    if (!std::isfinite(amplitude) || amplitude <= 0.0)
        return failure(
            "Fitted bias amplitude is not positive; amplitude="
            + std::to_string(amplitude) + ", a=" + std::to_string(a)
            + ", b=" + std::to_string(b) + ", c=" + std::to_string(c)
            + ", amplitude_error=" + std::to_string(amplitude_error),
            input_debug
            + "; " + format_bias_fit_vector("inverse_reference", inverse_reference)
            + "; " + format_bias_fit_vector("inverse_mock", inverse_mock)
        );

    BiasFitResult result;
    result.success = true;
    result.bias = std::sqrt(amplitude);
    result.fit_chi2 = c - b * b / a;
    if (result.fit_chi2 < 0.0 && std::fabs(result.fit_chi2) < 1e-10)
        result.fit_chi2 = 0.0;
    if (n > 1)
        result.reduced_fit_chi2 = result.fit_chi2 / static_cast<double>(n - 1);
    result.error_high = std::sqrt(amplitude + amplitude_error) - result.bias;
    result.error_low = amplitude > amplitude_error
        ? result.bias - std::sqrt(amplitude - amplitude_error)
        : result.bias;
    if (!std::isfinite(result.fit_chi2)
        || !std::isfinite(result.error_low)
        || !std::isfinite(result.error_high)) {
        return failure(
            "Bias uncertainty is not finite; amplitude=" + std::to_string(amplitude)
            + ", amplitude_error=" + std::to_string(amplitude_error)
            + ", fit_chi2=" + std::to_string(result.fit_chi2)
            + ", error_low=" + std::to_string(result.error_low)
            + ", error_high=" + std::to_string(result.error_high),
            input_debug + "; a=" + std::to_string(a) + ", b=" + std::to_string(b)
            + ", c=" + std::to_string(c)
        );
    }
    return result;
}

/**
 * Computes the chi-square for the difference between the mock bias and the measured bias.
 */
inline double bias_chi2(
    double mock_bias,
    double measured_bias,
    double measured_error_low,
    double measured_error_high,
    double mock_error_low,
    double mock_error_high
) {
    const double residual = mock_bias - measured_bias;
    if (!std::isfinite(mock_bias) || !std::isfinite(measured_bias)
        || measured_error_low < 0.0 || measured_error_high < 0.0
        || mock_error_low < 0.0 || mock_error_high < 0.0
        || !std::isfinite(measured_error_low) || !std::isfinite(measured_error_high)
        || !std::isfinite(mock_error_low) || !std::isfinite(mock_error_high)) {
        return std::numeric_limits<double>::infinity();
    }
    const double measured_error = residual < 0.0 ? measured_error_low : measured_error_high;
    const double mock_error = residual < 0.0 ? mock_error_high : mock_error_low;

    // TODO Ensure this is what we want
    const double variance = measured_error * measured_error + mock_error * mock_error;
    if (!std::isfinite(variance) || variance <= 0.0)
        return std::numeric_limits<double>::infinity();
    return residual * residual / variance;
}
