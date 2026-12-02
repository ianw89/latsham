#pragma once

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <string>
#include <system_error>
#include <vector>

/**
 * Writes an SVG diagnostic comparing a mock wp(rp) with its reference.
 */
inline bool write_wp_comparison_svg(
    const std::string& path,
    const std::vector<double>& rp,
    const std::vector<double>& reference_wp,
    const std::vector<double>& reference_covariance,
    const std::vector<double>& mock_wp,
    double fit_amplitude,
    double reduced_fit_chi2,
    const std::vector<double>& mock_wp_error,
    const std::vector<uint64_t>& mock_npairs,
    uint64_t minimum_pair_count,
    size_t sample
) {
    const size_t n = rp.size();
    const bool has_fit =
        std::isfinite(fit_amplitude) && fit_amplitude > 0.0
        && std::isfinite(reduced_fit_chi2);
    if (n < 2 || reference_wp.size() != n || mock_wp.size() != n
        || reference_covariance.size() != n * n
        || mock_wp_error.size() != n
        || mock_npairs.size() != n
        || (!has_fit && (!std::isnan(fit_amplitude) || !std::isnan(reduced_fit_chi2)))) {
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(rp[i]) || rp[i] <= 0.0
            || (i > 0 && rp[i] <= rp[i - 1])
            || !std::isfinite(reference_wp[i]) || !std::isfinite(mock_wp[i])
            || !std::isfinite(reference_covariance[i * n + i])
            || reference_covariance[i * n + i] < 0.0
            || (mock_npairs[i] >= minimum_pair_count
                && (!std::isfinite(mock_wp_error[i]) || mock_wp_error[i] < 0.0))) {
            return false;
        }
    }

    const std::filesystem::path plot_path(path);
    if (plot_path.has_parent_path()) {
        std::error_code error;
        std::filesystem::create_directories(plot_path.parent_path(), error);
        if (error)
            return false;
    }

    size_t included_count = 0;
    for (const uint64_t npairs : mock_npairs) {
        if (npairs >= minimum_pair_count)
            ++included_count;
    }
    std::vector<double> reference_error(n);
    std::vector<double> scaled_reference(n);
    std::vector<double> scaled_reference_error(n);
    double y_min = std::numeric_limits<double>::infinity();
    double y_max = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) {
        reference_error[i] = std::sqrt(reference_covariance[i * n + i]);
        const bool included = mock_npairs[i] >= minimum_pair_count;
        const double mock_low =
            included ? mock_wp[i] - mock_wp_error[i] : mock_wp[i];
        const double mock_high =
            included ? mock_wp[i] + mock_wp_error[i] : mock_wp[i];
        double low = std::min(
            reference_wp[i] - reference_error[i], mock_low
        );
        double high = std::max(
            reference_wp[i] + reference_error[i], mock_high
        );
        if (has_fit) {
            scaled_reference[i] = fit_amplitude * reference_wp[i];
            scaled_reference_error[i] = fit_amplitude * reference_error[i];
            if (!std::isfinite(scaled_reference[i])
                || !std::isfinite(scaled_reference_error[i])) {
                return false;
            }
            low = std::min(low, scaled_reference[i] - scaled_reference_error[i]);
            high = std::max(high, scaled_reference[i] + scaled_reference_error[i]);
        }
        y_min = std::min(y_min, low);
        y_max = std::max(y_max, high);
    }
    if (y_min >= 0.0)
        y_min = 0.0;
    double y_padding = 0.08 * (y_max - y_min);
    if (y_padding == 0.0)
        y_padding = std::max(1.0, 0.1 * std::fabs(y_max));
    y_min -= y_padding;
    y_max += y_padding;

    constexpr double width = 820.0;
    constexpr double height = 500.0;
    constexpr double left = 78.0;
    constexpr double right = 28.0;
    constexpr double top = 66.0;
    constexpr double bottom = 68.0;
    constexpr double plot_width = width - left - right;
    constexpr double plot_height = height - top - bottom;
    const double log_x_min = std::log10(*std::min_element(rp.begin(), rp.end()));
    const double log_x_max = std::log10(*std::max_element(rp.begin(), rp.end()));
    auto x_position = [=](double x) {
        return left + plot_width * (std::log10(x) - log_x_min) / (log_x_max - log_x_min);
    };
    auto y_position = [=](double y) {
        return top + plot_height * (y_max - y) / (y_max - y_min);
    };

    std::ofstream output(plot_path);
    if (!output)
        return false;
    output << std::fixed << std::setprecision(3);
    output << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
           << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width
           << "\" height=\"" << height << "\" viewBox=\"0 0 " << width << " " << height << "\">\n"
           << "<rect width=\"100%\" height=\"100%\" fill=\"white\"/>\n"
           << "<text x=\"" << left << "\" y=\"28\" font-family=\"sans-serif\" font-size=\"18\" font-weight=\"bold\">"
           << "wp(rp) bias-fit diagnostic: sample " << sample << "</text>\n"
           << "<text x=\"" << left << "\" y=\"49\" font-family=\"sans-serif\" font-size=\"12\" fill=\"#444\">";
    if (has_fit)
        output << "fit amplitude=" << fit_amplitude << ", reduced chi2=" << reduced_fit_chi2;
    else
        output << "fit unavailable; raw mock/reference comparison";
    output << "; using " << included_count << "/" << n << " bins with at least "
           << minimum_pair_count << " pairs</text>\n";

    constexpr size_t n_y_ticks = 5;
    for (size_t tick = 0; tick <= n_y_ticks; ++tick) {
        const double fraction = static_cast<double>(tick) / n_y_ticks;
        const double value = y_min + fraction * (y_max - y_min);
        const double y = y_position(value);
        output << "<line x1=\"" << left << "\" y1=\"" << y << "\" x2=\"" << width - right
               << "\" y2=\"" << y << "\" stroke=\"#ddd\" stroke-width=\"1\"/>\n"
               << "<text x=\"" << left - 10.0 << "\" y=\"" << y + 4.0
               << "\" text-anchor=\"end\" font-family=\"sans-serif\" font-size=\"11\">"
               << value << "</text>\n";
    }
    for (double x : rp) {
        const double px = x_position(x);
        output << "<line x1=\"" << px << "\" y1=\"" << top << "\" x2=\"" << px
               << "\" y2=\"" << height - bottom << "\" stroke=\"#eee\" stroke-width=\"1\"/>\n"
               << "<text x=\"" << px << "\" y=\"" << height - bottom + 22.0
               << "\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"11\">"
               << std::setprecision(1) << x << std::setprecision(3) << "</text>\n";
    }

    output << "<line x1=\"" << left << "\" y1=\"" << height - bottom << "\" x2=\""
           << width - right << "\" y2=\"" << height - bottom << "\" stroke=\"#222\"/>\n"
           << "<line x1=\"" << left << "\" y1=\"" << top << "\" x2=\"" << left << "\" y2=\""
           << height - bottom << "\" stroke=\"#222\"/>\n"
           << "<text x=\"" << left + plot_width / 2.0 << "\" y=\"" << height - 12.0
           << "\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"13\">rp [Mpc/h]</text>\n"
           << "<text x=\"18\" y=\"" << top + plot_height / 2.0
           << "\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"13\" "
              "transform=\"rotate(-90 18 " << top + plot_height / 2.0 << ")\">wp(rp) [Mpc/h]</text>\n";

    auto draw_series = [&](const std::vector<double>& values, const std::string& color,
                           const std::string& dash, double radius) {
        output << "<polyline fill=\"none\" stroke=\"" << color << "\" stroke-width=\"2\"";
        if (!dash.empty())
            output << " stroke-dasharray=\"" << dash << "\"";
        output << " points=\"";
        for (size_t i = 0; i < n; ++i) {
            if (i != 0)
                output << " ";
            output << x_position(rp[i]) << "," << y_position(values[i]);
        }
        output << "\"/>\n";
        for (size_t i = 0; i < n; ++i) {
            output << "<circle cx=\"" << x_position(rp[i]) << "\" cy=\"" << y_position(values[i])
                   << "\" r=\"" << radius << "\" fill=\"" << color << "\"/>\n";
        }
    };
    auto draw_error_bars = [&](const std::vector<double>& values,
                               const std::vector<double>& errors,
                               const std::string& color,
                               const std::string& id) {
        constexpr double cap_width = 4.0;
        output << "<g id=\"" << id << "\">\n";
        for (size_t i = 0; i < n; ++i) {
            if (id == "mock-error-bars" && mock_npairs[i] < minimum_pair_count)
                continue;
            const double x = x_position(rp[i]);
            const double low_y = y_position(values[i] - errors[i]);
            const double high_y = y_position(values[i] + errors[i]);
            output << "<line x1=\"" << x << "\" y1=\"" << low_y << "\" x2=\"" << x
                   << "\" y2=\"" << high_y << "\" stroke=\"" << color
                   << "\" stroke-width=\"1.5\"/>\n"
                   << "<line x1=\"" << x - cap_width << "\" y1=\"" << low_y << "\" x2=\""
                   << x + cap_width << "\" y2=\"" << low_y << "\" stroke=\"" << color
                   << "\" stroke-width=\"1.5\"/>\n"
                   << "<line x1=\"" << x - cap_width << "\" y1=\"" << high_y << "\" x2=\""
                   << x + cap_width << "\" y2=\"" << high_y << "\" stroke=\"" << color
                   << "\" stroke-width=\"1.5\"/>\n";
        }
        output << "</g>\n";
    };

    draw_series(reference_wp, "#888888", "4,4", 3.0);
    draw_error_bars(reference_wp, reference_error, "#888888", "reference-error-bars");
    if (has_fit) {
        draw_series(scaled_reference, "#1565c0", "", 3.5);
        draw_error_bars(
            scaled_reference, scaled_reference_error, "#1565c0", "fit-scaled-reference-error-bars"
        );
    }
    draw_series(mock_wp, "#d84315", "", 4.0);
    draw_error_bars(mock_wp, mock_wp_error, "#d84315", "mock-error-bars");
    for (size_t i = 0; i < n; ++i) {
        if (mock_npairs[i] >= minimum_pair_count)
            continue;
        const double x = x_position(rp[i]);
        const double y = y_position(mock_wp[i]);
        constexpr double excluded_radius = 6.0;
        output << "<line x1=\"" << x - excluded_radius << "\" y1=\"" << y - excluded_radius
               << "\" x2=\"" << x + excluded_radius << "\" y2=\"" << y + excluded_radius
               << "\" stroke=\"#222\" stroke-width=\"2\"/>\n"
               << "<line x1=\"" << x - excluded_radius << "\" y1=\"" << y + excluded_radius
               << "\" x2=\"" << x + excluded_radius << "\" y2=\"" << y - excluded_radius
               << "\" stroke=\"#222\" stroke-width=\"2\"/>\n";
    }

    constexpr double legend_x = 520.0;
    const double legend_height = has_fit ? 118.0 : 92.0;
    output << "<rect x=\"" << legend_x - 8.0 << "\" y=\"76\" width=\"285\" height=\"" << legend_height << "\" "
              "rx=\"5\" fill=\"white\" stroke=\"#ccc\"/>\n"
           << "<line x1=\"" << legend_x << "\" y1=\"91\" x2=\"" << legend_x + 28.0
           << "\" y2=\"91\" stroke=\"#d84315\" stroke-width=\"3\"/>\n"
           << "<text x=\"" << legend_x + 38.0
           << "\" y=\"95\" font-family=\"sans-serif\" font-size=\"12\">Mock wp</text>\n";
    if (has_fit) {
        output << "<line x1=\"" << legend_x << "\" y1=\"117\" x2=\"" << legend_x + 28.0
               << "\" y2=\"117\" stroke=\"#1565c0\" stroke-width=\"3\"/>\n"
               << "<text x=\"" << legend_x + 38.0
               << "\" y=\"121\" font-family=\"sans-serif\" font-size=\"12\">Fit-scaled reference</text>\n";
    }
    const double reference_y = has_fit ? 143.0 : 117.0;
    output << "<line x1=\"" << legend_x << "\" y1=\"" << reference_y << "\" x2=\""
           << legend_x + 28.0 << "\" y2=\"" << reference_y
           << "\" stroke=\"#888888\" stroke-width=\"3\" stroke-dasharray=\"4,4\"/>\n"
           << "<text x=\"" << legend_x + 38.0 << "\" y=\"" << reference_y + 4.0
           << "\" font-family=\"sans-serif\" font-size=\"12\">Raw reference</text>\n"
           << "<text x=\"" << legend_x << "\" y=\"" << reference_y + 30.0
           << "\" font-family=\"sans-serif\" font-size=\"12\">x = excluded mock: fewer than "
           << minimum_pair_count << " pairs</text>\n"
           << "</svg>\n";

    return output.good();
}
