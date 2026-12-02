#include "latsham.hpp"
#include "models.hpp"
#include "corrfunc_wp.hpp"
#include "pipe_protocol.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>

#define TEST_CASE2(condition, value, result, message) \
    if (!(condition)) { \
        std::cerr << "! TEST FAILED ! : " << message << "\n" \
                  << "  Test Value: " << (value) << "\n" \
                  << "  Result: " << (result) << "\n" \
                  << "  File: " << __FILE__ << ", Line: " << __LINE__ << "\n"; \
        std::abort(); \
    } else { \
        std::cout << "Test passed: " << message << ". Value: " << (value) << ", Result: " << (result) << "\n"; \
    }

#define TEST_CASE(condition, value, message) \
    if (!(condition)) { \
        std::cerr << "! TEST FAILED ! : " << message << "\n" \
                  << "  Value: " << (value) << "\n" \
                  << "  File: " << __FILE__ << ", Line: " << __LINE__ << "\n"; \
        std::abort(); \
    } else { \
        std::cout << "Test passed: " << message << ". Value: " << (value) << "\n"; \
    }

bool isclose(double a, double b, double rel_tol = 1e-6, double abs_tol = 1e-12) {
    return std::fabs(a - b) <= std::max(rel_tol * std::max(std::fabs(a), std::fabs(b)), abs_tol);
}

std::vector<double> getTestPhysicalDensities() {
    std::vector<double> densities(80); // TODO I used to go much higher densities
    for (int i = 0; i < 51; i++) {
        densities[i] = 1e-8 * pow(10, i * 0.1); 
    }
    for (int i = 51; i < 80; i++) {
        densities[i] = 1e-8 * pow(10, 50 * 0.1) * pow(10, (i-50) * 0.01); // Sample more linearly at higher densities where the function is changing more rapidly
    }
    return densities;
}

std::vector<double> getTestNormalizedDensities() {
    std::vector<double> densities(100);
    // Normalized densities from 0 to 1
    // Let's sample the extremal values a bit more
    densities[0] = 0;
    densities[1] = 0.000001;
    densities[2] = 0.00001;
    densities[3] = 0.0001;
    densities[4] = 0.001;
    densities[5] = 0.01;
    densities[6] = 0.04;
    for (int i = 7; i < 94; i++) { 
        densities[i] = i / 100.0;
    }
    densities[94] = 0.97;
    densities[95] = 0.99;
    densities[96] = 0.999;
    densities[97] = 0.9999;
    densities[98] = 0.99999;
    densities[99] = 1.0;
    return densities;
}

const std::string testdensityfile = "/mount/sirocco1/imw2293/GROUP_CAT/SelfCalGroupFinder/py/parameters/bgs_y3/halo_pca1_density_func.dat";

void test_TabulatedDensityFunction() {
    std::cout << "=== TabulatedDensityFunction TESTS ===\n";

    TabulatedDensityFunction tdf(testdensityfile);

    TEST_CASE(tdf.getSize() > 0, tdf.getSize(), "Density function should have points");

    int mid_idx = tdf.getSize() / 2;
    double value = tdf.getDensity()[mid_idx]; // Just a placeholder, replace with actual test logic
    TEST_CASE(value > 0, value, "Density should be positive in middle of distribution");
    value = tdf.getDensity()[0];
    TEST_CASE(value >= 0, value, "Density should be non-negative on left edge");
    value = tdf.getDensity()[tdf.getSize() - 1];    
    TEST_CASE(value >= 0, value, "Density should be non-negative on right edge");
    value = tdf.getDensity()[mid_idx - 5];
    double value2 = tdf.getDensity()[mid_idx + 5];
    TEST_CASE(value > value2, value2 - value, "Density should decrease as x increases");
}


void test_AMCDF_HaloICA1() {
    printf("\n=== AMCDF TESTS (HALO ICA 1) ===\n");

    AMCDF t(testdensityfile);
    double range = std::abs(t.getRightEdge() - t.getLeftEdge());
    printf("Halo ICA1 range: [%.3f, %.3f]\n", t.getLeftEdge(), t.getRightEdge());

    // Test inverted spline interpolation quality by checking smoothness and monotonicity
    std::vector<double> densities = getTestPhysicalDensities();
    double prev_val = 9999;
    bool is_smooth = true;
    bool all_finite = true;

    for (double d : densities) {
        double val = t.eval_inverse(d);
        if (!std::isfinite(val)) {
            all_finite = false;
            printf("    WARNING: Non-finite value for density %.2e\n", d);
            continue;
        }

        if (prev_val < 9999) {
            // Monotonic Test
            TEST_CASE(val <= prev_val, val, "Value should get smaller as density goes up");

            double dx = std::abs(val - prev_val);
            double ratio = dx / range;
            if (ratio > 0.3) {
                is_smooth = false;
                printf("    WARNING: Large jump detected (ratio=%.2f)\n", ratio);
            }
        }
        prev_val = val;
    }
    TEST_CASE(all_finite, all_finite, "All inverse values should be finite");
    TEST_CASE(is_smooth, is_smooth, "Spline should be reasonably smooth (no huge jumps)");
}

void test_AMCDF_GalaxyAbsMag() {
    std::cout << "\n=== AMCDF TESTS (GALAXY ABS MAG R) ===\n";

    // Now repeat for magnitudes file
    AMCDF t(GAL_MAGR_DENSITY);

    std::vector<double> densities = getTestPhysicalDensities();
    double prev_val = -9999;
    bool is_smooth = true;
    bool all_finite = true;
    for (double d : densities) {
        double mag = t.eval_inverse(d);       
        if (!std::isfinite(mag)) {
            all_finite = false;
            printf("    WARNING: Non-finite magnitude for density %.2e\n", d);
        }     

        if (prev_val > -9999 && all_finite) {
            // Monotonic Test
            TEST_CASE(mag >= prev_val, mag, "Mag should get dimmer (larger number) as density goes up"); 

            double ratio = mag / prev_val;
            if (ratio > 1.25 || ratio < 0.75) {
                is_smooth = false;
                printf("    WARNING: Large jump detected (ratio=%.2e)\n", ratio);
            }
        }
        prev_val = mag;
    }
    TEST_CASE(all_finite, all_finite, "All magnitudes from inverse spline should be finite");
    TEST_CASE(is_smooth, is_smooth, "Spline should be reasonably smooth (no huge jumps)");
}


void test_AMCDF_GalaxyGmR() {
    std::cout << "\n=== AMCDF TESTS (GALAXY COLOR g-r) ===\n";

    AMCDF t(GAL_COLOR_GMR_DENSITY);
    double range = std::abs(t.getRightEdge() - t.getLeftEdge());
    printf("g-r range: [%.3f, %.3f]\n", t.getLeftEdge(), t.getRightEdge());

    std::vector<double> densities = getTestPhysicalDensities();
    double prev_val = 9999;
    bool is_smooth = true;
    bool all_finite = true;
    for (double d : densities) {
        double val = t.eval_inverse(d);
        if (!std::isfinite(val)) {
            all_finite = false;
            printf("    WARNING: Non-finite value for density %.2e\n", d);
            continue;
        }

        if (prev_val < 9999) {
            // Monotonic Test
            TEST_CASE(val <= prev_val, val, "g-r should get smaller (bluer) as density goes up"); // Summed from high g-r (redder) down

            double dx = std::abs(val - prev_val);
            double ratio = dx / range;
            if (ratio > 0.3) {
                is_smooth = false;
                printf("    WARNING: Large jump detected (ratio=%.2f)\n", ratio);
            }
        }
        prev_val = val;
    }
    TEST_CASE(all_finite, all_finite, "All inverse values should be finite");
    TEST_CASE(is_smooth, is_smooth, "Spline should be reasonably smooth (no huge jumps)");
}

void test_AMCDF_MagBin4(const std::string& density_file, const std::string& label) {
    std::cout << "\n=== AMCDF TESTS (MAGBIN4 " << label << ") ===\n";

    AMCDF t(density_file);
    t.normalize();
    double left = t.getLeftEdge();
    double right = t.getRightEdge();
    double range = std::abs(right - left);
    printf("%s range: [%.3f, %.3f]\n", label.c_str(), left, right);

    double prev_val = -9999;
    bool increasing = true;
    bool direction_known = false;
    bool is_smooth = true;
    bool all_finite = true;
    
    std::vector<double> densities = getTestNormalizedDensities();

    for (double d : densities) {
        double prop = t.eval_inverse(d);
        if (!std::isfinite(prop)) {
            all_finite = false;
            printf("    WARNING: Non-finite value for density %.2e (%s)\n", d, label.c_str());
            continue;
        }

        if (prev_val > -9999) {
            if (!direction_known) {
                increasing = prop > prev_val;
                direction_known = true;
            }
            bool monotonic_ok = increasing ? (prop >= prev_val) : (prop <= prev_val);
            TEST_CASE2(monotonic_ok, d, prop, "CDF should be monotonic (" + label + ")");

            double dx = std::abs(prop - prev_val);
            double ratio = dx / range;
            if (ratio > 0.3) {
                is_smooth = false;
                printf("    WARNING: Large jump detected (ratio=%.2f) for %s\n", ratio, label.c_str());
            }
        }
        prev_val = prop;
    }
    TEST_CASE(all_finite, all_finite, "All inverse values should be finite (" + label + ")");
    TEST_CASE(is_smooth, is_smooth, "Inverse spline should be reasonably smooth (no huge jumps) (" + label + ")");
}

void test_AMCDF_MagBin4_Normalized() {
    test_AMCDF_MagBin4(GAL_MAGBIN4_MAGR_DENSITY, "abs mag r");
    test_AMCDF_MagBin4(GAL_MAGBIN4_C9050_DENSITY, "c9050");
    test_AMCDF_MagBin4(GAL_MAGBIN4_COLOR_GMR_DENSITY, "g-r color");
    test_AMCDF_MagBin4(GAL_MAGBIN4_DN4000_DENSITY, "dn4000");
    test_AMCDF_MagBin4(GAL_MAGBIN4_LOGHALPHA_DENSITY, "log halpha EW");
    test_AMCDF_MagBin4(GAL_MAGBIN4_LOGMSTAR_DENSITY, "logmstar");
    test_AMCDF_MagBin4(GAL_MAGBIN4_HALFLIGHT_DENSITY, "halflight radius");
}

void test_AMCDF_GalICA1() {
    std::cout << "\n=== AMCDF TESTS (GALAXY ICA 1) ===\n";

    AMCDF t(GAL_2P_ICA1_DENSITY);
    double range = abs( t.getRightEdge() - t.getLeftEdge() );
    printf("ICA1 range: [%.3f, %.3f]\n", t.getLeftEdge(), t.getRightEdge());

    printf("\n--- Testing Inverted Spline Smoothness and Monotonicity (Galaxy ICA 1) ---\n");
    std::vector<double> densities = getTestPhysicalDensities();
    double prev_val = 9999;
    bool is_smooth = true;
    bool all_finite = true;
    for (double d : densities) {
        double c1 = t.eval_inverse(d);       
        if (!std::isfinite(c1)) {
            all_finite = false;
            printf("    WARNING: Non-finite magnitude for density %.2e\n", d);
        }     

        if (prev_val < 9999 && all_finite) {
            TEST_CASE2(c1 <= prev_val, d, c1, "ICA1 should get smaller as density goes up"); 

            double dx = abs(c1 - prev_val);
            double ratio = dx / range;
            if (ratio > 0.05) {
                is_smooth = false;
                printf("    WARNING: Large jump detected (ratio=%.2e)\n", ratio);
            }
        }
        prev_val = c1;
    }
    TEST_CASE(all_finite, all_finite, "All magnitudes from inverse spline should be finite");
    TEST_CASE(is_smooth, is_smooth, "Spline should be reasonably smooth (no huge jumps)");
}

void test_GalaxyMagMatcher() {
    printf("\n=== GalaxyMagMatcher TESTS ===\n");

    auto& matcher = AbundanceMatchingRegistry::get().getMatcher(GAL_MAGR_DENSITY);

    // The sim box will start at 1.56e-8 so we need at least this low density.
    // Currently cannot handle much higher densities than 0.05
    std::vector<double> test_densities = {1e-9, 1e-8, 1e-6, 1e-4, 0.01, 0.03, 0.05}; 
    for (double dens : test_densities) {
        double mag = matcher.match(dens);
        TEST_CASE(std::isfinite(mag) && mag < -5 && mag > -30 , mag, "Matched magnitude should be finite and reasonable");
        printf("  Density=%.2e -> Mag=%.3f\n", dens, mag);
    }

    // Test that higher density gives fainter magnitude (higher number in mags)
    double mag1 = matcher.match(1e-4);
    double mag2 = matcher.match(1e-3);
    TEST_CASE(mag2 > mag1, mag2 - mag1, "Higher density should give fainter magnitude");
}

void test_Gal2PICAMatchers() {
    printf("\n=== Galaxy 2P ICA Matchers TESTS ===\n");

    auto& matcher1 = AbundanceMatchingRegistry::get().getMatcher(GAL_2P_ICA1_DENSITY);
    auto& matcher2 = AbundanceMatchingRegistry::get().getMatcher(GAL_2P_ICA2_DENSITY);

    // The sim box will start at 1.56e-8 so we need at least this low density.
    // Currently cannot handle much higher densities than 0.05
    std::vector<double> test_densities = {1e-9, 1e-8, 1e-6, 1e-4, 0.01, 0.03, 0.05}; 
    double prev1 = 9999;
    double prev2 = 9999;
    for (double dens : test_densities) {
        double v1 = matcher1.match(dens);
        double v2 = matcher2.match(dens);
        TEST_CASE(std::isfinite(v1) && v1 > -10 && v1 < 10 , v1, "Matched ICA1 value should be finite and reasonable");
        TEST_CASE(std::isfinite(v2) && v2 > -10 && v2 < 10 , v2, "Matched ICA2 value should be finite and reasonable");
        printf("  Density=%.2e -> ICA1=%.3f, ICA2=%.3f\n", dens, v1, v2);

        if (prev1 < 9999 && prev2 < 9999) {
            TEST_CASE(v1 <= prev1, v1, "ICA1 should get smaller as density goes up"); 
            TEST_CASE(v2 <= prev2, v2, "ICA2 should get smaller as density goes up"); 
            prev1 = v1;
            prev2 = v2;
        }

        Galaxy2P g;
        g.lat1 = v1;
        g.lat2 = v2;
        
    }

    // Check that when transformed back to mag/color the values are reasonable.
    // On the edges this will force me to re-abundance match the results onto the actual mag/color distributions
    // to deal with the higher-order residual correlation issue.


}

void test_Galaxy_LatentModel() {
    printf("\n=== Galaxy LatentModel TESTS ===\n");

    LatentModel model = LatentModel(GAL_2P_LATENT_MODEL_TEXT_FILE);

    // Typical galaxy values  should go to middle of a latent space
    Galaxy2P g = Galaxy2P();
    g.abs_mag_r = -20.0;
    g.color_g_r = 0.8;
    model.forward_transform(g);
    TEST_CASE(std::isfinite(g.lat1) && g.lat1 > -3 && g.lat1 < 3 , g.lat1, "Forward transform Latent value 1 should be finite and reasonable");
    TEST_CASE(std::isfinite(g.lat2) && g.lat2 > -3 && g.lat2 < 3 , g.lat2, "Forward transform Latent value 2 should be finite and reasonable");
    model.inverse_transform(g);
    TEST_CASE(isclose(g.abs_mag_r, -20.0, 1e-5), g.abs_mag_r, "Roundtrip abs_mag_r should be very close to original");
    TEST_CASE(isclose(g.color_g_r, 0.8, 1e-5), g.color_g_r, "Roundtrip color_g_r should be very close to original");

    // Inverse transform
    g.lat1 = -2.0; 
    g.lat2 = -2.0;
    model.inverse_transform(g);
    TEST_CASE(std::isfinite(g.abs_mag_r) && g.abs_mag_r > -20 , g.abs_mag_r, "Inverse transform should original property values and be finite");
    TEST_CASE(std::isfinite(g.color_g_r) && g.color_g_r < 0.75, g.color_g_r, "Inverse transform should original property values and be finite");

    /*
    g.lat1 = 5.0; // bright
    g.lat2 = 5.0; // old/red
    model.inverse_transform(g);
    TEST_CASE(std::isfinite(g.abs_mag_r) && g.abs_mag_r < -22 && g.abs_mag_r > -26 , g.abs_mag_r, "Inverse transform abs_mag_r should be finite and reasonable");
    TEST_CASE(std::isfinite(g.color_g_r) && g.color_g_r > 0.9 && g.color_g_r < 10.0 , g.color_g_r, "Inverse transform color_g_r should be finite and reasonable");
    printf("  After inverse transform with latents set: abs_mag_r=%.10f, color_g_r=%.10f\n", g.abs_mag_r, g.color_g_r);
    */
    
}

void test_Galaxy_7LatentModel() {
    printf("\n=== Galaxy 7-property LatentModel TESTS ===\n");

    LatentModel model = LatentModel(GAL_PCA_7P_M4_MODEL_TEXT_FILE);

    // Typical galaxy values for the 4th mag bin
    //  should go to middle of a latent space that is trained on this sample
    Galaxy7P g = Galaxy7P();
    g.abs_mag_r = -20.9; // middle
    g.logmstar = 10.7; // middle
    g.color_g_r = 0.6; // typical blue
    g.dn4000 = 1.4; // typical star-former
    g.halflight_radius = 3.0; // typical
    g.c9050 = 4.0;
    g.loghalpha = 1.0; // reasonable for star-former
    model.forward_transform(g);
    TEST_CASE(std::isfinite(g.lat1) && g.lat1 > -3 && g.lat1 < 3 , g.lat1, "Forward transform Latent value 1 should be finite and reasonable");
    TEST_CASE(std::isfinite(g.lat2) && g.lat2 > -3 && g.lat2 < 3 , g.lat2, "Forward transform Latent value 2 should be finite and reasonable");
    TEST_CASE(std::isfinite(g.lat3) && g.lat3 > -3 && g.lat3 < 3 , g.lat3, "Forward transform Latent value 3 should be finite and reasonable");
    TEST_CASE(std::isfinite(g.lat4) && g.lat4 > -3 && g.lat4 < 3 , g.lat4, "Forward transform Latent value 4 should be finite and reasonable");
    TEST_CASE(std::isfinite(g.lat5) && g.lat5 > -3 && g.lat5 < 3 , g.lat5, "Forward transform Latent value 5 should be finite and reasonable");
    TEST_CASE(std::isfinite(g.lat6) && g.lat6 > -3 && g.lat6 < 3 , g.lat6, "Forward transform Latent value 6 should be finite and reasonable");
    TEST_CASE(std::isfinite(g.lat7) && g.lat7 > -3 && g.lat7 < 3 , g.lat7, "Forward transform Latent value 7 should be finite and reasonable");
    model.inverse_transform(g);
    TEST_CASE(isclose(g.abs_mag_r, -20.9, 1e-5), g.abs_mag_r, "Roundtrip abs_mag_r should be very close to original");
    TEST_CASE(isclose(g.logmstar, 10.7, 1e-5), g.logmstar, "Roundtrip logmstar should be very close to original");
    TEST_CASE(isclose(g.color_g_r, 0.6, 1e-5), g.color_g_r, "Roundtrip color_g_r should be very close to original");
    TEST_CASE(isclose(g.dn4000, 1.4, 1e-5), g.dn4000, "Roundtrip dn4000 should be very close to original");
    TEST_CASE(isclose(g.halflight_radius, 3.0, 1e-5), g.halflight_radius, "Roundtrip halflight_radius should be very close to original");
    TEST_CASE(isclose(g.c9050, 4.0, 1e-5), g.c9050, "Roundtrip c9050 should be very close to original");
    TEST_CASE(isclose(g.loghalpha, 1.0, 1e-5), g.loghalpha, "Roundtrip loghalpha should be very close to original");
}


void test_Halo_LatentModel() {
    printf("\n=== Halo LatentModel TESTS ===\n");

     LatentModel model = LatentModel(HALO_4P_LATENT_MODEL_TEXT_FILE);

     // Typical halo values  should go to middle of a latent space
    Halo<Galaxy2P> h = Halo<Galaxy2P>();
    h.logmhalo = 12.0;
    h.halfmass_scale = 0.3;
    h.c = 10.0;
    h.spin = 0.1;
    model.forward_transform(h);
    TEST_CASE(std::isfinite(h.lat1) && h.lat1 > -2 && h.lat1 < 2 , h.lat1, "Forward transform Latent value 1 should be finite and reasonable");
    TEST_CASE(std::isfinite(h.lat2) && h.lat2 > -2 && h.lat2 < 2 , h.lat2, "Forward transform Latent value 2 should be finite and reasonable");
    model.inverse_transform(h);
    TEST_CASE(isclose(h.logmhalo, 12.0, 1e-5), h.logmhalo, "Roundtrip logmhalo should be very close to original");  
    TEST_CASE(isclose(h.halfmass_scale, 0.3, 1e-5), h.halfmass_scale, "Roundtrip halfmass_scale should be very close to original");

    Halo<Galaxy7P> h7 = Halo<Galaxy7P>();
    // No crash
}

void test_E2E_2P2PModel() {
    printf("\n=== End to End 2P2P Model TESTS ===\n");

    std::vector<Halo<Galaxy2P>> halos;
    for (int i = 0; i < 5; i++) {
        Halo<Galaxy2P> h;
        h.logmhalo = 13.0 - i * 0.1;
        h.halfmass_scale = 0.4; // fix
        halos.push_back(h);
    } 

    ConnectionModel_2P2P *model = new ConnectionModel_2P2P(); 
    model->load();
    model->setParamsFromList( // Identity transform in latent spaces
        {1.0, 0.0, 
         0.0, 1.0}); 

    for (Halo<Galaxy2P> &h : halos) {
        model->haloModel->forward_transform(h);
    }

    // Regardless of those halos values, the first 5 halos matched will will be extremal on the target (galaxy) density functions.
    // Let's test that we get values back that are within the limits of the raw galaxy property density functions
    // This can fail in these latent space models because of higher order correlations.
    // The model will make up galaxy ICA property combinations that may not correspond to realistic galaxies.
    // This is why we re-abundance match the raw galaxy properties unto themselves afterwards.

    // Does everything; now all the halos have all the galaxy properties according to this model
    model->match(halos); 

    TabulatedDensityFunction mag_r_density = TabulatedDensityFunction(GAL_MAGR_DENSITY);
    TabulatedDensityFunction g_r_density = TabulatedDensityFunction(GAL_COLOR_GMR_DENSITY);
    //printf("Mag r density function: min_x=%.10f, max_x=%.10f\n", mag_r_density.getLeftEdge(), mag_r_density.getRightEdge());
    //printf("G-r color density function: min_x=%.10f, max_x=%.10f\n", g_r_density.getLeftEdge(), g_r_density.getRightEdge());

    // Check that values are within the limits of them.
    for (Halo<Galaxy2P> &h : halos) {
        // mag is always backwards of what you think
        TEST_CASE(h.galaxy.abs_mag_r >= mag_r_density.getRightEdge() && h.galaxy.abs_mag_r <= mag_r_density.getLeftEdge(),
                  h.galaxy.abs_mag_r,
                  "Galaxy abs mag r should be within the limits of the density function");
        TEST_CASE(h.galaxy.color_g_r >= g_r_density.getLeftEdge() && h.galaxy.color_g_r <= g_r_density.getRightEdge(),
                  h.galaxy.color_g_r,
                  "Galaxy g-r color should be within the limits of the density function");
    }

    // Bigger halos got brighter galaxies (lower abs mag r) 
    for (size_t i = 1; i < halos.size(); i++) {
        TEST_CASE(halos[i].galaxy.abs_mag_r >= halos[i-1].galaxy.abs_mag_r,
                  halos[i].galaxy.abs_mag_r,
                  "Bigger halos should have brighter galaxies (lower abs mag r)");
    }
}

void test_E2E_2P4PModel() {
    printf("\n=== End to End 2P4P Model TESTS ===\n");

    std::vector<Halo<Galaxy2P>> halos;
    for (int i = 0; i < 5; i++) {
        Halo<Galaxy2P> h;
        h.logmhalo = 13.0 - i * 0.1;
        h.halfmass_scale = 0.4; // fix
        h.spin = 1.0; // fix
        h.c = 10.0; // fix
        halos.push_back(h);
    } 

    ConnectionModel_2P4P *model = new ConnectionModel_2P4P(); 
    model->load();

    for (Halo<Galaxy2P> &h : halos) {
        model->haloModel->forward_transform(h);
    }

    // Regardless of those halos values, the first 5 halos matched will will be extremal on the target (galaxy) density functions.
    // Let's test that we get values back that are within the limits of the raw galaxy property density functions
    // This can fail in these latent space models because of higher order correlations.
    // The model will make up galaxy ICA property combinations that may not correspond to realistic galaxies.
    // This is why we re-abundance match the raw galaxy properties unto themselves afterwards.

    // Does everything; now all the halos have all the galaxy properties according to this model
    model->match(halos); 

    TabulatedDensityFunction mag_r_density = TabulatedDensityFunction(GAL_MAGR_DENSITY);
    TabulatedDensityFunction g_r_density = TabulatedDensityFunction(GAL_COLOR_GMR_DENSITY);

    // Check that values are within the limits of them.
    for (Halo<Galaxy2P> &h : halos) {
        // mag is always backwards of what you think
        TEST_CASE(h.galaxy.abs_mag_r >= mag_r_density.getRightEdge() && h.galaxy.abs_mag_r <= mag_r_density.getLeftEdge(),
                  h.galaxy.abs_mag_r,
                  "Galaxy abs mag r should be within the limits of the density function");
        TEST_CASE(h.galaxy.color_g_r >= g_r_density.getLeftEdge() && h.galaxy.color_g_r <= g_r_density.getRightEdge(),
                  h.galaxy.color_g_r,
                  "Galaxy g-r color should be within the limits of the density function");
    }

    // Bigger halos got brighter galaxies (lower abs mag r) 
    for (size_t i = 1; i < halos.size(); i++) {
        TEST_CASE(halos[i].galaxy.abs_mag_r >= halos[i-1].galaxy.abs_mag_r,
                  halos[i].galaxy.abs_mag_r,
                  "Bigger halos should have brighter galaxies (lower abs mag r)");
    }
}

void test_E2E_DR2v0_3_7P4PModel() {
    printf("\n=== End to End DR2v0.3 7P4P Model TESTS ===\n");

    std::vector<Halo<Galaxy7P>> halos;
    for (int i = 0; i < 5; i++) {
        Halo<Galaxy7P> h;
        h.logmhalo = 13.0 - i * 0.1;
        h.halfmass_scale = 0.4; // fix
        h.spin = 1.0; // fix
        h.c = 10.0; // fix
        halos.push_back(h);
    } 

    ConnectionModel_DR2v0_3_7P4P *model = new ConnectionModel_DR2v0_3_7P4P(); 
    model->load();

    for (Halo<Galaxy7P> &h : halos) {
        model->haloModel->forward_transform(h);
    }

    // Does everything; now all the halos have all the galaxy properties according to this model
    model->match(halos); 

    // TODO more tests later
}


void test_AMCDF_Normalization() {
    AMCDF t(GAL_MAGBIN4_COLOR_GMR_DENSITY);

    auto left_before = t.getLeftEdge();
    auto right_before = t.getRightEdge();

    t.normalize();

    // Now the edges should go from 0 to 1
    auto left_after = t.eval_inverse(0.0); // Should be left edge
    auto right_after = t.eval_inverse(1.0); // Should be right edge

    TEST_CASE(isclose(left_after, left_before, 1e-6), left_after, "Extreme left after normalization should match original left edge");
    TEST_CASE(isclose(right_after, right_before, 1e-6), right_after, "Extreme right after normalization should match original right edge");
}

void test_likelihood_helpers() {
    printf("\n=== LIKELIHOOD HELPER TESTS ===\n");

    const std::vector<double> reference_wp_values = {1.0, 2.0};
    const std::vector<double> reference_covariance = {
        0.01, 0.0,
        0.0, 0.04
    };
    const std::vector<double> mock_wp = {3.0, 6.0};
    const std::vector<double> mock_wp_error = {0.1, 0.1};
    const BiasFitResult fit = fit_mock_bias(
        reference_wp_values, reference_covariance, mock_wp, mock_wp_error
    );
    TEST_CASE(fit.success, fit.bias, "Proportional mock wp should produce a valid bias fit");
    TEST_CASE(isclose(fit.bias, std::sqrt(3.0)), fit.bias, "Bias should be the square root of the fitted wp amplitude");
    TEST_CASE(fit.error_low > 0.0 && fit.error_high > 0.0, fit.error_low, "Bias fit should have finite asymmetric errors");
    TEST_CASE(isclose(fit.fit_chi2, 0.0), fit.fit_chi2, "Proportional mock wp should have zero shape chi-square");
    const std::vector<double> values = std::vector<double>{1.0, 2.0};
    const std::vector<double> covariance = std::vector<double>{0.01, 0.0, 0.0, 0.04};
    TEST_CASE(reference_wp_values == values, reference_wp_values.size(), "Reference wp values should remain unchanged after fitting");
    TEST_CASE(reference_covariance == covariance, reference_covariance.size(), "Reference covariance should remain unchanged after fitting");

    const BiasFitResult shape_mismatch = fit_mock_bias(
        reference_wp_values, reference_covariance, {3.0, 10.0}, {0.1, 0.1}
    );
    TEST_CASE(shape_mismatch.success, shape_mismatch.bias, "Shape-mismatched mock wp should still produce a bias fit");
    TEST_CASE(shape_mismatch.reduced_fit_chi2 > 0.0, shape_mismatch.reduced_fit_chi2,
              "Shape-mismatched mock wp should have nonzero reduced chi-square");

    const BiasFitResult negative = fit_mock_bias(
        reference_wp_values, reference_covariance, {-1.0, -2.0}, {0.1, 0.1}
    );
    TEST_CASE(!negative.success, negative.success, "Negative fitted amplitude should fail explicitly");
    TEST_CASE(negative.error.find("amplitude=") != std::string::npos
                  && negative.error.find("reference_wp=") != std::string::npos
                  && negative.error.find("mock_wp=") != std::string::npos
                  && negative.error.find("inverse_mock=") != std::string::npos,
              negative.error.size(),
              "Negative fitted amplitude should report wp arrays and fit intermediates");

    const BiasFitResult singular = fit_mock_bias(
        reference_wp_values, {0.0, 0.0, 0.0, 0.0}, mock_wp, {0.0, 0.0}
    );
    TEST_CASE(!singular.success, singular.success, "Singular covariance should fail explicitly");

    const BiasFitResult asymmetric = fit_mock_bias(
        reference_wp_values, {0.01, 1.0, 0.0, 0.04}, mock_wp, {0.1, 0.1}
    );
    TEST_CASE(!asymmetric.success, asymmetric.success, "Asymmetric covariance should fail explicitly");

    const BiasFitResult nonfinite = fit_mock_bias(
        reference_wp_values, reference_covariance,
        {std::numeric_limits<double>::quiet_NaN(), 1.0}, {0.1, 0.1}
    );
    TEST_CASE(!nonfinite.success, nonfinite.success, "Non-finite wp should fail explicitly");

    const BiasFitResult empty = fit_mock_bias(
        reference_wp_values, reference_covariance, {}, {}
    );
    TEST_CASE(!empty.success, empty.success, "Empty mock wp should fail explicitly");
    TEST_CASE(empty.error.find("n_mock=0") != std::string::npos,
              empty.error.size(), "Dimension failures should report input sizes");

    const double above = bias_chi2(2.0, 1.0, 0.5, 0.1, 0.2, 0.4);
    const double below = bias_chi2(0.0, 1.0, 0.5, 0.1, 0.2, 0.4);
    TEST_CASE(isclose(above, 20.0), above, "Upward residual should use measured high and mock low errors");
    TEST_CASE(isclose(below, 1.0 / 0.41), below, "Downward residual should use measured low and mock high errors");

    const std::vector<double> pair_errors = wp_pair_count_errors({40.0, 20.0}, {100, 25}, 40.0);
    TEST_CASE(pair_errors.size() == 2 && isclose(pair_errors[0], 12.0)
                  && isclose(pair_errors[1], 20.0),
              pair_errors.size(), "wp uncertainty should propagate Corrfunc Poisson pair counts");
    const std::vector<double> empty_pair_errors = wp_pair_count_errors({0.0}, {0}, 40.0);
    TEST_CASE(empty_pair_errors.size() == 1 && std::isinf(empty_pair_errors[0]), empty_pair_errors.size(),
              "wp uncertainty should retain and mark an empty pair-count bin");

    const std::vector<double> filter_reference = {10.0, 20.0, 30.0};
    const std::vector<double> filter_covariance = {
        1.0, 0.1, 0.2,
        0.1, 2.0, 0.3,
        0.2, 0.3, 3.0
    };
    const BiasFitInput filtered = select_bias_fit_bins(
        filter_reference,
        filter_covariance,
        {1.0, 2.0, 3.0},
        {0.1, 0.2, 0.3},
        {49, 50, 100},
        50
    );
    TEST_CASE(filtered.success && filtered.original_indices == std::vector<size_t>({1, 2}),
              filtered.original_indices.size(),
              "Bias-fit filtering should retain bins with at least 50 pairs");
    TEST_CASE(filtered.reference_covariance == std::vector<double>({2.0, 0.3, 0.3, 3.0}),
              filtered.reference_covariance.size(),
              "Bias-fit filtering should retain the matching full covariance submatrix");
    TEST_CASE(!select_bias_fit_bins(
                  filter_reference, filter_covariance, {1.0, 2.0, 3.0},
                  {0.1, 0.2, 0.3}, {0, 49, 50}, 50
              ).success,
              1.0, "Bias-fit filtering should reject fewer than two retained bins");

    const std::filesystem::path plot_path =
        std::filesystem::temp_directory_path() / "latsham_test_wp_bias_warning_sample_7.svg";
    const bool plot_written = write_wp_comparison_svg(
        plot_path.string(),
        {5.0, 10.0},
        {2.0, 1.0},
        {0.04, 0.0, 0.0, 0.01},
        {6.0, 2.5},
        2.75,
        2.25,
        {0.6, 0.25},
        {50, 49},
        50,
        7
    );
    TEST_CASE(plot_written, plot_written, "Bias-fit wp SVG should be written");
    std::ifstream plot_file(plot_path);
    std::ostringstream plot_contents;
    plot_contents << plot_file.rdbuf();
    const std::string plot = plot_contents.str();
    TEST_CASE(plot.find("sample 7") != std::string::npos, plot.size(),
              "Bias-fit wp SVG should identify the sample");
    TEST_CASE(plot.find("Mock wp") != std::string::npos
                  && plot.find("Fit-scaled reference") != std::string::npos
                  && plot.find("Raw reference") != std::string::npos,
              plot.size(), "Bias-fit wp SVG should compare all three curves");
    TEST_CASE(plot.find("id=\"reference-error-bars\"") != std::string::npos
                  && plot.find("id=\"mock-error-bars\"") != std::string::npos
                  && plot.find("id=\"fit-scaled-reference-error-bars\"") != std::string::npos,
              plot.size(), "Bias-fit wp SVG should include error bars for every curve");
    const std::filesystem::path failure_plot_path =
        std::filesystem::temp_directory_path() / "latsham_test_wp_bias_failure_sample_0.svg";
    const double no_fit = std::numeric_limits<double>::quiet_NaN();
    TEST_CASE(write_wp_comparison_svg(
                  failure_plot_path.string(), {5.0, 10.0}, {2.0, 1.0},
                  {0.04, 0.0, 0.0, 0.01}, {-1.0, -0.25},
                  no_fit, no_fit, {0.1, std::numeric_limits<double>::infinity()},
                  {50, 0}, 50, 0
              ),
              failure_plot_path.string(),
              "Failed bias fit should still produce a raw wp SVG");
    std::ifstream failure_plot_file(failure_plot_path);
    std::ostringstream failure_plot_contents;
    failure_plot_contents << failure_plot_file.rdbuf();
    const std::string failure_plot = failure_plot_contents.str();
    TEST_CASE(failure_plot.find("fit unavailable") != std::string::npos
                  && failure_plot.find("Fit-scaled reference") == std::string::npos
                  && failure_plot.find("id=\"mock-error-bars\"") != std::string::npos
                  && failure_plot.find("id=\"reference-error-bars\"") != std::string::npos,
              failure_plot.size(),
              "Failed bias-fit SVG should explicitly omit the unavailable fit");
    TEST_CASE(failure_plot.find("fewer than 50 pairs") != std::string::npos,
              failure_plot.size(), "Bias-fit SVG should identify excluded low-pair bins");
    TEST_CASE(!write_wp_comparison_svg(
                  plot_path.string(), {5.0}, {2.0}, {0.04}, {6.0},
                  2.75, 2.25, {0.6}, {50}, 50, 7
              ),
              plot_path.string(), "Bias-fit wp SVG should reject fewer than two bins");
    std::filesystem::remove(plot_path);
    std::filesystem::remove(failure_plot_path);
}

void test_pipe_protocol() {
    printf("\n=== PIPE PROTOCOL TESTS ===\n");

    LikelihoodResult success;
    success.success = true;
    success.lnlike = -12.5;
    const auto completed = encode_result_message(success);
    TEST_CASE(completed.size() == 14, completed.size(), "Completed response should be a header plus one double");
    TEST_CASE(completed[0] == MSG_COMPLETED, completed[0], "Successful response should be completed");
    TEST_CASE(completed[1] == TYPE_DOUBLE, completed[1], "Likelihood response should contain doubles");
    const uint32_t count = static_cast<uint32_t>(completed[2])
        | (static_cast<uint32_t>(completed[3]) << 8)
        | (static_cast<uint32_t>(completed[4]) << 16)
        | (static_cast<uint32_t>(completed[5]) << 24);
    TEST_CASE(count == 1, count, "Completed response should contain exactly one value");

    uint64_t lnlike_bits = 0;
    for (int i = 0; i < 8; ++i)
        lnlike_bits |= static_cast<uint64_t>(completed[6 + i]) << (8 * i);
    double decoded_lnlike;
    std::memcpy(&decoded_lnlike, &lnlike_bits, sizeof(decoded_lnlike));
    TEST_CASE(isclose(decoded_lnlike, success.lnlike), decoded_lnlike, "Completed response should encode the C++ lnlike");

    LikelihoodResult failure;
    failure.lnlike = 123.0;
    const auto aborted = encode_result_message(failure);
    TEST_CASE(aborted.size() == 6, aborted.size(), "Aborted response should contain no payload");
    TEST_CASE(aborted[0] == MSG_ABORTED, aborted[0], "Failed evaluation should send an abort response");
}



void test_compute_wp_synthetic() {
    printf("\n=== compute_wp SYNTHETIC TESTS ===\n");

    const double boxsize = 250.0;
    const double pimax = reference_wp::PI_MAX;
    const int nthreads = 4;
    const std::string binfile = (std::filesystem::temp_directory_path() / "latsham_test_rpbins.txt").string();

    TEST_CASE(write_rp_binfile(binfile), binfile, "rp binfile should be written");
    int nlines = 0;
    std::string line;
    std::ifstream bf(binfile);
    while (std::getline(bf, line)) ++nlines;
    TEST_CASE(nlines == reference_wp::N_RP_BINS, nlines, "rp binfile should have one line per rp bin");

    // Uniform random catalogue: wp(rp) should be consistent with zero.
    std::mt19937 rng(12345);
    std::uniform_real_distribution<double> unif(0.0, boxsize);
    std::vector<double> xyz_rand(3 * 20000);
    for (double& v : xyz_rand) v = unif(rng);

    std::vector<uint64_t> npairs_rand;
    std::vector<double> wp_rand =
        compute_wp(xyz_rand, binfile, boxsize, pimax, nthreads, &npairs_rand);
    TEST_CASE(wp_rand.size() == (size_t)reference_wp::N_RP_BINS, wp_rand.size(), "compute_wp should return one wp per rp bin");
    TEST_CASE(npairs_rand.size() == wp_rand.size(), npairs_rand.size(),
              "compute_wp should return one pair count per rp bin");
    const std::vector<double> wp_rand_errors =
        wp_pair_count_errors(wp_rand, npairs_rand, pimax);
    TEST_CASE(wp_rand_errors.size() == wp_rand.size(), wp_rand_errors.size(),
              "compute_wp pair counts should yield one Poisson error per rp bin");
    TEST_CASE(*std::min_element(npairs_rand.begin(), npairs_rand.end()) > 0,
              *std::min_element(npairs_rand.begin(), npairs_rand.end()),
              "Synthetic catalogue should contain pairs in every tested bin");

    bool all_finite = true;
    for (double w : wp_rand) all_finite = all_finite && std::isfinite(w);
    TEST_CASE(all_finite, all_finite, "wp values for a random catalogue should be finite");
    TEST_CASE(std::fabs(wp_rand[0]) < 1.0, wp_rand[0], "wp in the first bin for a random catalogue should be consistent with zero");

    // Clustered catalogue: satellites placed at rp inside the first bin around random seeds.
    // This adds a pair excess in bin 0 of roughly 4 Mpc/h, well above the random-catalogue noise.
    const int n_seeds = 200;
    const int n_sat = 50;
    const double two_pi = 2.0 * std::acos(-1.0);
    auto wrap = [boxsize](double v) {
        v = std::fmod(v, boxsize);
        if (v < 0.0) v += boxsize;
        if (v >= boxsize) v = 0.0;
        return v;
    };
    std::uniform_real_distribution<double> phi_d(0.0, two_pi);
    std::uniform_real_distribution<double> rp_d(reference_wp::RP_EDGES[0], reference_wp::RP_EDGES[1]);
    std::vector<double> xyz_clust;
    xyz_clust.reserve(3 * n_seeds * (1 + n_sat));
    for (int s = 0; s < n_seeds; ++s) {
        double cx = unif(rng), cy = unif(rng), cz = unif(rng);
        xyz_clust.insert(xyz_clust.end(), {cx, cy, cz});
        for (int k = 0; k < n_sat; ++k) {
            double phi = phi_d(rng), r = rp_d(rng);
            xyz_clust.insert(xyz_clust.end(), {wrap(cx + r * std::cos(phi)), wrap(cy + r * std::sin(phi)), cz});
        }
    }

    std::vector<double> wp_clust = compute_wp(xyz_clust, binfile, boxsize, pimax, nthreads);
    TEST_CASE(wp_clust.size() == (size_t)reference_wp::N_RP_BINS, wp_clust.size(), "compute_wp should return one wp per rp bin for a clustered catalogue");
    TEST_CASE(wp_clust[0] - wp_rand[0] > 2.0, wp_clust[0] - wp_rand[0], "Clustered catalogue should have a positive wp excess in the first bin over a random catalogue");

    // Invalid inputs must return an empty result.
    std::vector<double> bad_size(10, 1.0);
    TEST_CASE(compute_wp(bad_size, binfile, boxsize, pimax, nthreads).empty(), bad_size.size(), "Position array whose length is not a multiple of 3 should return empty");
    std::vector<double> out_of_box = {300.0, 10.0, 10.0};
    TEST_CASE(compute_wp(out_of_box, binfile, boxsize, pimax, nthreads).empty(), out_of_box[0], "Position outside the box should return empty");

    std::filesystem::remove(binfile);
}

int main () {
    gsl_set_error_handler_off();
    test_TabulatedDensityFunction();
    test_AMCDF_HaloICA1();
    test_AMCDF_GalaxyAbsMag();
    test_AMCDF_GalaxyGmR();
    test_AMCDF_GalICA1();
    test_AMCDF_Normalization();
    test_AMCDF_MagBin4_Normalized();
    test_Galaxy_LatentModel();
    test_Galaxy_7LatentModel();
    test_Halo_LatentModel();
    test_GalaxyMagMatcher();
    test_Gal2PICAMatchers();
    test_E2E_2P2PModel();
    test_E2E_2P4PModel();
    test_E2E_DR2v0_3_7P4PModel();
    test_likelihood_helpers();
    test_pipe_protocol();
    test_compute_wp_synthetic();
    

    std::cout << "=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=" << std::endl;
    std::cout << "All tests passed successfully." << std::endl;
    std::cout << "=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=" << std::endl;
    return 0;
}