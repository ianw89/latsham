# latsham
Latent model Sub-halo Abundance Matching method for studying the Galaxy Halo Connection.

When a likelihood bias-fit shape warning is triggered, latsham writes an SVG comparison of
the mock wp, raw reference wp, and fit-scaled reference wp to
`OUTPUT/LATSHAM/wp_bias_warning_sample_<sample>.svg`.
Failed bias fits also write the raw mock/reference comparison to
`OUTPUT/LATSHAM/wp_bias_failure_sample_<sample>.svg` and include the wp vectors and fit
intermediates in the reported error.
