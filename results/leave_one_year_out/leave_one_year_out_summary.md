# Bedford Basin leave-one-year-out product terms and feature-identity adjustment

Organelle-filtered matrices.

## Leave-one-year-out product terms

| analysis           | year_dropped   |   n_months |   beta_both |   term_opportunity |   term_conditional |   term_centred_product |   delta_beta |   beta_det |
|:-------------------|:---------------|-----------:|------------:|-------------------:|-------------------:|-----------------------:|-------------:|-----------:|
| full_series        | NONE           |         48 |  -0.0212697 |         -0.0503779 |         0.0123606  |              0.0167476 |    0.106127  |  0.0848575 |
| leave_one_year_out | 2014           |         36 |  -0.0176658 |         -0.0450589 |         0.0154968  |              0.0118962 |    0.0973221 |  0.0796563 |
| leave_one_year_out | 2015           |         36 |  -0.0221268 |         -0.0497547 |         0.0132424  |              0.0143854 |    0.107655  |  0.085528  |
| leave_one_year_out | 2016           |         36 |  -0.0255797 |         -0.0535975 |         0.00911247 |              0.0189053 |    0.117708  |  0.0921281 |
| leave_one_year_out | 2017           |         36 |  -0.0240104 |         -0.0436759 |         0.00273578 |              0.0169297 |    0.106583  |  0.0825728 |

- All four omissions retain beta_both < 0, co-detection < 0 and conditional > 0: True
- fraction beta_both < 0 = 1.00; co-detection < 0 = 1.00; conditional > 0 = 1.00

## Feature-identity-adjusted seasonal association of absolute abundance differences

- gamma (within-feature demeaned, weight 1/n_both) = 5.07003e-05
- year-block bootstrap 95% interval = [1.84545e-05, 0.000104803]
- fraction of bootstrap draws with gamma > 0 = 0.995
- self-identity pairs excluded in bootstrap replicates
- n_obs=360913, n_features=1658, pair-level raw beta_a=7.72638e-05
