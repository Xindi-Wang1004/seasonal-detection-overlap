# Bedford Basin identity checks

## Exact γ year-block bootstrap (256 ordered draws; self-identity pairs excluded)
|                     |             0 |
|:--------------------|--------------:|
| gamma_point         |   5.07003e-05 |
| n_draws             | 256           |
| n_valid             | 256           |
| gamma_min           |  -1.14785e-05 |
| gamma_max           |   0.000179175 |
| gamma_median        |   5.39496e-05 |
| gamma_mean          |   5.85816e-05 |
| gamma_p025          |   1.84545e-05 |
| gamma_p975          |   0.000114412 |
| frac_gamma_positive |   0.996094    |
| frac_gamma_ge_point |   0.691406    |
| frac_original_combo |   0.09375     |
| prob_original_combo |   0.09375     |
| n_below_point       |  79           |
| n_equal_point       |  24           |
| beta_a_within       |   4.75372e-05 |
| beta_a_between      |   2.97267e-05 |
| beta_a_pair         |   7.72638e-05 |
| frac_within         |   0.615258    |
| frac_between        |   0.384742    |
| term_cond_within    | nan           |

## Occupancy window split
| window                       |   core_min |   inter_min |   n_intermittent |   n_core |   beta_both |   term_codetection |   term_conditional |   term_centred_product |     beta_p |       beta_a |   beta_a_within |   beta_a_between |     gamma_FE |   term_cond_within |   term_cond_between | sign_reversal   |
|:-----------------------------|-----------:|------------:|-----------------:|---------:|------------:|-------------------:|-------------------:|-----------------------:|-----------:|-------------:|----------------:|-----------------:|-------------:|-------------------:|--------------------:|:----------------|
| primary [0.20,0.90)          |        0.9 |         0.2 |             1658 |      131 |  -0.0212697 |         -0.0503779 |         0.0123606  |              0.0167476 | -0.0631264 |  7.72638e-05 |     4.75372e-05 |      2.97267e-05 |  5.07003e-05 |         0.00760495 |          0.00475565 | True            |
| add low: [0.10,0.90)         |        0.9 |         0.1 |             3095 |      131 |  -0.0231104 |         -0.0570763 |         0.0152477  |              0.0187182 | -0.0403565 |  8.81234e-05 |     4.22209e-05 |      4.59026e-05 |  4.59175e-05 |         0.00730531 |          0.00794235 | True            |
| drop high-inter: [0.20,0.80) |        0.8 |         0.2 |             1596 |      193 |  -0.0275186 |         -0.0370224 |        -0.00614713 |              0.0156509 | -0.0648649 | -4.46865e-05 |    -8.02029e-06 |     -3.66663e-05 | -8.61348e-06 |        -0.00110328 |         -0.00504385 | False           |
| shift: [0.10,0.80)           |        0.8 |         0.1 |             3033 |      193 |  -0.0293593 |         -0.0416925 |        -0.00476629 |              0.0170995 | -0.0408059 | -3.1647e-05  |    -9.53007e-06 |     -2.21169e-05 | -1.04595e-05 |        -0.00143531 |         -0.00333099 | False           |

- γ point equals p025? False
- n below point: 79
- n positive: 255/256
- within fraction of β_a: 0.615
