import numpy as np

COMP_KEYS = [
    "D_core_both", "D_core_det",
    "D_intermittent_both", "D_intermittent_det",
    "D_low_both", "D_low_det",
]
LABELS = {
    "D_core_both": "core×both",
    "D_core_det": "core×det",
    "D_intermittent_both": "inter×both",
    "D_intermittent_det": "inter×det",
    "D_low_both": "low×both",
    "D_low_det": "low×det",
}

def ols_beta1(y, x):
    X = np.column_stack([np.ones(len(y)), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(beta[1])
