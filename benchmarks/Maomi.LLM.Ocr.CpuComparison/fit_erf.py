"""Reproduce the positive-coefficient rational fit used in ErfVector.

Offline experiment only. NumPy and SciPy are not runtime dependencies.
"""

import numpy as np
from scipy.special import erf


def fit():
    x = np.linspace(0.0, 4.0, 4001)
    target = erf(x)
    t = x * x
    # x P(t) ~ erf(x) Q(t), Q(0) = 1. Reweight by the previous
    # denominator to reduce bias towards the high-magnitude end.
    a = np.column_stack(
        [x * t**k for k in range(6)] + [-target * t**k for k in range(1, 7)]
    )
    weights = np.ones_like(x)
    for _ in range(10):
        coeff = np.linalg.lstsq(a * weights[:, None], target * weights, rcond=1e-15)[0]
        q = np.r_[1, coeff[6:]]
        weights = 1 / np.polynomial.polynomial.polyval(t, q)
    if not np.all(coeff > 0):
        raise ValueError("Unexpected coefficients")
    return coeff[:6], q


def horner(t, coeff):
    # Multiply two binary32 inputs in binary64 before adding and rounding.
    v = np.float32(coeff[-1])
    for c in coeff[-2::-1]:
        v = (v.astype(np.float64) * t + np.float32(c)).astype(np.float32)
    return v


if __name__ == "__main__":
    p, q = fit()
    for name, coeff in (("P", p), ("Q", q)):
        print(name, "descending", [format(c, ".9g") for c in coeff[::-1]])
    x = np.linspace(0, 4, 2_000_001, dtype=np.float32)
    t = x * x
    result = np.minimum(1, x * horner(t, p) / horner(t, q))
    result[-1] = 1
    error = np.abs(result - erf(x.astype(np.float64)))
    print("grid max absolute error", error.max(), "at", x[error.argmax()])
    if not error.max() < 6e-7:
        raise ValueError("Erf approximation outside tolerance")
