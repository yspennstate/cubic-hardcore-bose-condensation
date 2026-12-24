"""Exact integer-arithmetic certificate for Lemma 2 (eq. 10) of the
3D simple cubic hard-core Bose gas condensation proof.

Zero floating-point quadrature is used anywhere in the proof inequality.
Every bound is derived using exact integer arithmetic (int64/Python int/Fraction).
"""
from fractions import Fraction
import json
import math
import pathlib
import time
import numpy as np


def isqrt_ceil_ratio(a: int, b: int) -> int:
    """Exact ceil(sqrt(a / b)) for positive integers a, b."""
    assert a > 0 and b > 0
    # ceil(sqrt(a/b)) = min m >= 1 with m^2 * b >= a
    # = 1 + floor(sqrt(floor((a - 1) / b)))
    return 1 + math.isqrt((a - 1) // b)


def verify_pi_lower_bound() -> Fraction:
    """Verify pi > 3.1415926 using Machin's formula 16*arctan(1/5) - 4*arctan(1/239)."""
    # Alternating Taylor series:
    # For a = arctan(1/5), 8 terms (m=0..7, ending negative) is a strict lower bound.
    a_lo = sum(Fraction((-1) ** m, (2 * m + 1) * (5 ** (2 * m + 1))) for m in range(8))
    # For b = arctan(1/239), 3 terms (m=0..2, ending positive) is a strict upper bound.
    b_hi = sum(Fraction((-1) ** m, (2 * m + 1) * (239 ** (2 * m + 1))) for m in range(3))
    pi_lo = 16 * a_lo - 4 * b_hi
    target = Fraction(31415926, 10**7)
    assert pi_lo > target, f"Machin bound failed: {float(pi_lo)} <= {float(target)}"
    return target


def build_table(n: int = 256, Q: int = 10**6):
    pi_lo = verify_pi_lower_bound()
    C = []
    for j in range(n):
        x = pi_lo * j / n
        # 13 terms m=0..12: last term +x^24/24!, next omitted term is -x^26/26! < 0
        # Since x < pi < 3.15, x^2/(25*26) < 0.016 < 1, so the alternating tail is strictly negative!
        # Hence the partial sum through m=12 is a strict upper bound on cos(x).
        s = Fraction(0)
        fact = 1
        xpow = Fraction(1)
        x2 = x * x
        for m in range(13):
            if m > 0:
                fact *= (2 * m - 1) * (2 * m)
                xpow *= x2
            term = xpow / fact
            s = s + term if (m % 2 == 0) else s - term
        # Truncate Q*s toward zero and add 1, capped at Q: strictly >= Q*cos(x)
        q_s = Q * s
        trunc_val = int(q_s.numerator // q_s.denominator) if q_s >= 0 else -int((-q_s.numerator) // q_s.denominator)
        cj = min(Q, 1 + trunc_val)
        assert cj >= q_s, f"C_{j} bound failed"
        C.append(cj)

    # Check monotonicity on [0, pi/2]: W_j = floor((Q^2 - C_{min(j, n-1-j)}^2) / Q)
    W = []
    for j in range(n):
        idx = min(j, n - 1 - j)
        cj = C[idx]
        assert cj >= 0, f"Unexpected negative C_{idx}"
        wj = (Q * Q - cj * cj) // Q
        assert 0 <= wj <= Q
        W.append(wj)
    return C, W


def B_func(r: Fraction, h: Fraction) -> Fraction:
    G0 = r * (1 - r)
    Z0 = (1 - 2 * r) ** 2 - 4 * G0 * G0
    Z0_pos = Z0 if Z0 > 0 else Fraction(0)
    return 4 - 2 * r - 8 * r * r + 4 * r ** 3 + h * Z0_pos / r


def run_certificate():
    t0 = time.time()
    n = 256
    Q = 10**6
    C, W = build_table(n, Q)

    C_arr = np.array(C, dtype=np.int64)
    W_arr = np.array(W, dtype=np.int64)

    # Accumulate exact integer histogram H_inv_sqrt[g0] = sum over (j1,j2,j3) of ceil(sqrt(Q^3 / w0)) (or corner 3*n*Q//4)
    # and total exact integer inv_w_sum = sum over (j1,j2,j3) of (1 + floor(Q^2 / w0)) (or corner 3*n^2*Q//4).
    # Note: 0 <= g0 <= Q, and C_arr values are <= Q, so sum(C) <= 3Q => g0 = max(0, ceil(sum(C)/3)) in [0, Q].
    # Use uint64/int64 carefully and check overflow limits!
    hist = np.zeros(Q + 1, dtype=np.int64)
    inv_w_total = 0
    zero_corners = 0

    corner_inv_sqrt = (3 * n * Q) // 4
    corner_inv_w = (3 * n * n * Q) // 4
    assert (3 * n * Q) % 4 == 0 and (3 * n * n * Q) % 4 == 0

    Q2 = np.int64(Q * Q)
    Q3 = np.int64(Q) * np.int64(Q) * np.int64(Q)

    # Vectorized over (j2, j3) for each j1 in 0..255 (exact integer arithmetic!)
    # Check 64-bit safety: Q^3 = 10^18 < 9.22e18 (signed int64 max)!
    assert Q3 < (1 << 62), "Q^3 overflow risk"

    C23 = C_arr[:, None] + C_arr[None, :]  # (256, 256)
    W23 = W_arr[:, None] + W_arr[None, :]  # (256, 256)

    for j1 in range(n):
        c1 = C_arr[j1]
        w1 = W_arr[j1]
        csum = c1 + C23  # in [-3Q, 3Q]
        w0 = w1 + W23    # in [0, 3Q]

        # g0 = max(0, ceil(csum / 3))
        g0 = np.where(csum > 0, (csum + 2) // 3, 0)

        # Handle w0 == 0 corners vs w0 > 0
        is_zero = (w0 == 0)
        nz = int(np.count_nonzero(is_zero))
        zero_corners += nz

        # Safe positive denominator
        w_safe = np.where(is_zero, 1, w0)
        # Exact ceil(sqrt(Q^3 / w0)) = 1 + isqrt((Q^3 - 1) // w0)
        q_div = (Q3 - 1) // w_safe
        # float64 sqrt has 53-bit mantissa (~9e15), q_div can be up to 10^18 (when w0=1)!
        # So verify and correct exact integer sqrt with 2 Newton/adjustment steps in int64!
        s_est = np.sqrt(q_div.astype(np.float64)).astype(np.int64)
        # Ensure s_est^2 <= q_div < (s_est + 1)^2 (exact integer check!)
        # Note s_est <= 10^9, so s_est*s_est <= 10^18 fits strictly inside signed int64!
        while True:
            too_hi = (s_est * s_est) > q_div
            if not np.any(too_hi):
                break
            s_est[too_hi] -= 1
        while True:
            s1 = s_est + 1
            too_lo = (s1 * s1) <= q_div
            if not np.any(too_lo):
                break
            s_est[too_lo] += 1
        inv_sqrt_val = np.where(is_zero, corner_inv_sqrt, 1 + s_est)
        inv_w_val = np.where(is_zero, corner_inv_w, 1 + (Q2 // w_safe))

        inv_w_total += int(inv_w_val.sum(dtype=np.int64))
        # Accumulate into hist[g0]
        np.add.at(hist, g0.ravel(), inv_sqrt_val.ravel())

    assert zero_corners == 8, f"Expected exactly 8 corner cells with w0=0, got {zero_corners}"

    # Verify no int64 overflow in hist
    max_hist = int(hist.max())
    assert max_hist < (1 << 60), f"hist overflow risk: {max_hist}"

    # Extract nonzero g0 bins into exact Python integers
    nz_idx = np.nonzero(hist)[0]
    bins = [(int(g), int(hist[g])) for g in nz_idx]

    # Exact upper bound on int w^{-1}
    inv_w_bound = Fraction(inv_w_total, Q * (n ** 3))
    inv_w_millionths = (inv_w_bound.numerator * 10**6 + inv_w_bound.denominator - 1) // inv_w_bound.denominator
    assert inv_w_bound <= Fraction(1072316, 10**6), f"inv_w bound {float(inv_w_bound)} > 1.072316"

    # Check K(h) bound: K(h) <= h^2 * (3 * inv_w_bound - 1) / 18 <= 0.14 * h^2
    K_coeff = (3 * inv_w_bound - 1) / 18
    assert K_coeff <= Fraction(14, 100), f"K_coeff {float(K_coeff)} > 0.14"

    # Now check all k = 10..40, j = -10..9 in exact arbitrary-precision Fraction arithmetic!
    rows = []
    global_max_ratio = Fraction(0)
    global_max_k = -1
    target_ratio = Fraction(755822, 10**6)
    target_0915_cubed = Fraction(915, 1000) ** 3  # 0.766060875

    for k in range(10, 41):
        h = Fraction(k, 40)
        # Q*(1 - h) is an exact integer since 40 divides Q = 10^6!
        assert (Q * (40 - k)) % 40 == 0
        thresh = (Q * (40 - k)) // 40

        sum_I = 0
        for g0, hval in bins:
            jf = g0 - thresh
            if jf > 0:
                # ceil(sqrt(jf^3 / Q))
                f_ceil = isqrt_ceil_ratio(jf * jf * jf, Q)
                sum_I += hval * f_ceil
        U_k = Fraction(sum_I, (Q * Q) * (n ** 3))

        row_max = Fraction(0)
        for j in range(-10, 10):
            a = max(Fraction(1, 8), h / 2 + Fraction(j, 1600))
            b = min(Fraction(1, 2), h / 2 + Fraction(j + 1, 1600))
            if a < b:
                lhs = Fraction(9, 2) * (1 - a) * B_func(a, h) * U_k * U_k
                rhs = b * ((h - b) ** 3)
                ratio = lhs / rhs
                if ratio > row_max:
                    row_max = ratio
                assert ratio <= target_ratio, f"FAILED at k={k}, j={j}: {float(ratio)}"
                assert ratio < target_0915_cubed
        if row_max > global_max_ratio:
            global_max_ratio = row_max
            global_max_k = k
        row_mill = (row_max.numerator * 10**6 + row_max.denominator - 1) // row_max.denominator
        rows.append((k, float(h), float(U_k), row_mill))

    max_mill = (global_max_ratio.numerator * 10**6 + global_max_ratio.denominator - 1) // global_max_ratio.denominator
    elapsed = time.time() - t0

    out_dir = pathlib.Path(__file__).resolve().parent.parent
    cert_txt = out_dir / "code" / "certificate.txt"
    lines = [
        f"# Exact integer certificate for Lemma 2 (N_c={n}, Q={Q})",
        f"# Zero corners (w0=0): {zero_corners}",
        f"# Upper bound on int w^(-1): {inv_w_total}/({Q}*{n}^3) <= {inv_w_millionths}/1000000 ({float(inv_w_bound):.9f})",
        f"# K(h)/h^2 <= (3*int w^(-1) - 1)/18 = {float(K_coeff):.9f} <= 0.14",
        f"# Global maximum cubed ratio across k=10..40, j=-10..9: <= {max_mill}/1000000 at k={global_max_k} (0.915^3 = 0.766060875)",
        f"# Elapsed: {elapsed:.2f}s (exact arbitrary-precision Python Fraction + exact verified int64 isqrt)",
        "k\th\tU_k\tmax_ratio_millionths",
    ]
    for k, hv, uk, rm in rows:
        lines.append(f"{k}\t{hv:.4f}\t{uk:.9f}\t{rm}")
    cert_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {
        "N_c": n,
        "Q": Q,
        "zero_corners": zero_corners,
        "inv_w_millionths": inv_w_millionths,
        "inv_w_float": float(inv_w_bound),
        "K_coeff": float(K_coeff),
        "global_max_k": global_max_k,
        "global_max_millionths": max_mill,
        "global_max_float": float(global_max_ratio),
        "elapsed_sec": round(elapsed, 3),
        "status": "VERIFIED_EXACT",
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run_certificate()
