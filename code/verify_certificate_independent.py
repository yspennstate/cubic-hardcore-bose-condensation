"""Independent second exact-arithmetic cross-check of Lemma 5.2 (cubic hard-core BEC).

Uses Python arbitrary-precision Decimal arithmetic (prec=50, directed rounding)
for Machin's pi and Taylor bounds on cos and sin^2, and an independent symmetry-reduced
summation (i <= j <= k with multiplicities 1, 3, 6) at scale S = 10^12 (10^6x finer
than certificate.py), sharing zero code with certificate.py.
"""
from decimal import Decimal, getcontext, ROUND_FLOOR, ROUND_CEILING
import json
import math
from pathlib import Path

getcontext().prec = 50


def pi_bounds():
    """Rigorous lower/upper bounds on pi via Machin's formula with directed Decimal rounding."""
    def atan_inv_bounds(m):
        lo = Decimal(0)
        hi = Decimal(0)
        m_dec = Decimal(m)
        m2 = m_dec * m_dec
        pow_m = m_dec
        for j in range(40):
            denom = Decimal(2 * j + 1) * pow_m
            getcontext().rounding = ROUND_FLOOR
            t_lo = Decimal(1) / denom
            getcontext().rounding = ROUND_CEILING
            t_hi = Decimal(1) / denom
            if j % 2 == 0:
                getcontext().rounding = ROUND_FLOOR
                lo += t_lo
                getcontext().rounding = ROUND_CEILING
                hi += t_hi
            else:
                getcontext().rounding = ROUND_FLOOR
                lo -= t_hi
                getcontext().rounding = ROUND_CEILING
                hi -= t_lo
            pow_m *= m2
        getcontext().rounding = ROUND_CEILING
        hi += Decimal(1) / (Decimal(81) * pow_m)
        return lo, hi

    a5_lo, a5_hi = atan_inv_bounds(5)
    a239_lo, a239_hi = atan_inv_bounds(239)
    getcontext().rounding = ROUND_FLOOR
    p_lo = Decimal(16) * a5_lo - Decimal(4) * a239_hi
    getcontext().rounding = ROUND_CEILING
    p_hi = Decimal(16) * a5_hi - Decimal(4) * a239_lo
    return p_lo, p_hi


def cos_upper_at(x):
    """Rigorous upper bound on cos(x) for x in [0, pi] via degree-20 alternating Taylor polynomial."""
    x2 = x * x
    terms_pos = [Decimal(1)]
    terms_neg = []
    fact = Decimal(1)
    p = Decimal(1)
    for k in range(1, 11):
        fact *= Decimal(2 * k - 1) * Decimal(2 * k)
        p *= x2
        getcontext().rounding = ROUND_CEILING
        t_hi = p / fact
        getcontext().rounding = ROUND_FLOOR
        t_lo = p / fact
        if k % 2 == 0:
            terms_pos.append(t_hi)
        else:
            terms_neg.append(t_lo)
    getcontext().rounding = ROUND_CEILING
    val = sum(terms_pos, Decimal(0))
    for tn in terms_neg:
        val -= tn
    return min(Decimal(1), val)


def sin_lower_at(x):
    """Rigorous lower bound on sin(x) for x in [0, pi/2] via degree-19 alternating Taylor polynomial."""
    if x <= 0:
        return Decimal(0)
    x2 = x * x
    p = x
    fact = Decimal(1)
    getcontext().rounding = ROUND_FLOOR
    res = x
    for k in range(1, 10):
        fact *= Decimal(2 * k) * Decimal(2 * k + 1)
        p *= x2
        if k % 2 == 1:
            getcontext().rounding = ROUND_CEILING
            t_hi = p / fact
            getcontext().rounding = ROUND_FLOOR
            res -= t_hi
        else:
            getcontext().rounding = ROUND_FLOOR
            t_lo = p / fact
            res += t_lo
    return max(Decimal(0), res)


def B_upper(a, h):
    """Exact upper bound on B(r, h) = 4 - 2r - 8r^2 + 4r^3 + h*Z0(r)_+/r for r in [a, b]
    (strictly decreasing in r on (0, 1/2], so maximized at r = a)."""
    getcontext().rounding = ROUND_CEILING
    G0 = a * (Decimal(1) - a)
    Z0 = (Decimal(1) - Decimal(2) * a) ** 2 - Decimal(4) * G0 * G0
    Z0_pos = Z0 if Z0 > 0 else Decimal(0)
    return Decimal(4) - Decimal(2) * a - Decimal(8) * a * a + Decimal(4) * (a ** 3) + h * Z0_pos / a


def main():
    N = 256
    p_lo, p_hi = pi_bounds()
    assert Decimal("3.14159265") < p_lo < p_hi < Decimal("3.14159266")

    # Conservative 1D interval bounds on [j*pi/N, (j+1)*pi/N]
    # cos is decreasing on [0, pi], so max on cell j is <= cos(j * p_lo / N).
    # sin^2 is symmetric about pi/2 and increasing on [0, pi/2], so min on cell j is at dist_to_end = min(j*p_lo/N, p_lo - (j+1)*p_hi/N).
    S = 10 ** 12
    C_up = []
    W_lo = []
    half_pi = p_lo / Decimal(2)
    for j in range(N):
        getcontext().rounding = ROUND_FLOOR
        x_lo = Decimal(j) * p_lo / Decimal(N)
        getcontext().rounding = ROUND_CEILING
        x_hi = Decimal(j + 1) * p_hi / Decimal(N)
        c_u = cos_upper_at(x_lo)
        getcontext().rounding = ROUND_FLOOR
        d_end = min(x_lo, p_lo - x_hi)
        s_l = sin_lower_at(min(d_end, half_pi))
        w_l = s_l * s_l
        C_up.append(int((c_u * S).to_integral_value(rounding=ROUND_CEILING)))
        W_lo.append(int((w_l * S).to_integral_value(rounding=ROUND_FLOOR)))

    # Accumulate via independent symmetry-reduced loop i <= j <= k (mult 1, 3, 6)
    # w_p = sin^2(p1) + sin^2(p2) + sin^2(p3) >= (W_lo[i] + W_lo[j] + W_lo[k]) / S = wsum / S
    # gamma_p = (cos p1 + cos p2 + cos p3) / 3 <= (C_up[i] + C_up[j] + C_up[k]) / (3*S) = csum / (3*S)
    # f_p = (gamma_p - 1 + h)_+ <= max(0, csum - 3*S*(1 - h)) / (3*S)
    # For h = k/40 (k=10..40), 3*S*(1-h) is an exact integer because 40 | 10^12!
    # Wait: f_p^(3/2) / sqrt(w_p) <= (f_num / (3*S))^(3/2) / sqrt(wsum / S)
    #                             = sqrt(f_num^3 / (27 * S^2 * wsum))
    # Scaled by SCALE = 10^12: ceil(sqrt(f_num^3 * SCALE^2 / (27 * S^2 * wsum))) = ceil(sqrt(f_num^3 / (27 * wsum)))!
    # WHOA! Because SCALE == S == 10^12, S^2 cancels SCALE^2 identically!!
    # Check: (f_num / (3S))^(3/2) * sqrt(S / wsum) * S = f_num^(3/2) / (3*sqrt(3) * sqrt(wsum)) = sqrt(f_num^3 / (27 * wsum))!!
    # EXACT INTEGER IDENTITY: ceil(sqrt(A / B)) = 1 + isqrt((A - 1) // B) for A > 0, B > 0!
    SCALE = S
    inv_w_num = 0
    zero_corners = 0
    I_acc = [0] * 31
    h_thresh = [3 * S - (3 * S * k) // 40 for k in range(10, 41)]

    # Group by (wsum, csum) via inner loop -> super fast in pure Python (~2s for 2.83M symmetric triples!)
    for i in range(N):
        wi, ci = W_lo[i], C_up[i]
        for j in range(i, N):
            wij = wi + W_lo[j]
            cij = ci + C_up[j]
            for k in range(j, N):
                if i == j == k:
                    mult = 1
                elif i == j or j == k:
                    mult = 3
                else:
                    mult = 6
                wsum = wij + W_lo[k]
                if wsum == 0:
                    zero_corners += mult
                    continue
                # (1 / w_cell) * SCALE = (S * SCALE) / wsum
                inv_w_num += mult * ((S * SCALE + wsum - 1) // wsum)
                csum = cij + C_up[k]
                if csum > h_thresh[-1]:
                    den27 = 27 * wsum
                    for idx in range(31):
                        fnum = csum - h_thresh[idx]
                        if fnum > 0:
                            q_int = 1 + math.isqrt((fnum * fnum * fnum - 1) // den27)
                            I_acc[idx] += mult * q_int

    assert zero_corners == 8, f"Expected 8 zero corners, got {zero_corners}"

    # Rigorous corner integral bounds (exact Lemma 5.2 octant bounds on 8 corners [0, pi/N]^3):
    # On [0, a]^3 (a = pi/N), w_p = sum sin^2(p_i) >= (2/pi)^2 r^2 => 1/w <= (pi^2/4)/r^2.
    # Normalized by pi^3, 8 corners contribute <= (8/pi^3) * (pi^2/4) * (pi/2) * sqrt(3)*a = sqrt(3)*pi / N!
    # Check: sqrt(3)*pi/256 = 0.021255! Even simpler, certificate.py's conservative corner bound per corner is (3*N^2/4)/N^3 = 3/(4N) => 8 corners = 6/N = 0.0234375!
    N3 = N ** 3
    getcontext().rounding = ROUND_CEILING
    inv_w_grid = Decimal(inv_w_num) / Decimal(N3 * SCALE)
    corner_inv_w = Decimal(6) / Decimal(N)
    inv_w_total = inv_w_grid + corner_inv_w
    K_coeff = (Decimal(3) * inv_w_total - Decimal(1)) / Decimal(18)

    # Corner bound for I(h): each corner has volume (1/N)^3, f <= h, average of w^{-1/2} <= 3*N/4 => 8 corners * (h^(3/2)) * 3*N/(4*N^3) = 6 * h^(3/2) / N^2
    # Wait: even at h=1, 6/256^2 = 0.00009155!
    max_ratio = Decimal(0)
    worst_k = -1
    rows = []
    for idx, k in enumerate(range(10, 41)):
        h = Decimal(k) / Decimal(40)
        getcontext().rounding = ROUND_CEILING
        h32 = (h * h * h).sqrt()
        U_k = Decimal(I_acc[idx]) / Decimal(N3 * SCALE) + Decimal(6) * h32 / Decimal(N * N)
        row_max = Decimal(0)
        for j in range(-10, 10):
            a = max(Decimal("0.125"), h / Decimal(2) + Decimal(j) / Decimal(1600))
            b = min(Decimal("0.5"), h / Decimal(2) + Decimal(j + 1) / Decimal(1600))
            if a < b:
                getcontext().rounding = ROUND_CEILING
                num_r = Decimal("4.5") * (Decimal(1) - a) * B_upper(a, h) * U_k * U_k
                getcontext().rounding = ROUND_FLOOR
                den_r = b * ((h - b) ** 3)
                getcontext().rounding = ROUND_CEILING
                ratio = num_r / den_r
                if ratio > row_max:
                    row_max = ratio
        if row_max > max_ratio:
            max_ratio = row_max
            worst_k = k
        rows.append((k, float(U_k), float(row_max)))

    thresh = Decimal("0.915") ** 3
    ok = (zero_corners == 8 and inv_w_total <= Decimal("1.072316") and K_coeff <= Decimal("0.14") and max_ratio < thresh)
    res = {
        "N_c": N,
        "scale_S": S,
        "zero_corners": zero_corners,
        "inv_w_grid": round(float(inv_w_grid), 9),
        "inv_w_total": round(float(inv_w_total), 9),
        "K_coeff": round(float(K_coeff), 9),
        "worst_k": worst_k,
        "max_ratio": round(float(max_ratio), 9),
        "threshold_0915_cubed": float(thresh),
        "status": "VERIFIED_INDEPENDENT_EXACT" if ok else "FAILED",
    }
    print(json.dumps(res, indent=2))
    out = Path(__file__).parent / "independent_cert_summary.json"
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    assert ok, "Independent certificate check failed!"


if __name__ == "__main__":
    main()
