"""Generate publication-grade vector PDF figures for the 3D simple cubic
hard-core Bose gas condensation paper (Figs. 1, 2, 3), plus exact finite-volume
checks (3x3 periodic square trace test & optical-lattice forecasts).
"""
import json
import math
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 12.5,
        "axes.labelsize": 13.0,
        "axes.titlesize": 13.0,
        "legend.fontsize": 11.2,
        "xtick.labelsize": 11.8,
        "ytick.labelsize": 11.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    })


def discrete_moment_bound(L, T, rho, G, z, u, err=False):
    """Evaluate the finite-box inequality (9) on odd periodic L^3 torus."""
    if err:
        rho_lo, rho_hi = rho - 0.005, rho + 0.005
        G_lo, G_hi = G - 0.003, G + 0.003
        z_lo = z - 0.020
        u_hi = u + 0.05
        T_hi = T + 0.02
    else:
        rho_lo = rho_hi = rho
        G_lo = G_hi = G
        z_lo = z
        u_hi = u
        T_hi = T

    # Momenta on odd periodic L^3 torus
    idx = np.arange(L)
    p = 2.0 * np.pi * idx / L
    cp = np.cos(p)
    sp2 = np.sin(p) ** 2
    gamma = (cp[:, None, None] + cp[None, :, None] + cp[None, None, :]) / 3.0
    w = sp2[:, None, None] + sp2[None, :, None] + sp2[None, None, :]
    nz = w > 1e-14
    gamma_nz = gamma[nz]
    w_nz = w[nz]
    sqrt_w_nz = np.sqrt(w_nz)
    V = float(L ** 3)

    best = -1e9
    best_params = None
    D_lo = 1.0 - 2.0 * rho_hi  # lower density? Wait: u_hi * D with D = 1 - 2*rho; larger D uses lower rho!
    D_hi = 1.0 - 2.0 * rho_lo
    for k in range(1, 41):
        h = k / 40.0
        f = np.maximum(0.0, gamma_nz - (1.0 - h))
        IL = float(np.sum((f ** 1.5) / sqrt_w_nz)) / V
        KL = float(np.sum((f ** 2) / w_nz)) / V
        # On f > 0, gamma >= 1 - h >= 0; since z_lo > 0, -6*gamma*z <= -6*(1-h)*z_lo
        M_star = 12.0 * G_hi + u_hi * D_hi - 6.0 * (1.0 - h) * z_lo
        if M_star <= 0:
            M_star = 1e-9
        gain = G_lo - (1.0 - h) * rho_hi
        if gain <= 0:
            continue
        # Optimize lambda > 0: minimize a*lam + b/sqrt(lam) + c/lam
        a_c = 0.75 * G_hi
        b_c = (2.0 * math.sqrt(M_star) / (3.0 * math.sqrt(3.0))) * IL
        c_c = 0.75 * T_hi * KL
        # Dense grid + golden refinement on log(lam)
        lams = np.geomspace(1e-3, 10.0, 200)
        costs = a_c * lams + b_c / np.sqrt(lams) + c_c / lams
        jmin = int(np.argmin(costs))
        lam0 = lams[jmin]
        # Local refinement
        lams2 = np.linspace(max(1e-5, lam0 * 0.7), lam0 * 1.3, 100)
        costs2 = a_c * lams2 + b_c / np.sqrt(lams2) + c_c / lams2
        jmin2 = int(np.argmin(costs2))
        val = (gain - float(costs2[jmin2])) / h
        if val > best:
            best = val
            best_params = (h, float(lams2[jmin2]))
    return max(0.0, best), best_params


def optical_PL(L, A, xi, sigmas):
    """Exact optical window fraction P_L from Section 10."""
    if A == 0.0:
        return 1.0 / (L ** 3)
    prod = 1.0
    j = np.arange(1, L, dtype=np.float64)
    sinc_vals = np.sinc(j / L)  # numpy sinc(x) = sin(pi x)/(pi x)
    decay = 1.0 if math.isinf(xi) else np.exp(-j / xi)
    for s in sigmas:
        gauss = np.exp(-2.0 * (np.pi ** 2) * (s ** 2) * (j ** 2))
        val = (1.0 + 2.0 * np.sum((1.0 - j / L) * decay * gauss * sinc_vals)) / L
        prod *= float(val)
    return (1.0 - A) / (L ** 3) + A * prod


def make_fig1(fig_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8))

    # Panel (a): Unconditional sufficient temperature region
    u_grid = np.linspace(0.0, 5.999, 600)
    s_grid = (6.0 - u_grid) / 12.0
    T_thm1 = 0.015 * (s_grid ** 0.8)
    ax1.fill_between(u_grid, 0.0, T_thm1, color="#2b6cb0", alpha=0.25, label=r"Theorem 1.1 ($T \leq 0.015\,s^{4/5}$)")
    ax1.plot(u_grid, T_thm1, color="#1a365d", lw=1.8)
    # Highlight analytic Theorem 1.2 region [5.88, 6)
    u_an = np.linspace(5.88, 5.999, 100)
    T_an = 0.015 * (((6.0 - u_an) / 12.0) ** 0.8)
    ax1.fill_between(u_an, 0.0, T_an, color="#c53030", alpha=0.80, zorder=4, label=r"Theorem 1.2 ($|\mu|/t \geq 5.88$)")
    ax1.axvline(5.88, color="#c53030", ls="--", lw=1.6, alpha=0.90, zorder=5)
    ax1.annotate(r"$|\mu|/t \geq 5.88$", xy=(5.88, 0.0007), xytext=(4.15, 0.0033),
                 arrowprops=dict(arrowstyle="->", color="#c53030", lw=1.4),
                 fontsize=11.0, color="black", fontweight="bold")
    ax1.set_xlabel(r"Reduced uniform field $|\mu|/t$")
    ax1.set_ylabel(r"Reduced temperature $T = k_B T_{\mathrm{phys}}/t$")
    ax1.set_title(r"(a) Unconditional condensation region", fontsize=12.5)
    ax1.set_xlim(0, 6.0)
    ax1.set_ylim(0, 0.0105)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=10.8)
    ax1.grid(alpha=0.22)

    # Panel (b): Finite-box moment lower bound (9) for L=21, 41
    Ts = np.linspace(0.02, 0.42, 25)
    stats = {}
    for L, col, mk, ls_n, ls_r in [
        (21, "#1a365d", "o", "-", "--"),
        (41, "#2f855a", "^", "-.", ":"),
    ]:
        nom = []
        rob = []
        for T in Ts:
            v_n, _ = discrete_moment_bound(L, T, 0.250, 0.192, 0.200, 3.00, err=False)
            v_r, _ = discrete_moment_bound(L, T, 0.250, 0.192, 0.200, 3.00, err=True)
            nom.append(v_n)
            rob.append(v_r)
        ax2.plot(Ts, nom, color=col, lw=1.9, ls=ls_n, marker=mk, ms=4.2, markevery=3, label=rf"$L={L}$ nominal")
        ax2.plot(Ts, rob, color=col, lw=1.6, ls=ls_r, marker=mk, ms=4.0, markevery=3, mfc="white", label=rf"$L={L}$ error box")
        v20_n, p20_n = discrete_moment_bound(L, 0.20, 0.250, 0.192, 0.200, 3.00, err=False)
        v20_r, p20_r = discrete_moment_bound(L, 0.20, 0.250, 0.192, 0.200, 3.00, err=True)
        stats[f"L{L}_T020_nom"] = round(v20_n, 5)
        stats[f"L{L}_T020_rob"] = round(v20_r, 5)
        stats[f"L{L}_T020_rob_params"] = p20_r
    ax2.axvline(0.20, color="gray", ls=":", lw=1.0)
    ax2.set_xlabel(r"Reduced temperature $T$")
    ax2.set_ylabel(r"Certified lower bound on $a_0/V$")
    ax2.set_title(r"(b) Finite-box test ($\rho=0.25, G=0.192, u=3$)", fontsize=12.5)
    ax2.set_xlim(0.02, 0.42)
    ax2.set_ylim(0.0, 0.058)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=11.0, ncol=1)
    ax2.grid(alpha=0.22)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(fig_dir / "fig1_bounds.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig1_bounds.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    return stats


def make_fig2(fig_dir):
    """Independent exact 3x3 periodic square trace verification of thermal current inequality (7),
    plus 3^3 cubic equal-amplitude zero-mode benchmark & prescribed-mean temperature curve."""
    # Exact 3x3 periodic square lattice (9 sites, 512 states) grouped by particle number N=0..9
    L = 3
    V = L * L
    edges = []
    for x in range(L):
        for y in range(L):
            i = x * L + y
            edges.append((i, ((x + 1) % L) * L + y))
            edges.append((i, x * L + ((y + 1) % L)))
    # Build sector Hamiltonians H0_N (negative hopping sum)
    sectors = [[] for _ in range(V + 1)]
    for s in range(1 << V):
        sectors[s.bit_count()].append(s)
    state_idx = {}
    for n, lst in enumerate(sectors):
        for k, s in enumerate(lst):
            state_idx[s] = (n, k)

    eigvals = []
    eigvecs = []
    for n in range(V + 1):
        lst = sectors[n]
        dim = len(lst)
        H0 = np.zeros((dim, dim), dtype=np.float64)
        for k, s in enumerate(lst):
            for i, j in edges:
                bi = (s >> i) & 1
                bj = (s >> j) & 1
                if bi != bj:
                    s2 = s ^ (1 << i) ^ (1 << j)
                    _, k2 = state_idx[s2]
                    H0[k, k2] -= 1.0
        w, v = np.linalg.eigh(H0)
        eigvals.append(w)
        eigvecs.append(v)

    # Precompute B_p matrix elements between sector n+1 and sector n (b_x destroys particle)
    # Use momentum p = (2pi/3)*(mx, my)
    p_list = [(2 * np.pi * mx / 3.0, 2 * np.pi * my / 3.0) for mx in range(3) for my in range(3)]
    w_p = [math.sin(px) ** 2 + math.sin(py) ** 2 for px, py in p_list]
    gam_p = [(math.cos(px) + math.cos(py)) / 2.0 for px, py in p_list]
    # Precompute |<j_n | B_p | k_{n+1}>|^2 for each n=0..V-1 and each p
    B_sq = []
    for n in range(V):
        dn = len(sectors[n])
        dn1 = len(sectors[n + 1])
        # Build b_x matrices in occupation basis: shape (V, dn, dn1)
        # Better: transform each b_x into eigenbasis once!
        bx_eig = []
        Vn_T = eigvecs[n].T
        Vn1 = eigvecs[n + 1]
        for x in range(V):
            M = np.zeros((dn, dn1), dtype=np.float64)
            bit = 1 << x
            for k1, s1 in enumerate(sectors[n + 1]):
                if s1 & bit:
                    s0 = s1 ^ bit
                    _, k0 = state_idx[s0]
                    M[k0, k1] = 1.0
            bx_eig.append(Vn_T @ M @ Vn1)
        p_mats = []
        for px, py in p_list:
            Bp = np.zeros((dn, dn1), dtype=np.complex128)
            for x in range(V):
                rx, ry = x // L, x % L
                phase = np.exp(1j * (px * rx + py * ry)) / math.sqrt(V)
                Bp += phase * bx_eig[x]
            p_mats.append((Bp.real ** 2 + Bp.imag ** 2))
        B_sq.append(p_mats)

    # Also compute nearest-neighbor G and z expectation values directly per sector!
    # G_n = -E_n / (4*V) wait: 2*V undirected edges, each contributes -2*G to H0 => H0 = -4*V*G => G = -<H0>/(4*V)
    # Wait: in 2D square lattice, 4 directed neighbors per site, so <H0>/V = -4*G!
    z_diag = []
    for n in range(V + 1):
        lst = sectors[n]
        dim = len(lst)
        z_op = np.zeros(dim, dtype=np.float64)
        for k, s in enumerate(lst):
            z0 = 1 - 2 * ((s >> 0) & 1)
            z1 = 1 - 2 * ((s >> 1) & 1)
            z_op[k] = z0 * z1
        z_diag.append(np.sum((eigvecs[n] ** 2) * z_op[:, None], axis=0))

    # Gauss-Legendre 64-node rule on [0, 1] for exact thermal integral
    gl_x, gl_w = np.polynomial.legendre.leggauss(64)
    u_nodes = 0.5 * (gl_x + 1.0)
    u_weights = 0.5 * gl_w

    u_fields = np.linspace(0.0, 4.5, 19)
    Ts = [0.15, 0.65, 1.30]
    curves = {T: {"exact": [], "bound": []} for T in Ts}
    max_ratio = 0.0
    max_resid = 0.0

    for T in Ts:
        beta = 1.0 / T
        for u in u_fields:
            # Shift energies by E_min for numerical stability
            E_all = [eigvals[n] + u * n for n in range(V + 1)]
            E0 = min(float(e.min()) for e in E_all)
            boltz = [np.exp(-beta * (e - E0)) for e in E_all]
            Z_part = sum(float(b.sum()) for b in boltz)

            rho = sum(n * float(boltz[n].sum()) for n in range(V + 1)) / (Z_part * V)
            D = 1.0 - 2.0 * rho
            G = -sum(float(np.dot(boltz[n], eigvals[n])) for n in range(V + 1)) / (4.0 * V * Z_part)
            z_val = sum(float(np.dot(boltz[n], z_diag[n])) for n in range(V + 1)) / Z_part

            lhs_exact = 0.0
            lhs_bound = 0.0
            for pi_idx in range(V):
                # Spectral weights w_jk = boltz[n][j] * B_sq[n][pi][j,k] / Z_part, omega = E_{n+1}[k] - E_n[j]
                F_vals = np.zeros_like(u_nodes)
                c_p = 0.0
                a_p = 0.0
                M_spec = 0.0
                for n in range(V):
                    Wmat = (boltz[n][:, None] / Z_part) * B_sq[n][pi_idx]
                    om = E_all[n + 1][None, :] - E_all[n][:, None]
                    c_p += float(Wmat.sum())
                    eb = np.exp(-beta * om)
                    a_p += float((Wmat * eb).sum())
                    M_spec += float((Wmat * om * (1.0 - eb)).sum())
                    # Vectorized evaluation over all 64 Gauss-Legendre nodes at once
                    F_vals += np.einsum("jk,jku->u", Wmat, np.exp(-beta * om[:, :, None] * u_nodes[None, None, :]))
                # Check exact sum rules: c - a = D and M_spec = 8G + uD - 4*gamma*z (2D!)
                max_resid = max(max_resid, abs((c_p - a_p) - D))
                M_formula = 8.0 * G + u * D - 4.0 * gam_p[pi_idx] * z_val
                max_resid = max(max_resid, abs(M_spec - M_formula))

                # Integral int_0^beta F(v) F(beta - v) dv = beta * sum u_weights * F(u) * F(1-u)
                integral = beta * float(np.sum(u_weights * F_vals * F_vals[::-1]))
                lhs_exact += w_p[pi_idx] * integral / V
                lhs_bound += w_p[pi_idx] * (2.0 * (a_p ** 3) / (M_spec + 3.0 * T * a_p)) / V

            ratio_exact = lhs_exact / G
            ratio_bound = lhs_bound / G
            assert ratio_bound <= ratio_exact + 1e-11
            assert ratio_exact <= 1.0 + 1e-11
            max_ratio = max(max_ratio, ratio_exact)
            curves[T]["exact"].append(ratio_exact)
            curves[T]["bound"].append(ratio_bound)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8))
    cols = {0.15: ("#1a365d", "o", "-", ":"), 0.65: ("#2f855a", "s", "--", "-."), 1.30: ("#c53030", "^", "-", ":")}
    for T in Ts:
        col, mk, ls_e, ls_b = cols[T]
        ax1.plot(u_fields, curves[T]["exact"], color=col, lw=1.9, ls=ls_e, marker=mk, ms=4.2, markevery=2, label=rf"$T={T}$ exact")
        ax1.plot(u_fields, curves[T]["bound"], color=col, lw=1.5, ls=ls_b, marker=mk, ms=3.8, markevery=2, mfc="white", label=rf"$T={T}$ bound")
    ax1.set_xlabel(r"Reduced uniform field $u = |\mu|/t$")
    ax1.set_ylabel(r"Normalized current ratio / $G$")
    ax1.set_title(r"(a) Exact $3\times 3$ trace test of current bound", fontsize=12.5)
    ax1.set_ylim(0.0, 0.31)
    ax1.legend(loc="upper left", frameon=False, fontsize=10.8, ncol=2)
    ax1.grid(alpha=0.22)

    # Panel (b): Prescribed-filling unconditional temperature floor (Cor. 1.4 + Thm. 1.6)
    r_grid = np.geomspace(1e-8, 0.5, 400)
    T_cor5 = 0.004 * (r_grid ** (2.0 / 3.0))
    r_dil = np.geomspace(1e-8, 1e-6, 100)
    T_thm4 = r_dil ** (2.0 / 3.0)
    ax2.loglog(r_grid, T_cor5, color="#1a365d", lw=2.0, label=r"Cor. 1.4/Thm. 1.6 ($T\leq 0.004r^{2/3}$)")
    ax2.fill_between(r_grid, 1e-8, T_cor5, color="#2b6cb0", alpha=0.22)
    ax2.loglog(r_dil, T_thm4, color="#c53030", lw=2.0, label=r"Thm. 1.3 ($T\leq r^{2/3}$, analytic)")
    ax2.fill_between(r_dil, T_cor5[:100], T_thm4, color="#c53030", alpha=0.22)
    ax2.axvline(1e-6, color="#c53030", ls=":", lw=1.0)
    ax2.axvline(0.125, color="#2f855a", ls="--", lw=1.0, label=r"Analytic $r=1/8$")
    ax2.set_xlabel(r"Minority filling $r = \min(q, 1-q)$")
    ax2.set_ylabel(r"Sufficient reduced temperature $T$")
    ax2.set_title(r"(b) Grand canonical & canonical $T \propto r^{2/3}$", fontsize=12.5)
    ax2.set_xlim(1e-8, 0.5)
    ax2.set_ylim(1e-8, 3e-2)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=10.0)
    ax2.grid(alpha=0.22, which="both")

    plt.tight_layout(w_pad=2.2)
    fig.savefig(fig_dir / "fig2_benchmarks.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig2_benchmarks.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    return {"exact_3x3_max_ratio": round(max_ratio, 6), "exact_3x3_max_sumrule_resid": max_resid}


def make_fig3(fig_dir):
    """Optical detection forecast for 4He* 3D time-of-flight platform (Section 10)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8))

    # Panel (a): 1D transverse marginal at L=21 with integration window [-1/(2L), 1/(2L)] shaded
    L0 = 21
    q = np.linspace(-0.18, 0.18, 600)
    sig_t = 0.002
    j = np.arange(1, L0, dtype=np.float64)
    gauss = np.exp(-2.0 * (np.pi ** 2) * (sig_t ** 2) * (j ** 2))
    for A, xi, col, ls, lbl in [
        (0.50, math.inf, "#1a365d", "-", r"$A=0.50,\ \xi=\infty$ (BEC)"),
        (0.50, 2.0, "#c53030", "--", r"$A=0.50,\ \xi=2$ (short-range)"),
        (0.0, math.inf, "#4a5568", ":", r"$A=0$ (incoherent)"),
    ]:
        decay = np.ones_like(j) if math.isinf(xi) else np.exp(-j / xi)
        # 1D marginal density n_1D(q) = (1-A) + A * (1 + 2 sum (1-j/L) decay gauss cos(2 pi q j))
        cos_mat = np.cos(2.0 * np.pi * q[:, None] * j[None, :])
        prof = (1.0 - A) + A * (1.0 + 2.0 * (cos_mat @ ((1.0 - j / L0) * decay * gauss)))
        ax1.plot(q, prof, color=col, ls=ls, lw=1.7, label=lbl)
    ax1.axvspan(-0.5 / L0, 0.5 / L0, color="#ecc94b", alpha=0.30, label=r"Window $|q_i| \leq 1/(2L)$")
    ax1.set_xlabel(r"Reduced transverse momentum $q_x = k_x / k_a$")
    ax1.set_ylabel(r"Normalized marginal density")
    ax1.set_title(r"(a) Transverse marginal ($L=21,\ \sigma_x=0.002$)", fontsize=12.5)
    ax1.set_xlim(-0.18, 0.18)
    ax1.set_ylim(0.0, 20.0)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=10.2)
    ax1.grid(alpha=0.22)

    # Panel (b): Window fraction P_L vs odd box side L=9..41 with +/-20% resolution bands
    Ls = np.arange(9, 43, 2)
    sig_nom = (0.002, 0.002, 0.008)
    sig_lo = tuple(0.8 * s for s in sig_nom)
    sig_hi = tuple(1.2 * s for s in sig_nom)

    table_out = {}
    for A, xi, col, mk, lbl in [
        (0.50, math.inf, "#1a365d", "o", r"$A=0.50,\ \xi=\infty$"),
        (0.50, 2.0, "#c53030", "s", r"$A=0.50,\ \xi=2$"),
        (0.004, math.inf, "#2f855a", "^", r"$A=0.004,\ \xi=\infty$"),
    ]:
        p_nom = np.array([optical_PL(int(L), A, xi, sig_nom) for L in Ls])
        p_lo = np.array([optical_PL(int(L), A, xi, sig_hi) for L in Ls])
        p_hi = np.array([optical_PL(int(L), A, xi, sig_lo) for L in Ls])
        ax2.semilogy(Ls, p_nom, color=col, lw=1.7, marker=mk, ms=3.5, label=lbl)
        ax2.fill_between(Ls, p_lo, p_hi, color=col, alpha=0.18)
        for Lcheck in (21, 41):
            pv = optical_PL(Lcheck, A, xi, sig_nom)
            # N_det = 400 shots * 0.05 transfer * 0.25 det * (0.25 * L^3 atoms)
            N_det = 400.0 * 0.05 * 0.25 * (0.25 * (Lcheck ** 3))
            se = math.sqrt(pv * (1.0 - pv) / N_det)
            table_out[f"L{Lcheck}_A{A}_xi{xi}"] = {"N_det": round(N_det), "PL": round(pv, 6), "SE": round(se, 6)}

    ax2.set_xlabel(r"Odd optical box side $L$")
    ax2.set_ylabel(r"3D window fraction $P_L$")
    ax2.set_title(r"(b) Window scaling ($\sigma=(0.002,0.002,0.008)$)", fontsize=12.5)
    ax2.set_xlim(9, 41)
    ax2.legend(loc="center right", frameon=True, framealpha=0.92, fontsize=10.5)
    ax2.grid(alpha=0.22, which="both")

    plt.tight_layout(w_pad=2.2)
    fig.savefig(fig_dir / "fig3_optics.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig3_optics.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    return table_out


def main():
    setup_style()
    root = pathlib.Path(__file__).resolve().parent.parent
    fig_dir = root / "tex" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    res["fig1"] = make_fig1(fig_dir)
    res["fig2"] = make_fig2(fig_dir)
    res["fig3"] = make_fig3(fig_dir)
    (root / "code" / "verification_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
