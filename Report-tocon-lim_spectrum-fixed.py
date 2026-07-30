"""
Total Combined: Unified Bath Dynamics (n0 + A + B + C + D + E + F)
====================================================================
Interactive dashboard combining all RWA Long-Limit terms.
Each term plotted SEPARATELY (not summed). Transient and limit on same graph.
"""

import numpy as np
import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import CheckButtons, Slider

# ============================================================
#  SERIES TABLE & UNIFIED PARAMETERS
# ============================================================
eV2Ha = 1.0 / 27.211

SERIES_TABLE = {
    1: dict(gamma_eV=1e-6, N=3000, uimax_eV=0.1),
    2: dict(gamma_eV=1e-6, N=3000, uimax_eV=0.001),
    3: dict(gamma_eV=0.001, N=10000, uimax_eV=0.1),
    4: dict(gamma_eV=0.0025, N=3000, uimax_eV=0.1),
    5: dict(gamma_eV=0.005, N=10000, uimax_eV=0.1),
}

SERIES = 1
NPTS = 600
pick_i = 5
N_MATS = 200

TMAX_6 = [1.5e3, 1.5e4, 1.5e5, 1.5e7, 1.5e8, 1.5e9]

cfg = SERIES_TABLE[SERIES]
gamma_eV = cfg['gamma_eV']
nbath = 100 #cfg['N']
uimax_eV = cfg['uimax_eV']

kT = 0.025 * eV2Ha
beta = 1.0 / kT
w0 = 0.025 * eV2Ha
ns0 = 1.0
gam = gamma_eV * eV2Ha
u0 = uimax_eV * eV2Ha

wbath = np.linspace((0.1) ** 10, kT, nbath)
ucoup = u0 * wbath
nk0 = 1.0 / (np.exp(beta * wbath) - 1.0)

wi = wbath[pick_i]
ui = ucoup[pick_i]
ni = nk0[pick_i]

Delta = np.sum(ucoup ** 2 / (2 * wbath))

psi_a = 2 * w0 + Delta - 1j * gam / 2
psi_a_s = np.conj(psi_a)
a_val = wi

psi_c = (w0 - Delta) + 1j * (gam / 2.0)
psi_c_s = np.conj(psi_c)
alpha_c = (gam / 2.0) + 1j * (w0 + Delta)
alpha_cs = np.conj(alpha_c)

Omega_e = 2 * w0 + Delta - 1j * (gam / 2.0)
Lambda_e = w0 + Delta - 1j * (gam / 2.0)
a_e = w0
c_e = 1j * wi - alpha_c
cons_e = c_e

Lambda_d = w0 + Delta - 1j * gam / 2
Omega_d = w0 + Delta + 1j * gam / 2

Omega_f = w0 + Delta - 1j * gam / 2
Omega_f_star = np.conj(Omega_f)
Omega_diff = -1j * gam

nu_vec = 2.0 * np.pi * np.arange(1, N_MATS + 1) / beta


def safe_exp(x):
    is_scalar = np.ndim(x) == 0
    x_arr = np.atleast_1d(np.asarray(x, dtype=complex))
    rp = np.clip(np.real(x_arr), -500, 500)
    result = np.exp(rp + 1j * np.imag(x_arr))
    mask = np.abs(rp) >= 500
    if np.any(mask):
        result[mask] = 0.0
    return result[0] if is_scalar else result


print(f"Series {SERIES} | gamma={gam:.2e} Ha | wi={wi:.4e} Ha | ni={ni:.4f}")


# ============================================================
#  TERM n0: Initial bath occupation + system transient
# ============================================================
def compute_n0(t_arr):
    # This term already calculates using the pure real denominator (x^2 + g^2) forms.
    N = len(t_arr)
    delta_eff = wi - w0 - Delta
    denom = delta_eff ** 2 + (gam / 2) ** 2

    cos_fac_transient = (1+np.exp(-gam * t_arr)
                         - 2.0 * np.exp(-gam * t_arr / 2) * np.cos(delta_eff * t_arr))
    trans = ni +(ui ** 2 *( ns0 * cos_fac_transient / denom))
    lim = np.full(N, ni + ui ** 2 * ns0 / denom)

    return {'n0_total': trans, 'n0_lim': lim}


# ============================================================
#  TERM A: Evaluated with Combined Conjugate Pairs
# ============================================================
def compute_A(t_arr):
    N = len(t_arr)
    psi, ps = psi_a, psi_a_s
    ui2 = ui**2
    u0_2 = u0**2
    overall = gam / (2 * np.pi)

    # ---------------- A1 ----------------
    pref_1 = ui2 * (ps**2 * psi) * u0_2 / (4 * beta * w0**2)
    const_1 = 8 * np.real(psi**3) / gam
    numer_1 = (
        ps**2 * psi * np.exp(1j * (a_val - psi) * t_arr)
        - psi**2 * ps * np.exp(-1j * (a_val - ps) * t_arr)
    )
    time_1 = numer_1 / (ps - psi)
    T1 = pref_1 * (const_1 - time_1)
    L1_val = pref_1 * const_1

    # ---------------- A2 ----------------
    pref_2 = ui2 * np.pi**2 * u0_2 / (2 * beta * w0**2)
    nu = nu_vec[:, None]
    t = t_arr[None, :]

    c1 = 4 * np.pi * psi**3 * ps**2 / (gam * (psi**2 + nu**2))
    c2 = 2 * np.pi * psi**3 * ps**2 * np.exp(1j * (a_val - psi) * t) / (gam * (psi**2 + nu**2))
    c3 = 2 * np.pi * ps**3 * psi**2 * np.exp(-1j * (a_val - ps) * t) / (gam * (ps**2 + nu**2))
    c4 = 2 * np.pi * 1j * nu**2 / ((psi + 1j * nu) * (ps + 1j * nu))
    c5 = np.pi * 1j * nu**2 * np.exp(1j * (a_val + 1j * nu) * t) / ((psi + 1j * nu) * (ps + 1j * nu))
    c6 = np.pi * 1j * nu**2 * np.exp(-1j * (a_val - 1j * nu) * t) / ((psi - 1j * nu) * (ps - 1j * nu))

    T2 = pref_2 * np.sum(c1 - c2 - c3 - c4 + c5 + c6, axis=0)
    L2_val = pref_2 * np.sum(c1 - c4, axis=0)

    # ---------------- A3 ----------------
    pref_3 = ui2 * np.pi**3 * u0_2 / (8 * w0**2)
    abspsi2 = np.abs(psi)**2
    const_3 = 8 * abspsi2 / gam
    numer_3 = abspsi2 * (
        np.exp(1j * (a_val - psi) * t_arr)
        - np.exp(-1j * (a_val - ps) * t_arr)
    )
    time_3 = numer_3 / (ps - psi)
    T3 = +pref_3 * (const_3 - time_3)
    L3_val = +pref_3 * const_3

    # ---------------- Total ----------------
    A_total = -overall * np.real(T1 + T2 + T3)
    A_lim_val = -overall * np.real(L1_val + L2_val + L3_val)

    return {
        "A_total": A_total,
        "A_lim": np.full(N, A_lim_val),
    }

# ============================================================
#  TERM B: standard time factor mapping
# ============================================================
def compute_B(t_arr):
    N = len(t_arr)
    Om = w0 + Delta - 1j * gam / 2.0
    Oms = np.conj(Om)
    ui2 = ui ** 2

    prefactor = ui2 * gam ** 3 / (8.0 * np.pi * w0 ** 2)
    denom = (wi - w0 - Delta) ** 2 + (gam ** 2 / 4.0)
    time_factor = (1.0 - np.exp(-1j * gam * t_arr)
                   - 2.0 * np.exp(-gam * t_arr / 2.0) * np.cos((w0 + Delta - wi) * t_arr)) / denom

    nu = nu_vec
    term_n = 1.0 / (2.0 * (-1j * nu - Om) * (-1j * nu - Oms)) - Om / (1j * gam * (Om ** 2 + nu ** 2))
    matsubara_sum = np.sum(term_n)

    bracket = (np.pi / gam
               - (2.0 * np.pi * 1j / beta) * (1.0 / np.abs(Om) ** 2 - 1.0 / (1j * gam * Om))
               - (4.0 * np.pi * 1j / beta) * matsubara_sum)

    B_trans = np.real(prefactor * time_factor * bracket)
    B_lim_val = np.real(prefactor * (1.0 / denom) * bracket)
    return {'B_total': B_trans, 'B_lim': np.full(N, B_lim_val)}


# ============================================================
#  TERM C: Combined Analytically to Stabilize Resonances
# ============================================================
def compute_C(t_arr):
    N = len(t_arr)
    psi, ps = psi_c, psi_c_s
    alpha, alphas = alpha_c, alpha_cs
    wj = wi
    ui2 = ui ** 2

    exp_iwjt = np.exp(1j * wj * t_arr)
    exp_miwjt = np.exp(-1j * wj * t_arr)
    exp_alphat = np.exp(-alpha * t_arr)
    exp_alpsat = np.exp(-alphas * t_arr)
    exp_joint = np.exp(-(alpha + alphas) * t_arr)
    
    # Intrinsic parameters mapped to instructions
    x = wj - w0 + Delta
    g = gam / 2.0
    denom_res = x**2 + g**2

    nu_2d = nu_vec[:, None]
    t_2d = t_arr[None, :]

    l1 = (ui2 / beta) * (
            (2 - np.exp(1j * (psi - wj) * t_arr)) / (psi * (wj - psi) ** 2)
            + (2 - np.exp(-1j * (ps - wj) * t_arr)) / (ps * (wj - ps) ** 2)
            + gam * (1 - np.cos(wj * t_arr)) / (psi * ps * wj ** 2))

    sum2 = np.sum(
        psi * (2 - np.exp(1j * (psi - wj) * t_2d)) / ((psi ** 2 + nu_2d ** 2) * (wj - psi) ** 2)
        - ps * (2 - np.exp(-1j * (ps - wj) * t_2d)) / ((ps ** 2 + nu_2d ** 2) * (wj - ps) ** 2)
        + 1j * nu_2d * (2 - np.exp(-(nu_2d + 1j * wj) * t_2d)) / (
                    (psi - 1j * nu_2d) * (ps - 1j * nu_2d) * (wj - 1j * nu_2d) ** 2)
        - 1j * nu_2d * (2 - np.exp(-(nu_2d + 1j * wj).conjugate() * t_2d)) / (
                    (psi + 1j * nu_2d) * (ps + 1j * nu_2d) * (wj + 1j * nu_2d) ** 2), axis=0)
    l2 = (gam * ui2 / (np.pi * beta)) * sum2

    l3 = -0.5 * ui2 * (
            (2 - np.exp(1j * (psi - wj) * t_arr)) / (wj - psi) ** 2
            + (2 - np.exp(-1j * (ps - wj) * t_arr)) / (wj - ps) ** 2
    ) - (ui2 / (beta * denom_res)) * (
                 np.exp(-alpha * t_arr + 1j * psi * t_arr) / psi
                 + np.exp(-alphas * t_arr - 1j * ps * t_arr) / ps)

    sum4 = np.sum(
        psi * (exp_joint + 1 - np.exp(-alpha * t_2d + 1j * psi * t_2d)) / (psi ** 2 + nu_2d ** 2)
        - ps * (exp_joint + 1 - np.exp(-alphas * t_2d - 1j * ps * t_2d)) / (ps ** 2 + nu_2d ** 2)
        + 1j * nu_2d * (exp_joint + 1 - np.exp(-alpha * t_2d - nu_2d * t_2d)) / ((psi - 1j * nu_2d) * (ps - 1j * nu_2d))
        - 1j * nu_2d * (exp_joint + 1 - np.exp(-alphas * t_2d - nu_2d * t_2d)) / (
                    (psi + 1j * nu_2d) * (ps + 1j * nu_2d)), axis=0)
    l4_5 = (gam * ui2 / (np.pi * beta * denom_res)) * sum4 + (ui2 / (2 * denom_res)) * (
            np.exp(-alpha * t_arr + 1j * psi * t_arr) + np.exp(-alphas * t_arr - 1j * ps * t_arr))

    l6_a = (np.exp(-alpha * t_arr + 1j * psi * t_arr) - 1 - np.exp(-alpha * t_arr + 1j * wj * t_arr)) / (
                psi * (wj - psi) * (1j * (wj - psi - Delta) - gam / 2))
    l6_b = (np.exp(-alphas * t_arr - 1j * ps * t_arr) - 1 - np.exp(-alpha * t_arr + 1j * wj * t_arr)) / (
                ps * (wj - ps) * (1j * (wj - ps - Delta) - gam / 2))
    l6_c = (exp_alphat - 1 - np.exp(-alpha * t_arr + 1j * wj * t_arr) + exp_iwjt) / (
                wj * (1j * (wj - Delta) - gam / 2) * psi * ps)
    l6 = (ui2 / (2 * beta)) * (l6_a + l6_b) + (1j * gam * ui2 / (2 * beta)) * l6_c

    sum7 = np.sum(
        -psi * (np.exp(-alpha * t_2d + 1j * psi * t_2d) - 1 - np.exp(-alpha * t_2d + 1j * wj * t_2d)) / (
                    (psi ** 2 + nu_2d ** 2) * (wj - psi) * (1j * (wj - psi - Delta) - gam / 2))
        + ps * (np.exp(-alphas * t_2d - 1j * ps * t_2d) - 1 - np.exp(-alpha * t_2d + 1j * wj * t_2d)) / (
                    (ps ** 2 + nu_2d ** 2) * (wj - ps) * (1j * (wj - ps - Delta) - gam / 2))
        - 1j * nu_2d * (np.exp(-alpha * t_2d - nu_2d * t_2d) - 1 - np.exp(-alpha * t_2d + 1j * wj * t_2d)) / (
                    (psi - 1j * nu_2d) * (ps - 1j * nu_2d) * (wj - 1j * nu_2d) * (
                        1j * (wj - 1j * nu_2d - Delta) - gam / 2))
        + 1j * nu_2d * (np.exp(-alphas * t_2d - nu_2d * t_2d) - 1 - np.exp(-alpha * t_2d + 1j * wj * t_2d)) / (
                    (psi + 1j * nu_2d) * (ps + 1j * nu_2d) * (wj + 1j * nu_2d) * (
                        1j * (wj + 1j * nu_2d - Delta) - gam / 2)), axis=0)
    l7 = (gam * ui2 / (2 * beta)) * sum7

    l8_a = (np.exp(-alpha * t_arr + 1j * psi * t_arr) - 1 - np.exp(-alpha * t_arr + 1j * wj * t_arr)) / (
                (wj - psi) * (1j * (wj - psi - Delta) - gam / 2))
    l8_b = (np.exp(-alphas * t_arr - 1j * ps * t_arr) - 1 - np.exp(-alpha * t_arr + 1j * wj * t_arr)) / (
                (wj - ps) * (1j * (wj - ps - Delta) - gam / 2))
    l8 = -(ui2 / 4) * (l8_a + l8_b)

    l9_a = (np.exp(-alphas * t_arr - 1j * ps * t_arr) - 1 - np.exp(-alphas * t_arr - 1j * wj * t_arr)) / (
                ps * (wj - ps) * (-1j * (wj - ps - Delta) - gam / 2))
    l9_b = (np.exp(-alpha * t_arr + 1j * psi * t_arr) - 1 - np.exp(-alphas * t_arr - 1j * wj * t_arr)) / (
                psi * (wj - psi) * (-1j * (wj - psi - Delta) - gam / 2))
    l9 = (ui2 / (2 * beta)) * (l9_a + l9_b)

    l10_val = (exp_alpsat - 1 - np.exp(-alphas * t_arr - 1j * wj * t_arr) + exp_miwjt) / (
                wj * (-1j * (wj - Delta) - gam / 2) * psi * ps)
    l10 = -(1j * gam * ui2 / (2 * beta)) * l10_val

    sum11 = np.sum(
        -ps * (np.exp(-alphas * t_2d - 1j * ps * t_2d) - 1 - np.exp(-alphas * t_2d - 1j * wj * t_2d)) / (
                    (ps ** 2 + nu_2d ** 2) * (wj - ps) * (-1j * (wj - ps - Delta) - gam / 2))
        + psi * (np.exp(-alpha * t_2d + 1j * psi * t_2d) - 1 - np.exp(-alphas * t_2d - 1j * wj * t_2d)) / (
                    (psi ** 2 + nu_2d ** 2) * (wj - psi) * (-1j * (wj - psi - Delta) - gam / 2))
        + 1j * nu_2d * (np.exp(-alphas * t_2d - nu_2d * t_2d) - 1 - np.exp(-alphas * t_2d - 1j * wj * t_2d)) / (
                    (ps + 1j * nu_2d) * (psi + 1j * nu_2d) * (wj + 1j * nu_2d) * (
                        -1j * (wj + 1j * nu_2d - Delta) - gam / 2))
        - 1j * nu_2d * (np.exp(-alpha * t_2d - nu_2d * t_2d) - 1 - np.exp(-alphas * t_2d - 1j * wj * t_2d)) / (
                    (ps - 1j * nu_2d) * (psi - 1j * nu_2d) * (wj - 1j * nu_2d) * (
                        -1j * (wj - 1j * nu_2d - Delta) - gam / 2)), axis=0)
    l11 = (gam * ui2 / (2 * beta)) * sum11

    l12_a = (np.exp(-alphas * t_arr - 1j * ps * t_arr) - 1 - np.exp(-alphas * t_arr - 1j * wj * t_arr)) / (
                (wj - ps) * (-1j * (wj - ps - Delta) - gam / 2))
    l12_b = (np.exp(-alpha * t_arr + 1j * psi * t_arr) - 1 - np.exp(-alphas * t_arr - 1j * wj * t_arr)) / (
                (wj - psi) * (-1j * (wj - psi - Delta) - gam / 2))
    l12 = -(ui2 / 4) * (l12_a + l12_b)

    C_trans = np.real(l1 + l2 + l3 + l4_5 + l6 + l7 + l8 + l9 + l10 + l11 + l12)

    # --------------------------------===================--------------------------------
    #   LONG TIME LIMIT ANALYTIC STABILIZATION (IDENTITY-MAPPED REPLACEMENTS)
    # --------------------------------===================--------------------------------
    # Identity: 1/(wj-psi)**2 + 1/(wj-ps)**2  ->  2 * (x^2 - g^2) / (x^2 + g^2)^2
    I_l4_analytic = -ui2 * (2.0 * (x**2 - g**2) / (denom_res**2))

    # Real evaluation of remaining structures without intermediate complex roundoffs
    I_l1 = (2 * ui2 / beta) * np.real(1 / (psi * (wj - psi) ** 2) + 1 / (ps * (wj - ps) ** 2))
    I_l2 = np.real((gam * ui2 / (beta * psi * ps * wj ** 2)) * (1 - np.cos(wj * t_arr)))
    I_l3 = (2 * gam * ui2 / (np.pi * beta)) * np.real(np.sum(
        psi / ((psi ** 2 + nu_2d ** 2) * (wj - psi) ** 2) - ps / ((ps ** 2 + nu_2d ** 2) * (wj - ps) ** 2)
        + 1j * nu_2d / ((psi - 1j * nu_2d) * (ps - 1j * nu_2d) * (wj - 1j * nu_2d) ** 2)
        - 1j * nu_2d / ((psi + 1j * nu_2d) * (ps + 1j * nu_2d) * (wj + 1j * nu_2d) ** 2), axis=0))
    
    I_l5 = -(ui2 / (2 * beta)) * np.real(1 / (psi * (wj - psi) * (1j * (wj - psi - Delta) - gam / 2))
                                  + 1 / (ps * (wj - ps) * (1j * (wj - ps - Delta) - gam / 2)))
    I_l6 = -(ui2 / (2 * beta)) * np.real(1 / (ps * (wj - ps) * (-1j * (wj - ps - Delta) - gam / 2))
                                  + 1 / (psi * (wj - psi) * (-1j * (wj - psi - Delta) - gam / 2)))
    I_l7 = np.real((1j * gam * ui2 / (2 * beta)) * (-1 + np.exp(1j * wj * t_arr)) / (
                wj * (1j * (wj - Delta) - gam / 2) * psi * ps))
    I_l8 = np.real(-(1j * gam * ui2 / (2 * beta)) * (-1 + np.exp(-1j * wj * t_arr)) / (
                wj * (-1j * (wj - Delta) - gam / 2) * psi * ps))
    I_l9 = (gam * ui2 / (2 * beta)) * np.real(np.sum(
        psi / ((psi ** 2 + nu_2d ** 2) * (wj - psi) * (1j * (wj - psi - Delta) - gam / 2))
        - ps / ((ps ** 2 + nu_2d ** 2) * (wj - ps) * (1j * (wj - ps - Delta) - gam / 2))
        + 1j * nu_2d / ((psi - 1j * nu_2d) * (ps - 1j * nu_2d) * (wj - 1j * nu_2d) * (
                    1j * (wj - 1j * nu_2d - Delta) - gam / 2))
        - 1j * nu_2d / ((psi + 1j * nu_2d) * (ps + 1j * nu_2d) * (wj + 1j * nu_2d) * (
                    1j * (wj + 1j * nu_2d - Delta) - gam / 2)), axis=0)
    )
    I_l10 = (gam * ui2 / (2 * beta)) * np.real(np.sum(
        ps / ((ps ** 2 + nu_2d ** 2) * (wj - ps) * (-1j * (wj - ps - Delta) - gam / 2))
        - psi / ((psi ** 2 + nu_2d ** 2) * (wj - psi) * (-1j * (wj - psi - Delta) - gam / 2))
        - 1j * nu_2d / ((ps - 1j * nu_2d) * (psi - 1j * nu_2d) * (wj - 1j * nu_2d) * (
                    -1j * (wj - 1j * nu_2d - Delta) - gam / 2))
        + 1j * nu_2d / ((ps + 1j * nu_2d) * (psi + 1j * nu_2d) * (wj + 1j * nu_2d) * (
                    -1j * (wj + 1j * nu_2d - Delta) - gam / 2)), axis=0)
    )

    C_lim = I_l1 + I_l2 + I_l3 + I_l4_analytic + I_l5 + I_l6 + I_l7 + I_l8 + I_l9 + I_l10
    return {'C_transient': C_trans, 'C_limit': C_lim}


# ============================================================
#  TERM D: transient + long-time limit
# ============================================================
def compute_D(t_arr):
    N = len(t_arr)
    Lambda, Omega = Lambda_d, Omega_d
    prefactor = 2.0 * u0**2 * ui**2 * gam / (2 * np.pi)

    term1_num_trans = (2.0 - safe_exp(1j * (wi - Omega) * t_arr)) / (wi - Omega)

    nu = nu_vec[:, None]
    t = t_arr[None, :]
    exp_decay = safe_exp(-nu * t)

    num_mats = (safe_exp(-1j * w0 * t) - safe_exp(1j * wi * t) * exp_decay - safe_exp(1j * (wi + 1j * nu) * t) + 1.0) / (wi + 1j * nu)
    denom_f = 1.0 / (2.0 * (Omega - 1j * nu) * (1j * nu - Lambda))
    mats_trans = np.sum(1j * nu**3 * denom_f * num_mats, axis=0)

    term1_num_lim = 2.0 / (wi - Omega)
    mats_lim = np.sum(1j * nu**3 * denom_f / (wi + 1j * nu), axis=0)

    core_trans = ((2.0 * np.pi * 1j / beta) * term1_num_trans + (4.0 * np.pi * 1j / beta) * mats_trans)
    core_lim = ((2.0 * np.pi * 1j / beta) * term1_num_lim + (4.0 * np.pi * 1j / beta) * mats_lim)

    D_trans = prefactor * np.real(core_trans)
    D_lim_val = prefactor * np.real(core_lim)

    return {
        "D_transient": D_trans,
        "D_limit": np.full(N, D_lim_val),
    }

# ============================================================
#  TERM E: full transient + long-time limit
# ============================================================
def compute_E(t_arr):
    N = len(t_arr)
    prefactor = 2.0 * u0 ** 2 * ui ** 2 * gam / (2 * np.pi)
    Omega, Lambda = Omega_e, Lambda_e
    alpha, c, cons = alpha_c, c_e, cons_e

    t1_br = ((safe_exp(1j * w0 * t_arr) - safe_exp(1j * (wi - Omega) * t_arr) + 1.0) / (wi - Omega)
             - (safe_exp((-alpha + 1j * wi) * t_arr) + 1.0) / c)
    t2_br = ((safe_exp(1j * w0 * t_arr) - safe_exp(1j * (wi - Lambda) * t_arr) + 1.0) / (wi - Lambda)
             - (safe_exp((-alpha + 1j * wi) * t_arr) + 1.0) / c)

    outside = (2 * np.pi * 1j / beta) * (
            -np.conj(Omega) ** 2 / (Omega * (Omega - Lambda)) * t1_br
            - np.conj(Lambda) ** 2 / (Lambda * (Omega - Lambda)) * t2_br)

    nu = nu_vec[:, None];
    t = t_arr[None, :]
    l1 = -np.conj(Omega) ** 2 * Omega / ((Omega ** 2 + nu ** 2) * (Omega - Lambda)) * t1_br
    l2 = -np.conj(Lambda) ** 2 / ((Lambda ** 2 + nu ** 2) * (Omega - Lambda)) * t2_br
    l3_num = safe_exp(-1j * w0 * t) - safe_exp(1j * (a_e + 1j * nu) * t) - safe_exp(1j * (wi + 1j * nu) * t) + 1.0
    l3_br = l3_num / (wi + 1j * nu) - (-safe_exp((1j * wi - alpha) * t_arr) + 1.0) / cons
    l3 = -0.5 * 1j * nu ** 3 / ((Omega - 1j * nu) * (1j * nu - Lambda)) * l3_br
    l4_num = safe_exp(-1j * w0 * t) + 1.0
    l4_br = l4_num / (wi - 1j * nu) - (safe_exp((-alpha - 1j * (w0 - 1j * nu)) * t_arr)
                                       - safe_exp(-1j * (a_e - 1j * nu) * t_arr) - safe_exp(
                (1j * wi - alpha) * t_arr) + 1.0) / cons
    l4 = -0.5 * 1j * nu ** 3 / ((Omega + 1j * nu) * (1j * nu + Lambda)) * l4_br
    mats = (4 * np.pi * 1j / beta) * np.sum(l1 + l2 + l3 + l4, axis=0)
    pi_term = -np.pi * 1j * (
            -np.conj(Omega) ** 2 / (Omega - Lambda) * t1_br - np.conj(Lambda) ** 2 / (Omega - Lambda) * t2_br)
    E_trans = prefactor * np.real(outside + mats + pi_term)

    t1_inf = (safe_exp(1j * w0 * t_arr) + 1.0) / (wi - Omega) - 1.0 / c
    t2_inf = (safe_exp(1j * w0 * t_arr) + 1.0) / (wi - Lambda) - 1.0 / c
    outside_inf = (2 * np.pi * 1j / beta) * (
            -np.conj(Omega) ** 2 / (Omega * (Omega - Lambda)) * t1_inf
            - np.conj(Lambda) ** 2 / (Lambda * (Omega - Lambda)) * t2_inf)
    l1i = -np.conj(Omega) ** 2 * Omega / ((Omega ** 2 + nu ** 2) * (Omega - Lambda)) * t1_inf
    l2i = -np.conj(Lambda) ** 2 / ((Lambda ** 2 + nu ** 2) * (Omega - Lambda)) * t2_inf
    l3i_br = (safe_exp(-1j * w0 * t) + 1.0) / (wi + 1j * nu) - 1.0 / cons
    l3i = 0.5 * 1j * nu ** 3 / ((Omega - 1j * nu) * (1j * nu - Lambda)) * l3i_br
    l4i_br = (safe_exp(-1j * w0 * t) + 1.0) / (wi - 1j * nu) - 1.0 / cons
    l4i = -0.5 * 1j * nu ** 3 / ((Omega + 1j * nu) * (1j + Lambda)) * l4i_br
    mats_inf = (4 * np.pi * 1j / beta) * np.sum(l1i + l2i + l3i + l4i, axis=0)
    pi_inf = -np.pi * 1j * (
            -np.conj(Omega) ** 2 / (Omega - Lambda) * t1_inf - np.conj(Lambda) ** 2 / (Omega - Lambda) * t2_inf)
    E_lim = prefactor * np.real(outside_inf + mats_inf + pi_inf)

    return {'E_transient': E_trans, 'E_limit': np.full(N, E_lim)}


# ============================================================
#  TERM F: transient + long-time limit
# ============================================================
def compute_F(t_arr):
    N = len(t_arr)
    F_transient = np.zeros(N)
    F_infinity = np.zeros(N)

    Delta_val = Delta
    Omega_diff = w0 - Delta_val
    Omega_star = w0 + 0.5j * gam
    Omega = w0 - 0.5j * gam

    def safe_exp_local(val):
        val_c = np.asarray(val, dtype=complex)
        real_part = np.clip(np.real(val_c), -700.0, 700.0)
        imag_part = np.imag(val_c)
        return np.exp(real_part + 1j * imag_part)

    den_shared_1 = Omega_diff * (wi - 2.0 * w0 - Delta_val + 0.5j * gam) * (w0 + 2.0 * Delta_val - 1j * gam)
    den_shared_2 = (w0 + 2.0 * Delta_val + 1j * gam) * (wi - w0 + Delta_val - 0.5j * gam)
    den_2A = Omega_star * wi * (w0 - Delta_val + 0.5j * gam)

    global_factor = (2.0 * gam * (ui ** 2)) / (w0 * (wi + w0 - Omega_star))

    for it, t in enumerate(t_arr):
        exp_w0_gam = safe_exp_local(-1j * w0 * t - gam * t)
        exp_wi_w0_OmegaStar = safe_exp_local(-1j * (wi + w0 - Omega_star) * t)
        exp_2w0_Delta_wi_gam = safe_exp_local(-1j * (2.0 * w0 + Delta_val - wi) * t - 0.5 * gam * t)
        exp_2Delta = safe_exp_local(2j * Delta_val * t)
        exp_wi_w0_Delta_gam = safe_exp_local(1j * (wi - w0 + Delta_val) * t - 0.5 * gam * t)
        exp_w0_Delta_gam = safe_exp_local(1j * (w0 + Delta_val) * t - 0.5 * gam * t)
        exp_wi = safe_exp_local(1j * wi * t)

        num_shared_1 = (exp_w0_gam - exp_wi_w0_OmegaStar - exp_2w0_Delta_wi_gam + 1.0)
        num_shared_2 = (exp_2Delta - exp_wi_w0_OmegaStar - exp_wi_w0_Delta_gam + 1.0)
        num_2A = (exp_w0_Delta_gam - exp_wi_w0_OmegaStar - exp_wi + 1.0)

        frac_shared_1 = num_shared_1 / den_shared_1
        frac_shared_2 = num_shared_2 / den_shared_2
        frac_2A = num_2A / den_2A

        block1 = -0.5 * (-frac_shared_1 + frac_shared_2)
        block2 = (1.0 / beta) * (-frac_2A - frac_shared_1 + frac_shared_2)

        matsubara_sum_trans = 0.0
        matsubara_sum_inf = 0.0

        for nu_m in nu_vec:
            exp_nu = safe_exp_local(-nu_m * t)
            den_3A = ((Omega + 1j * nu_m).conjugate() * (wi + 1j * nu_m) * (w0 - Delta_val + 0.5j * gam + 1j * nu_m))
            num_3A = (exp_nu * safe_exp_local(-1j * (w0 - Omega_star) * t) - exp_wi_w0_OmegaStar - exp_nu * exp_wi + 1.0)
            frac_3A = num_3A / den_3A

            matsubara_sum_trans += (frac_3A - frac_shared_1 + frac_shared_2)

            frac_3A_inf = 1.0 / den_3A
            frac_shared_1_inf = 1.0 / den_shared_1
            frac_shared_2_inf = (1.0 + exp_2Delta) / den_shared_2
            matsubara_sum_inf += (frac_3A_inf - frac_shared_1_inf + frac_shared_2_inf)

        block3 = (2.0 / beta) * matsubara_sum_trans
        total_core_trans = block1 + block2 + block3
        F_transient[it] = np.real(global_factor * total_core_trans)

        frac_shared_1_inf = 1.0 / den_shared_1
        frac_shared_2_inf = (1.0 + exp_2Delta) / den_shared_2
        frac_2A_inf = 1.0 / den_2A

        block1_inf = -0.5 * (-frac_shared_1_inf + frac_shared_2_inf)
        block2_inf = (1.0 / beta) * (-frac_2A_inf - frac_shared_1_inf + frac_shared_2_inf)
        block3_inf = (2.0 / beta) * matsubara_sum_inf
        total_core_inf = (block1_inf + block2_inf + block3_inf)

        F_infinity[it] = np.real(global_factor * total_core_inf)

    return {
        'F_transient': F_transient,
        'F_limit': F_infinity
    }
# ============================================================
#  PRECOMPUTE ALL PANELS
# ============================================================
print(f"Precomputing {len(TMAX_6)} panels x {NPTS} pts (7 term groups)...")

panels = []
for tmax in TMAX_6:
    t = np.linspace(0.0, tmax, NPTS)
    panels.append({
        't': t, 'tmax': tmax,
        'n0': compute_n0(t),
        'A': compute_A(t),
        'B': compute_B(t),
        'C': compute_C(t),
        'D': compute_D(t),
        'E': compute_E(t),
        'F': compute_F(t),
    })
    print(f"  tmax={tmax:.1e} done")

# ============================================================
#  FIGURE SETUP & GUI LOOPS
# ============================================================
TERM_GROUPS = ['n0', 'A', 'B', 'C', 'D', 'E', 'F']
TERM_COLORS = {
    'n0': '#1f77b4', 'A': '#d95f02', 'B': '#7570b3',
    'C': '#e7298a', 'D': '#66a61e', 'E': '#e6ab02', 'F': '#a6761d',
}

TRANSIENT_KEYS = [
    'n0_total', 'A_total', 'B_total',
    'C_transient', 'D_transient', 'E_transient', 'F_transient'
]
TRANSIENT_LABELS = [
    'n0: Transient', 'A: Transient', 'B: Transient',
    'C: Transient', 'D: Transient', 'E: Transient', 'F: Transient'
]

LIMIT_KEYS = [
    'n0_lim', 'A_lim', 'B_lim',
    'C_limit', 'D_limit', 'E_limit', 'F_limit'
]
LIMIT_LABELS = [
    'n0: Limit', 'A: Limit', 'B: Limit',
    'C: Limit', 'D: Limit', 'E: Limit', 'F: Limit'
]

ALL_KEYS = TRANSIENT_KEYS + LIMIT_KEYS
ALL_LABELS = TRANSIENT_LABELS + LIMIT_LABELS
ALL_INIT = [True] * len(ALL_KEYS)

KEY_TO_TERM = {}
IS_LIMIT_KEY = {}

for k in TRANSIENT_KEYS:
    KEY_TO_TERM[k] = k.split('_')[0]
    IS_LIMIT_KEY[k] = False

for k in LIMIT_KEYS:
    KEY_TO_TERM[k] = k.split('_')[0]
    IS_LIMIT_KEY[k] = True


def p10(v):
    return int(np.floor(np.log10(abs(v)))) if v != 0 else 0


fig = plt.figure(figsize=(17, 9), facecolor='white')
fig.suptitle(
    rf'$\langle b_i^\dagger(t)b_i(t)\rangle$  Total Transient = $\Sigma$ checked transients, '
    rf'Total Limit = $\Sigma$ checked limits  |  '
    rf'Series {SERIES}: $\gamma={gamma_eV}$ eV,  '
    rf'$u_i^{{max}}={uimax_eV}$ eV,  $N={nbath}$,  $i={pick_i}$',
    fontsize=9.5)

outer = gridspec.GridSpec(1, 2, figure=fig,
                          left=0.005, right=0.995, top=0.94, bottom=0.09,
                          wspace=0.02, width_ratios=[1, 4])

plots_gs = gridspec.GridSpecFromSubplotSpec(
    2, 3, subplot_spec=outer[1], hspace=0.45, wspace=0.30)
plot_axes = [fig.add_subplot(plots_gs[r, c])
             for r in range(2) for c in range(3)]

ax_sl = plt.axes([0.018, 0.040, 0.170, 0.022])
slider = Slider(ax_sl, r'$\Delta\omega$ (eV)',
                1e-5, 0.05, valinit=0.005, color='steelblue')

chk_ax = plt.axes([0.008, 0.090, 0.185, 0.830])
chk_ax.set_facecolor('#f5f5f5')
for sp in chk_ax.spines.values(): sp.set_edgecolor('#cccccc')
checks = CheckButtons(chk_ax, ALL_LABELS, ALL_INIT)
for lbl, k in zip(checks.labels, ALL_KEYS):
    lbl.set_fontsize(7.5)
    lbl.set_color(TERM_COLORS[KEY_TO_TERM[k]])
chk_ax.set_title('Toggle terms\n(Transient terms -> Total Transient\nLimit terms -> Total Limit)',
                 fontsize=8, fontweight='bold', pad=4)

active = set(k for k, s in zip(ALL_KEYS, ALL_INIT) if s)


def redraw(_=None):
    global active
    active = {k for k, s in zip(ALL_KEYS, checks.get_status()) if s}

    dw_au = slider.val * eV2Ha
    t_cut = 1.0 / dw_au if dw_au > 0 else np.inf
    tc_exp = p10(t_cut) if t_cut < 1e35 else 99

    for idx, (ax, pd) in enumerate(zip(plot_axes, panels)):
        ax.cla()
        ax.set_facecolor('white')
        for sp in ax.spines.values():
            sp.set_edgecolor('black')
            sp.set_linewidth(0.8)

        t, tmax = pd['t'], pd['tmax']
        te = p10(tmax);
        ts = 10 ** te

        total_trans = np.zeros(NPTS)
        total_lim = np.zeros(NPTS)

        for k in active:
            tg = KEY_TO_TERM[k]
            sub_dict = pd[tg]
            if k in sub_dict:
                y_raw = sub_dict[k]
            else:
                matching_keys = [sk for sk in sub_dict.keys() if ('lim' in sk and 'lim' in k) or (
                        'trans' in sk and 'trans' in k or 'total' in sk and 'total' in k)]
                y_raw = sub_dict[matching_keys[0]] if matching_keys else 0.0

            y = np.atleast_1d(np.asarray(y_raw, dtype=float)).flatten()
            if y.size != NPTS:
                y = np.full(NPTS, float(y[0]))

            if IS_LIMIT_KEY[k] and (k in LIMIT_KEYS):
                total_lim += y
            elif (not IS_LIMIT_KEY[k]) and (k in TRANSIENT_KEYS):
                total_trans += y

        ym = max(np.max(np.abs(total_trans)) if np.any(total_trans) else 0,
                 np.max(np.abs(total_lim)) if np.any(total_lim) else 0)
        ye = p10(ym) if ym > 0 else 0
        ys = 10 ** ye

        ax.plot(t / ts, total_trans / ys, color='#1f77b4', lw=1.8, label='Total Transient')
        ax.plot(t / ts, total_lim / ys, color='#d62728', lw=1.4, ls='--', label='Total Limit')

        ax.axvline(x=2.0 / gam, color='black', linestyle=':', lw=0.8, alpha=0.5)

        ax.set_xlabel(rf'$t\ (\times10^{{{te}}}$ a.u.$)$', fontsize=8)
        ax.set_ylabel(rf'$\langle b_i^\dagger b_i\rangle\ (\times10^{{{ye}}})$', fontsize=7)
        ax.set_title(
            rf'Panel {idx + 1}: $t_{{max}}=10^{{{te}}}$ a.u.  |  '
            rf'$t_{{cut}}\approx10^{{{tc_exp}}}$',
            fontsize=7.5, pad=3)
        ax.set_xlim(0, tmax / ts)
        ax.ticklabel_format(style='plain')
        ax.tick_params(labelsize=7)

        if idx == 0:
            ax.legend(fontsize=7, loc='upper right')

    fig.canvas.draw_idle()


slider.on_changed(redraw)
checks.on_clicked(redraw)
redraw()
plt.show()