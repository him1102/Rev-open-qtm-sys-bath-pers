import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

# ============================================================
#  PUBLICATION-QUALITY STYLE CONFIGURATION (APS/PRB STYLE)
# ============================================================
mpl.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif', 'Computer Modern Roman'],
    'text.usetex': False,  # Uses MathText/STIX engine
    'mathtext.fontset': 'stix',
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'xtick.major.size': 4,
    'ytick.major.size': 4,
    'xtick.minor.size': 2,
    'ytick.minor.size': 2,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'axes.linewidth': 0.8,
    'lines.linewidth': 1.5,
    'figure.autolayout': True,
    'savefig.dpi': 600,
    'savefig.bbox': 'tight'
})

# ============================================================
#  BASE PARAMETERS (UNIFIED SPECIFICATIONS)
# ============================================================
eV2Ha = 1.0 / 27.211

kT_eV = 0.025
kT = kT_eV * eV2Ha
beta = 1.0 / kT
w0 = 0.025 * eV2Ha
ns0 = 1.0
N_MATS = 100
nu_vec = 2.0 * np.pi * np.arange(1, N_MATS + 1) / beta

NBATH_GRID = 2000
w_max_eV = kT_eV * 1.5
w_max = w_max_eV * eV2Ha
wbath_grid = np.linspace(1e-5 * eV2Ha, w_max, NBATH_GRID)

# Target physical mode ratios requested: \omega_j / \omega_0
ratios = [0.5, 0.8, 1.0, 1.2, 1.5]

# Find grid mode frequencies closest to specified ratios
selected_modes = []
for r in ratios:
    w_target = r * w0
    idx = (np.abs(wbath_grid - w_target)).argmin()
    wj_actual = wbath_grid[idx]
    actual_ratio = wj_actual / w0
    selected_modes.append((idx, wj_actual, actual_ratio))

# ============================================================
#  ANALYTIC CORE EVALUATION FUNCTION (UNTOUCHED PHYSICS)
# ============================================================
def evaluate_mode_occupation(u0_val, gam_val, wj_local, nj_local):
    """Calculates steady-state net population shift using balanced continuum coupling."""
    uj = u0_val * (wj_local / kT)
    uj2 = uj ** 2
    u0_2 = u0_val ** 2

    Delta_val = (gam_val / (4 * np.pi)) * np.log(wbath_grid[-1] / wbath_grid[0])

    x = wj_local - w0 + Delta_val
    g = gam_val / 2.0
    denom_res = x ** 2 + g ** 2

    # --- Term n0 Baseline ---
    delta_eff = wj_local - w0 - Delta_val
    denom_base = delta_eff ** 2 + (gam_val / 2) ** 2
    n0_limit = nj_local + (uj2 * ns0 / denom_base)

    # --- Term A Limit ---
    psi_a = 2 * w0 + Delta_val - 1j * gam_val / 2
    psi_a_s = np.conj(psi_a)
    overall_A = gam_val / (2 * np.pi)
    pref_A1 = uj2 * (psi_a_s ** 2 * psi_a) * u0_2 / (4 * beta * w0 ** 2)
    const_A1 = 8 * np.real(psi_a ** 3) / gam_val
    pref_A2 = uj2 * np.pi ** 2 * u0_2 / (2 * beta * w0 ** 2)
    c1_vec = 4 * np.pi * psi_a ** 3 * psi_a_s ** 2 / (gam_val * (psi_a ** 2 + nu_vec ** 2))
    c4_vec = 2 * np.pi * 1j * nu_vec ** 2 / ((psi_a + 1j * nu_vec) * (psi_a_s + 1j * nu_vec))
    pref_A3 = uj2 * np.pi ** 3 * u0_2 / (8 * w0 ** 2)
    const_A3 = 8 * np.abs(psi_a) ** 2 / gam_val
    A_limit = -overall_A * np.real(pref_A1 * const_A1 + pref_A2 * np.sum(c1_vec - c4_vec) + pref_A3 * const_A3)

    # --- Term B Limit ---
    Om_b = w0 + Delta_val - 1j * gam_val / 2.0
    Oms_b = np.conj(Om_b)
    pref_B = uj2 * gam_val ** 3 / (8.0 * np.pi * w0 ** 2)
    denom_B = (wj_local - w0 - Delta_val) ** 2 + (gam_val ** 2 / 4.0)
    term_n_B = 1.0 / (2.0 * (-1j * nu_vec - Om_b) * (-1j * nu_vec - Oms_b)) - Om_b / (
                1j * gam_val * (Om_b ** 2 + nu_vec ** 2))
    bracket_B = (np.pi / gam_val
                 - (2.0 * np.pi * 1j / beta) * (1.0 / np.abs(Om_b) ** 2 - 1.0 / (1j * gam_val * Om_b))
                 - (4.0 * np.pi * 1j / beta) * np.sum(term_n_B))
    B_limit = np.real(pref_B * (1.0 / denom_B) * bracket_B)

    # --- Term C Limit ---
    psi_c = (w0 - Delta_val) + 1j * (gam_val / 2.0)
    psi_c_s = np.conj(psi_c)
    I_l4_analytic = -uj2 * (2.0 * (x ** 2 - g ** 2) / (denom_res ** 2))
    I_l1 = (2 * uj2 / beta) * np.real(1 / (psi_c * (wj_local - psi_c) ** 2) + 1 / (psi_c_s * (wj_local - psi_c_s) ** 2))
    I_l3 = (2 * gam_val * uj2 / (np.pi * beta)) * np.real(np.sum(
        psi_c / ((psi_c ** 2 + nu_vec ** 2) * (wj_local - psi_c) ** 2) - psi_c_s / ((psi_c_s ** 2 + nu_vec ** 2) * (wj_local - psi_c_s) ** 2)
        + 1j * nu_vec / ((psi_c - 1j * nu_vec) * (psi_c_s - 1j * nu_vec) * (wj_local - 1j * nu_vec) ** 2)
        - 1j * nu_vec / ((psi_c + 1j * nu_vec) * (psi_c_s + 1j * nu_vec) * (wj_local + 1j * nu_vec) ** 2)
    ))
    I_l5 = -(uj2 / (2 * beta)) * np.real(1 / (psi_c * (wj_local - psi_c) * (1j * (wj_local - psi_c - Delta_val) - gam_val / 2))
                                         + 1 / (psi_c_s * (wj_local - psi_c_s) * (1j * (wj_local - psi_c_s - Delta_val) - gam_val / 2)))
    I_l6 = -(uj2 / (2 * beta)) * np.real(1 / (psi_c_s * (wj_local - psi_c_s) * (-1j * (wj_local - psi_c_s - Delta_val) - gam_val / 2))
                                         + 1 / (psi_c * (wj_local - psi_c) * (-1j * (wj_local - psi_c - Delta_val) - gam_val / 2)))
    I_l9 = (gam_val * uj2 / (2 * beta)) * np.real(np.sum(
        psi_c / ((psi_c ** 2 + nu_vec ** 2) * (wj_local - psi_c) * (1j * (wj_local - psi_c - Delta_val) - gam_val / 2))
        - psi_c_s / ((psi_c_s ** 2 + nu_vec ** 2) * (wj_local - psi_c_s) * (1j * (wj_local - psi_c_s - Delta_val) - gam_val / 2))
        + 1j * nu_vec / ((psi_c - 1j * nu_vec) * (psi_c_s - 1j * nu_vec) * (wj_local - 1j * nu_vec) * (1j * (wj_local - 1j * nu_vec - Delta_val) - gam_val / 2))
        - 1j * nu_vec / ((psi_c + 1j * nu_vec) * (psi_c_s + 1j * nu_vec) * (wj_local + 1j * nu_vec) * (1j * (wj_local + 1j * nu_vec - Delta_val) - gam_val / 2))
    ))
    I_l10 = (gam_val * uj2 / (2 * beta)) * np.real(np.sum(
        psi_c_s / ((psi_c_s ** 2 + nu_vec ** 2) * (wj_local - psi_c_s) * (-1j * (wj_local - psi_c_s - Delta_val) - gam_val / 2))
        - psi_c / ((psi_c ** 2 + nu_vec ** 2) * (wj_local - psi_c) * (-1j * (wj_local - psi_c - Delta_val) - gam_val / 2))
        - 1j * nu_vec / ((psi_c_s + 1j * nu_vec) * (psi_c + 1j * nu_vec) * (wj_local + 1j * nu_vec) * (-1j * (wj_local + 1j * nu_vec - Delta_val) - gam_val / 2))
        + 1j * nu_vec / ((psi_c_s - 1j * nu_vec) * (psi_c - 1j * nu_vec) * (wj_local - 1j * nu_vec) * (-1j * (wj_local - 1j * nu_vec - Delta_val) - gam_val / 2))
    ))
    C_limit = I_l1 + I_l3 + I_l4_analytic + I_l5 + I_l6 + I_l9 + I_l10

    # --- Term D Limit ---
    Lambda_d = w0 + Delta_val - 1j * gam_val / 2
    Omega_d = w0 + Delta_val + 1j * gam_val / 2
    pref_D = 2.0 * u0_2 * uj2 * gam_val / (2 * np.pi)
    term1_num_lim = 2.0 / (wj_local - Omega_d)
    denom_f_D = 1.0 / (2.0 * (Omega_d - 1j * nu_vec) * (1j * nu_vec - Lambda_d))
    mats_lim_D = np.sum(1j * nu_vec ** 3 * denom_f_D / (wj_local + 1j * nu_vec))
    D_limit = pref_D * np.real(((2.0 * np.pi * 1j / beta) * term1_num_lim + (4.0 * np.pi * 1j / beta) * mats_lim_D))

    # --- Term E Limit ---
    Omega_e = 2 * w0 + Delta_val - 1j * (gam_val / 2.0)
    Lambda_e = w0 + Delta_val - 1j * (gam_val / 2.0)
    pref_E = 2.0 * u0_2 * uj2 * gam_val / (2 * np.pi)
    c_e = 1j * wj_local - (gam_val / 2.0 + 1j * (w0 + Delta_val))
    t1_inf = 1.0 / (wj_local - Omega_e) - 1.0 / c_e
    t2_inf = 1.0 / (wj_local - Lambda_e) - 1.0 / c_e
    outside_inf = (2 * np.pi * 1j / beta) * (
            -np.conj(Omega_e) ** 2 / (Omega_e * (Omega_e - Lambda_e)) * t1_inf
            - np.conj(Lambda_e) ** 2 / (Lambda_e * (Omega_e - Lambda_e)) * t2_inf)
    l1i = -np.conj(Omega_e) ** 2 * Omega_e / ((Omega_e ** 2 + nu_vec ** 2) * (Omega_e - Lambda_e)) * t1_inf
    l2i = -np.conj(Lambda_e) ** 2 / ((Lambda_e ** 2 + nu_vec ** 2) * (Omega_e - Lambda_e)) * t2_inf
    l3i_br = 1.0 / (wj_local + 1j * nu_vec) - 1.0 / c_e
    l3i = 0.5 * 1j * nu_vec ** 3 / ((Omega_e - 1j * nu_vec) * (1j * nu_vec - Lambda_e)) * l3i_br
    l4i_br = 1.0 / (wj_local - 1j * nu_vec) - 1.0 / c_e
    l4i = -0.5 * 1j * nu_vec ** 3 / ((Omega_e + 1j * nu_vec) * (1j * nu_vec + Lambda_e)) * l4i_br
    mats_inf = (4 * np.pi * 1j / beta) * np.sum(l1i + l2i + l3i + l4i)
    pi_inf = -np.pi * 1j * (-np.conj(Omega_e) ** 2 / (Omega_e - Lambda_e) * t1_inf - np.conj(Lambda_e) ** 2 / (Omega_e - Lambda_e) * t2_inf)
    E_limit = pref_E * np.real(outside_inf + mats_inf + pi_inf)

    # --- Term F Limit ---
    Omega_diff_f = w0 - Delta_val
    Omega_star_f = w0 + 0.5j * gam_val
    Omega_f_local = w0 - 0.5j * gam_val
    den_shared_1 = Omega_diff_f * (wj_local - 2.0 * w0 - Delta_val + 0.5j * gam_val) * (w0 + 2.0 * Delta_val - 1j * gam_val)
    den_shared_2 = (w0 + 2.0 * Delta_val + 1j * gam_val) * (wj_local - w0 + Delta_val - 0.5j * gam_val)
    den_2A = Omega_star_f * wj_local * (w0 - Delta_val + 0.5j * gam_val)
    global_factor = (2.0 * gam_val * uj2) / (w0 * (wj_local + w0 - Omega_star_f))
    frac_shared_1_inf = 1.0 / den_shared_1
    frac_shared_2_inf = 2.0 / den_shared_2
    frac_2A_inf = 1.0 / den_2A
    block1_inf = -0.5 * (-frac_shared_1_inf + frac_shared_2_inf)
    block2_inf = (1.0 / beta) * (-frac_2A_inf - frac_shared_1_inf + frac_shared_2_inf)
    matsubara_sum_inf = 0.0
    for nu_m in nu_vec:
        den_3A = ((Omega_f_local + 1j * nu_m).conjugate() * (wj_local + 1j * nu_m) * (w0 - Delta_val + 0.5j * gam_val + 1j * nu_m))
        matsubara_sum_inf += (1.0 / den_3A - frac_shared_1_inf + frac_shared_2_inf)
    F_limit = np.real(global_factor * (block1_inf + block2_inf + (2.0 / beta) * matsubara_sum_inf))

    corrections_total = A_limit + B_limit + C_limit + D_limit + E_limit + F_limit
    net_total = n0_limit + corrections_total

    return net_total

# ============================================================
#  COMPUTE SWEEPS FOR SPECIFIED MODES
# ============================================================
N_SWEEP = 200
u0_sweep_eV = np.linspace(0.001, 0.15, N_SWEEP)
gamma_sweep_eV = np.linspace(1e-5, 0.015, N_SWEEP)

linestyles = ['-', '--', '-.', ':', (0, (3, 1, 1, 1))]
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

# --- DATA GENERATION FOR FIGURE 1: \langle b_j^\dagger b_j \rangle_\infty vs u_0 ---
results_fig1 = []
for idx, wj_val, r_act in selected_modes:
    nj_val = 1.0 / (np.exp(beta * wj_val) - 1.0)
    net_u0 = []
    for u_ev in u0_sweep_eV:
        g_ev_dynamic = (2.0 * np.pi * NBATH_GRID * (u_ev ** 2)) / w_max_eV
        net_l = evaluate_mode_occupation(u_ev * eV2Ha, g_ev_dynamic * eV2Ha, wj_val, nj_val)
        net_u0.append(net_l)
    results_fig1.append((r_act, net_u0))

# --- DATA GENERATION FOR FIGURE 2: \langle b_j^\dagger b_j \rangle_\infty vs \gamma ---
results_fig2 = []
for idx, wj_val, r_act in selected_modes:
    nj_val = 1.0 / (np.exp(beta * wj_val) - 1.0)
    net_gam = []
    for g_ev in gamma_sweep_eV:
        u0_ev_dynamic = np.sqrt((g_ev * w_max_eV) / (2.0 * np.pi * NBATH_GRID))
        net_l = evaluate_mode_occupation(u0_ev_dynamic * eV2Ha, g_ev * eV2Ha, wj_val, nj_val)
        net_gam.append(net_l)
    results_fig2.append((r_act, net_gam))

# ============================================================
#  RENDER FIGURE 1: \langle b_j^\dagger b_j \rangle_\infty versus u_0
# ============================================================
fig1, ax1 = plt.subplots(figsize=(3.4, 2.8))

for i, (r_act, data) in enumerate(results_fig1):
    ax1.plot(
        u0_sweep_eV,
        data,
        color=colors[i],
        linestyle=linestyles[i],
        label=rf'$\omega_j/\omega_0 = {r_act:.1f}$'
    )

ax1.set_xlabel(r'Coupling strength $u_0$ (eV)')
ax1.set_ylabel(r'$\langle b_j^\dagger b_j \rangle_\infty$')
ax1.legend(frameon=True, edgecolor='none', facecolor='white', framealpha=0.8, loc='best')
ax1.minorticks_on()

fig1.savefig('figure1_coupling_dependence.pdf')
fig1.savefig('figure1_coupling_dependence.png')
plt.close(fig1)

# ============================================================
#  RENDER FIGURE 2: \langle b_j^\dagger b_j \rangle_\infty versus \gamma
# ============================================================
fig2, ax2 = plt.subplots(figsize=(3.4, 2.8))

for i, (r_act, data) in enumerate(results_fig2):
    ax2.plot(
        gamma_sweep_eV,
        data,
        color=colors[i],
        linestyle=linestyles[i],
        label=rf'$\omega_j/\omega_0 = {r_act:.1f}$'
    )

ax2.set_xlabel(r'Linewidth $\gamma$ (eV)')
ax2.set_ylabel(r'$\langle b_j^\dagger b_j \rangle_\infty$')
ax2.legend(frameon=True, edgecolor='none', facecolor='white', framealpha=0.8, loc='best')
ax2.minorticks_on()

fig2.savefig('figure2_linewidth_dependence.pdf')
fig2.savefig('figure2_linewidth_dependence.png')
plt.close(fig2)

print("Updated figures successfully generated and saved as PDF and PNG.")