import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# Set publication style defaults suitable for physics thesis figures
matplotlib.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Computer Modern Roman', 'Times New Roman', 'DejaVu Serif'],
    'text.usetex': False,  # MathText enabled for robust non-LaTeX environment rendering
    'mathtext.fontset': 'cm',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'legend.fontsize': 8.5,
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'xtick.major.size': 4,
    'ytick.major.size': 4,
    'xtick.minor.size': 2,
    'ytick.minor.size': 2,
    'figure.dpi': 600,
    'savefig.dpi': 600,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05
})

# ============================================================
#  UNIFIED CONFIGURATION & CONSTANTS
# ============================================================
eV2Ha = 1.0 / 27.211

SERIES_TABLE = {
    'Series 1': dict(gamma_eV=1e-6, u0_eV=0.1),
    'Series 2': dict(gamma_eV=1e-6, u0_eV=0.001),
    'Series 3': dict(gamma_eV=0.001, u0_eV=0.1),
    'Series 4': dict(gamma_eV=0.0025, u0_eV=0.1),
    'Series 5': dict(gamma_eV=0.005, u0_eV=0.1),
}

N_BATH_RESOLUTIONS = [40, 80, 120, 200, 400]
N_CONTINUUM = 1200

kT = 0.025 * eV2Ha  # Thermal environment constant
beta = 1.0 / kT  # Inverse Temperature
w0 = 0.025 * eV2Ha  # Bare system frequency
ns0 = 1.0  # Initial system state occupation


# ============================================================
#  CORE ANALYTICAL LIMIT RWA ENGINE
# ============================================================
def calculate_spectrum(wbath, ucoup, gam_val, u0_val, Delta_val):
    """Computes the exact combined long-time bath occupation spectrum."""
    N_modes = len(wbath)
    nk0 = 1.0 / (np.exp(beta * wbath) - 1.0)
    lim_total = np.zeros(N_modes)

    for j in range(N_modes):
        wj = wbath[j]
        uj = ucoup[j]
        nj = nk0[j]
        uj2 = uj ** 2
        u0_2 = (u0_val * eV2Ha) ** 2

        x = wj - w0 + Delta_val
        g = gam_val / 2.0
        denom_res = x ** 2 + g ** 2

        # 1. Term n0 Baseline
        delta_eff = wj - w0 - Delta_val
        denom_base = delta_eff ** 2 + (gam_val / 2) ** 2
        n0_val = nj + (uj2 * ns0 / denom_base)

        # 2. Term A
        psi_a = 2 * w0 + Delta_val - 1j * gam_val / 2
        psi_a_s = np.conj(psi_a)
        overall_A = gam_val / (2 * np.pi)
        pref_A1 = uj2 * (psi_a_s ** 2 * psi_a) * u0_2 / (4 * beta * w0 ** 2)
        const_A1 = 8 * np.real(psi_a ** 3) / gam_val

        N_MATS = 120
        nu_vec = 2.0 * np.pi * np.arange(1, N_MATS + 1) / beta
        pref_A2 = uj2 * np.pi ** 2 * u0_2 / (2 * beta * w0 ** 2)
        c1_vec = 4 * np.pi * psi_a ** 3 * psi_a_s ** 2 / (gam_val * (psi_a ** 2 + nu_vec ** 2))
        c4_vec = 2 * np.pi * 1j * nu_vec ** 2 / ((psi_a + 1j * nu_vec) * (psi_a_s + 1j * nu_vec))

        pref_A3 = uj2 * np.pi ** 3 * u0_2 / (8 * w0 ** 2)
        const_A3 = 8 * np.abs(psi_a) ** 2 / gam_val
        A_val = -overall_A * np.real(pref_A1 * const_A1 + pref_A2 * np.sum(c1_vec - c4_vec) + pref_A3 * const_A3)

        # 3. Term B
        Om_b = w0 + Delta_val - 1j * gam_val / 2.0
        Oms_b = np.conj(Om_b)
        pref_B = uj2 * gam_val ** 3 / (8.0 * np.pi * w0 ** 2)
        denom_B = (wj - w0 - Delta_val) ** 2 + (gam_val ** 2 / 4.0)
        term_n_B = 1.0 / (2.0 * (-1j * nu_vec - Om_b) * (-1j * nu_vec - Oms_b)) - Om_b / (
                    1j * gam_val * (Om_b ** 2 + nu_vec ** 2))
        bracket_B = (np.pi / gam_val - (2.0 * np.pi * 1j / beta) * (
                    1.0 / np.abs(Om_b) ** 2 - 1.0 / (1j * gam_val * Om_b)) - (4.0 * np.pi * 1j / beta) * np.sum(
            term_n_B))
        B_val = np.real(pref_B * (1.0 / denom_B) * bracket_B)

        # 4. Term C
        psi_c = (w0 - Delta_val) + 1j * (gam_val / 2.0)
        psi_c_s = np.conj(psi_c)
        I_l4_analytic = -uj2 * (2.0 * (x ** 2 - g ** 2) / (denom_res ** 2))
        I_l1 = (2 * uj2 / beta) * np.real(1 / (psi_c * (wj - psi_c) ** 2) + 1 / (psi_c_s * (wj - psi_c_s) ** 2))
        I_l3 = (2 * gam_val * uj2 / (np.pi * beta)) * np.real(np.sum(
            psi_c / ((psi_c ** 2 + nu_vec ** 2) * (wj - psi_c) ** 2) - psi_c_s / (
                        (psi_c_s ** 2 + nu_vec ** 2) * (wj - psi_c_s) ** 2)
            + 1j * nu_vec / ((psi_c - 1j * nu_vec) * (psi_c_s - 1j * nu_vec) * (wj - 1j * nu_vec) ** 2)
            - 1j * nu_vec / ((psi_c + 1j * nu_vec) * (psi_c_s + 1j * nu_vec) * (wj + 1j * nu_vec) ** 2)
        ))
        I_l5 = -(uj2 / (2 * beta)) * np.real(1 / (psi_c * (wj - psi_c) * (1j * (wj - psi_c - Delta_val) - g)) + 1 / (
                    psi_c_s * (wj - psi_c_s) * (1j * (wj - psi_c_s - Delta_val) - g)))
        I_l6 = -(uj2 / (2 * beta)) * np.real(
            1 / (psi_c_s * (wj - psi_c_s) * (-1j * (wj - psi_c_s - Delta_val) - g)) + 1 / (
                        psi_c * (wj - psi_c) * (-1j * (wj - psi_c - Delta_val) - g)))
        I_l9 = (gam_val * uj2 / (2 * beta)) * np.real(np.sum(
            psi_c / ((psi_c ** 2 + nu_vec ** 2) * (wj - psi_c) * (1j * (wj - psi_c - Delta_val) - g))
            - psi_c_s / ((psi_c_s ** 2 + nu_vec ** 2) * (wj - psi_c_s) * (1j * (wj - psi_c_s - Delta_val) - g))
            + 1j * nu_vec / ((psi_c - 1j * nu_vec) * (psi_c_s - 1j * nu_vec) * (wj - 1j * nu_vec) * (
                        1j * (wj - 1j * nu_vec - Delta_val) - g))
            - 1j * nu_vec / ((psi_c + 1j * nu_vec) * (psi_c_s + 1j * nu_vec) * (wj + 1j * nu_vec) * (
                        1j * (wj + 1j * nu_vec - Delta_val) - g))
        ))
        I_l10 = (gam_val * uj2 / (2 * beta)) * np.real(np.sum(
            psi_c_s / ((psi_c_s ** 2 + nu_vec ** 2) * (wj - psi_c_s) * (-1j * (wj - psi_c_s - Delta_val) - g))
            - psi_c / ((psi_c ** 2 + nu_vec ** 2) * (wj - psi_c) * (-1j * (wj - psi_c - Delta_val) - g))
            - 1j * nu_vec / ((psi_c_s + 1j * nu_vec) * (psi_c + 1j * nu_vec) * (wj + 1j * nu_vec) * (
                        -1j * (wj + 1j * nu_vec - Delta_val) - g))
            + 1j * nu_vec / ((psi_c_s - 1j * nu_vec) * (psi_c - 1j * nu_vec) * (wj - 1j * nu_vec) * (
                        -1j * (wj - 1j * nu_vec - Delta_val) - g))
        ))
        C_val = I_l1 + I_l3 + I_l4_analytic + I_l5 + I_l6 + I_l9 + I_l10

        # 5. Term D
        Lambda_d = w0 + Delta_val - 1j * gam_val / 2
        Omega_d = w0 + Delta_val + 1j * gam_val / 2
        pref_D = 2.0 * u0_2 * uj2 * gam_val / (2 * np.pi)
        term1_num_lim = 2.0 / (wj - Omega_d)
        denom_f_D = 1.0 / (2.0 * (Omega_d - 1j * nu_vec) * (1j * nu_vec - Lambda_d))
        mats_lim_D = np.sum(1j * nu_vec ** 3 * denom_f_D / (wj + 1j * nu_vec))
        D_val = pref_D * np.real(((2.0 * np.pi * 1j / beta) * term1_num_lim + (4.0 * np.pi * 1j / beta) * mats_lim_D))

        # 6 & 7. Unified E + F Pole-Canceled Core with L'Hôpital Stabilization Window
        pole_center = 2.0 * w0 + Delta_val
        tolerance = max(1e-5 * w0, 2.0 * gam_val)

        if np.abs(wj - pole_center) < tolerance and gam_val < 1e-4:
            wj_left = pole_center - tolerance
            wj_right = pole_center + tolerance

            def eval_stable_contribution(w_target):
                uj_target = (u0_val * eV2Ha) * w_target
                uj2_target = uj_target ** 2
                pref_E_target = 2.0 * u0_2 * uj2_target * gam_val / (2 * np.pi)
                Omega_e = 2 * w0 + Delta_val - 1j * (gam_val / 2.0)
                Lambda_e = w0 + Delta_val - 1j * (gam_val / 2.0)
                Omega_diff_f = w0 - Delta_val
                Omega_star_f = w0 + 0.5j * gam_val

                global_factor_target = (2.0 * gam_val * uj2_target) / (w0 * (w_target + w0 - Omega_star_f))

                num_E = pref_E_target * (
                        (2.0 * np.pi * 1j / beta) * (-np.conj(Omega_e) ** 2 / (Omega_e * (Omega_e - Lambda_e))) +
                        (4.0 * np.pi * 1j / beta) * np.sum(
                    -np.conj(Omega_e) ** 2 * Omega_e / ((Omega_e ** 2 + nu_vec ** 2) * (Omega_e - Lambda_e))) +
                        (-np.pi * 1j) * (-np.conj(Omega_e) ** 2 / (Omega_e - Lambda_e))
                )
                num_F = global_factor_target * (0.5 - (1.0 / beta) - (len(nu_vec) * (2.0 / beta))) / (
                        Omega_diff_f * (w0 + 2.0 * Delta_val - 1j * gam_val))
                denom_target = w_target - pole_center + 0.5j * gam_val
                return np.real((num_E + num_F) / denom_target)

            fraction = (wj - wj_left) / (2.0 * tolerance)
            combined_pole_contribution = (1.0 - fraction) * eval_stable_contribution(
                wj_left) + fraction * eval_stable_contribution(wj_right)

            E_base = 0.0
            F_base = 0.0
        else:
            Omega_e = 2 * w0 + Delta_val - 1j * (gam_val / 2.0)
            Lambda_e = w0 + Delta_val - 1j * (gam_val / 2.0)
            pref_E = 2.0 * u0_2 * uj2 * gam_val / (2 * np.pi)
            c_e = 1j * wj - (gam_val / 2.0 + 1j * (w0 + Delta_val))

            t1_inf = - 1.0 / c_e
            t2_inf = 1.0 / (wj - Lambda_e) - 1.0 / c_e

            outside_inf = (2 * np.pi * 1j / beta) * (
                    -np.conj(Omega_e) ** 2 / (Omega_e * (Omega_e - Lambda_e)) * t1_inf
                    - np.conj(Lambda_e) ** 2 / (Lambda_e * (Omega_e - Lambda_e)) * t2_inf
            )
            l1i = -np.conj(Omega_e) ** 2 * Omega_e / ((Omega_e ** 2 + nu_vec ** 2) * (Omega_e - Lambda_e)) * t1_inf
            l2i = -np.conj(Lambda_e) ** 2 / ((Lambda_e ** 2 + nu_vec ** 2) * (Omega_e - Lambda_e)) * t2_inf
            l3i_br = 1.0 / (wj + 1j * nu_vec) - 1.0 / c_e
            l3i = 0.5 * 1j * nu_vec ** 3 / ((Omega_e - 1j * nu_vec) * (1j * nu_vec - Lambda_e)) * l3i_br
            l4i_br = 1.0 / (wj - 1j * nu_vec) - 1.0 / c_e
            l4i = -0.5 * 1j * nu_vec ** 3 / ((Omega_e + 1j * nu_vec) * (1j * nu_vec + Lambda_e)) * l4i_br
            mats_inf = (4 * np.pi * 1j / beta) * np.sum(l1i + l2i + l3i + l4i)

            pi_inf = -np.pi * 1j * (
                    -np.conj(Omega_e) ** 2 / (Omega_e - Lambda_e) * t1_inf
                    - np.conj(Lambda_e) ** 2 / (Omega_e - Lambda_e) * t2_inf
            )
            E_base = pref_E * np.real(outside_inf + mats_inf + pi_inf)

            Omega_diff_f = w0 - Delta_val
            Omega_star_f = w0 + 0.5j * gam_val
            Omega_f_local = w0 - 0.5j * gam_val
            den_shared_2 = (w0 + 2.0 * Delta_val + 1j * gam_val) * (wj - w0 + Delta_val - 0.5j * gam_val)
            den_2A = Omega_star_f * wj * (w0 - Delta_val + 0.5j * gam_val)
            global_factor = (2.0 * gam_val * uj2) / (w0 * (wj + w0 - Omega_star_f))

            frac_shared_2_inf = 2.0 / den_shared_2
            frac_2A_inf = 1.0 / den_2A

            block1_base = -0.5 * (frac_shared_2_inf)
            block2_base = (1.0 / beta) * (-frac_2A_inf + frac_shared_2_inf)

            matsubara_sum_inf = 0.0
            for nu_m in nu_vec:
                den_3A = ((Omega_f_local + 1j * nu_m).conjugate() * (wj + 1j * nu_m) * (
                        w0 - Delta_val + 0.5j * gam_val + 1j * nu_m))
                matsubara_sum_inf += (1.0 / den_3A)
            matsubara_sum_inf += len(nu_vec) * (frac_shared_2_inf)

            F_base = np.real(global_factor * (block1_base + block2_base + (2.0 / beta) * matsubara_sum_inf))

            singular_pole_denominator = wj - 2.0 * w0 - Delta_val + 0.5j * gam_val

            numerator_from_E = pref_E * (
                    (2.0 * np.pi * 1j / beta) * (-np.conj(Omega_e) ** 2 / (Omega_e * (Omega_e - Lambda_e))) +
                    (4.0 * np.pi * 1j / beta) * np.sum(
                -np.conj(Omega_e) ** 2 * Omega_e / ((Omega_e ** 2 + nu_vec ** 2) * (Omega_e - Lambda_e))) +
                    (-np.pi * 1j) * (-np.conj(Omega_e) ** 2 / (Omega_e - Lambda_e))
            )
            numerator_from_F = global_factor * (0.5 - (1.0 / beta) - (len(nu_vec) * (2.0 / beta))) / (
                    Omega_diff_f * (w0 + 2.0 * Delta_val - 1j * gam_val))
            combined_pole_contribution = np.real((numerator_from_E + numerator_from_F) / singular_pole_denominator)

        lim_total[j] = n0_val + A_val + B_val + C_val + D_val + E_base + F_base + combined_pole_contribution

    return lim_total


# ============================================================
#  MAIN SCRIPT EXECUTION & FIGURE GENERATION
# ============================================================
def generate_all_series_figures():
    # 1. First Pass: Calculate spectrum data across all series to determine global axis bounds
    data_store = {}
    x_min, x_max = 0.0, 1.5 * kT / w0
    y_global_min, y_global_max = float('inf'), float('-inf')

    print("Computing spectra for all series...")
    for series_name, params in SERIES_TABLE.items():
        gam_val = params['gamma_eV'] * eV2Ha
        u0_val = params['u0_eV']

        # Continuum calculation
        w_cont = np.linspace(1e-5 * eV2Ha, kT * 1.5, N_CONTINUUM)
        u_cont = (u0_val * eV2Ha) * w_cont
        D_cont = np.sum(u_cont ** 2 / (2 * w_cont))
        y_cont = calculate_spectrum(w_cont, u_cont, gam_val, u0_val, D_cont)

        # Discrete calculations
        disc_dict = {}
        for N_bath in N_BATH_RESOLUTIONS:
            w_disc = np.linspace(1e-5 * eV2Ha, kT * 1.5, N_bath)
            u_disc = (u0_val * eV2Ha) * w_disc
            D_disc = np.sum(u_disc ** 2 / (2 * w_disc))
            y_disc = calculate_spectrum(w_disc, u_disc, gam_val, u0_val, D_disc)
            disc_dict[N_bath] = (w_disc / w0, y_disc)

            y_global_min = min(y_global_min, np.min(y_disc))
            y_global_max = max(y_global_max, np.max(y_disc))

        y_global_min = min(y_global_min, np.min(y_cont))
        y_global_max = max(y_global_max, np.max(y_cont))

        data_store[series_name] = {
            'w_cont_norm': w_cont / w0,
            'y_cont': y_cont,
            'discrete': disc_dict
        }

    # Add 5% padding to y-limits for visually balanced publication axes
    y_padding = 0.05 * (y_global_max - y_global_min) if y_global_max > y_global_min else 0.1
    y_lims = (y_global_min - y_padding, y_global_max + y_padding)

    # Monotonic color gradient setup for discrete bath modes
    colors = cm.viridis(np.linspace(0.15, 0.85, len(N_BATH_RESOLUTIONS)))

    # 2. Second Pass: Plot and Save Figures with identical formatting & axis limits
    for series_name, data in data_store.items():
        fig, ax = plt.subplots(figsize=(5.5, 4.0))

        # Plot discrete bath resolution curves
        for idx, N_bath in enumerate(N_BATH_RESOLUTIONS):
            w_d, y_d = data['discrete'][N_bath]
            ax.plot(
                w_d, y_d,
                color=colors[idx],
                linestyle='--',
                linewidth=1.1,
                marker='o',
                markersize=2.5,
                alpha=0.85,
                label=rf'$N_{{\mathrm{{bath}}}} = {N_bath}$'
            )

        # Overlay Continuum solution as thick black solid curve
        ax.plot(
            data['w_cont_norm'], data['y_cont'],
            color='black',
            linestyle='-',
            linewidth=2.2,
            zorder=10,
            label=r'Continuum Limit ($N_{\mathrm{bath}} \to \infty$)'
        )

        # Axis styling and formatting
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_lims)
        ax.set_xlabel(r'$\omega_j/\omega_0$')
        ax.set_ylabel(r'$\langle b_j^\dagger b_j \rangle_\infty$')

        # Inward ticks, subtle grid, and publication title/legend
        ax.grid(True, linestyle=':', alpha=0.45, color='gray')
        ax.set_title(
            rf'{series_name} ($\gamma = {SERIES_TABLE[series_name]["gamma_eV"]:.1e}\mathrm{{ eV}}$, $u_0 = {SERIES_TABLE[series_name]["u0_eV"]}\mathrm{{ eV}}$)',
            pad=8)
        ax.legend(loc='upper right', frameon=True, framealpha=0.92, edgecolor='none')

        plt.tight_layout()

        # Save figure as high-resolution (600 DPI) PDF and PNG
        filename_base = series_name.lower().replace(' ', '_')
        plt.savefig(f"{filename_base}_comparison.png", dpi=600)
        plt.savefig(f"{filename_base}_comparison.pdf")
        print(f"Generated publication figure: {filename_base}_comparison.png / .pdf")
        plt.close(fig)


if __name__ == '__main__':
    generate_all_series_figures()