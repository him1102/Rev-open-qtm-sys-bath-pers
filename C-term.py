"""
Bath Mode Dynamics: Full Transient vs. Long-Time Limit (I_infinity)
===================================================================
Updated to implement the custom user-defined parameter set:
alpha = gam/2 + i*(w0 + Delta)
psi   = w0 - Delta + i*gam/2
"""

import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import CheckButtons

# ==============================================================================
#  1. SYSTEM CONFIGURATION & PARAMETERS
# ==============================================================================
eV2Ha = 1.0 / 27.211

# Core physical constants
kT   = 0.025 * eV2Ha       # Thermal energy at room temperature
beta = 1.0 / kT            # Inverse temperature
w0   = 1.5 * eV2Ha         # Bare system frequency
gam  = 1e-3 * eV2Ha        # Damping rate gamma

# Construct discrete bath spectrum
nbath = 3000
wbath = np.linspace(1e10, 3.0 * eV2Ha, nbath)
ucoup = np.linspace(0, 0.1 * eV2Ha, nbath)

# Active bath mode 'j' selection
pick_j = 8
wj     = wbath[pick_j]
uj     = ucoup[pick_j]
uj2    = uj**2

# Exact calculation of parameters from the markdown file and request
Cap_Delta = np.sum(ucoup**2 / (2.0 * wbath))
alpha     = (gam / 2.0) + 1j * (w0 + Cap_Delta)
alphas    = np.conj(alpha)

# Adjusted psi expression as specified by the user
psi  = (w0 - Cap_Delta) + 1j * (gam / 2.0)
psis = np.conj(psi)

N_MATS = 200   # Matsubara summation cutoff limit
NPTS   = 800   # Timeline resolution grid
TMAX_6 = [1.0e2, 5.0e2, 2.0e3, 1.0e4, 5.0e4, 2.0e5]

print(f"--> Initializing with user parameter specification:")
print(f"    Delta     = {Cap_Delta:.4e}")
print(f"    alpha     = {alpha.real:.4e} + {alpha.imag:.4e}i")
print(f"    psi       = {psi.real:.4e} + {psi.imag:.4e}i")

# ==============================================================================
#  2. EVALUATION ENGINES
# ==============================================================================
def compute_full_transient(t_arr):
    """Evaluates the original multi-block transient LaTeX expression."""
    N_pts = len(t_arr)
    exp_iwjt, exp_miwjt = np.exp(1j * wj * t_arr), np.exp(-1j * wj * t_arr)
    exp_alphat, exp_alpsat = np.exp(-alpha * t_arr), np.exp(-alphas * t_arr)
    exp_joint_alpha = np.exp(-(alpha + alphas) * t_arr)

    # Line 1
    l1 = (uj2 / beta) * (
        (2.0 - np.exp(1j * (psi - wj) * t_arr)) / (psi * (wj - psi)**2) +
        (2.0 - np.exp(-1j * (psis - wj) * t_arr)) / (psis * (wj - psis)**2) +
        gam * (1.0 - np.cos(wj * t_arr)) / (psi * psis * wj**2)
    )
    
    # Line 2
    sum2 = np.zeros(N_pts, dtype=complex)
    for n in range(1, N_MATS + 1):
        nu = 2.0 * np.pi * n / beta
        sum2 += (
            psi * (2.0 - np.exp(1j * (psi - wj) * t_arr)) / ((psi**2 + nu**2) * (wj - psi)**2) -
            psis * (2.0 - np.exp(-1j * (psis - wj) * t_arr)) / ((psis**2 + nu**2) * (wj - psis)**2) +
            1j * nu * (2.0 - np.exp(-(nu + 1j * wj) * t_arr)) / ((psi - 1j * nu) * (psis - 1j * nu) * (wj - 1j * nu)**2) -
            1j * nu * (2.0 - np.exp(-(nu - 1j * wj) * t_arr)) / ((psi + 1j * nu) * (psis + 1j * nu) * (wj + 1j * nu)**2)
        )
    l2 = (gam * uj2 / (np.pi * beta)) * sum2

    # Line 3
    denom_res = (wj - w0 - Cap_Delta)**2 + (gam**2 / 4.0)
    l3 = -0.5 * uj2 * (
        (2.0 - np.exp(1j * (psi - wj) * t_arr)) / (wj - psi)**2 +
        (2.0 - np.exp(-1j * (psis - wj) * t_arr)) / (wj - psis)**2
    ) - (uj2 / (beta * denom_res)) * (
        np.exp(-alpha * t_arr + 1j * psi * t_arr) / psi +
        np.exp(-alphas * t_arr - 1j * psis * t_arr) / psis
    )

    # Line 4 & 5
    sum4 = np.zeros(N_pts, dtype=complex)
    for n in range(1, N_MATS + 1):
        nu = 2.0 * np.pi * n / beta
        sum4 += (
            psi * (exp_joint_alpha + 1.0 - np.exp(-alpha * t_arr + 1j * psi * t_arr)) / (psi**2 + nu**2) -
            psis * (exp_joint_alpha + 1.0 - np.exp(-alphas * t_arr - 1j * psis * t_arr)) / (psis**2 + nu**2) +
            1j * nu * (exp_joint_alpha + 1.0 - np.exp(-alpha * t_arr - nu * t_arr)) / ((psi - 1j * nu) * (psis - 1j * nu)) -
            1j * nu * (exp_joint_alpha + 1.0 - np.exp(-alphas * t_arr - nu * t_arr)) / ((psi + 1j * nu) * (psis + 1j * nu))
        )
    l4_5 = (gam * uj2 / (np.pi * beta * denom_res)) * sum4 + (uj2 / (2.0 * denom_res)) * (
        np.exp(-alpha * t_arr + 1j * psi * t_arr) + np.exp(-alphas * t_arr - 1j * psis * t_arr)
    )

    # Line 6
    t6_a = (np.exp(-alpha * t_arr + 1j * psi * t_arr) - 1.0 - np.exp(-alpha * t_arr + 1j * wj * t_arr)) / (psi * (wj - psi) * (1j * (wj - psi - Cap_Delta) - gam / 2.0))
    t6_b = (np.exp(-alphas * t_arr - 1j * psis * t_arr) - 1.0 - np.exp(-alpha * t_arr + 1j * wj * t_arr)) / (psis * (wj - psis) * (1j * (wj - psis - Cap_Delta) - gam / 2.0))
    t6_c = (exp_alphat - 1.0 - np.exp(-alpha * t_arr + 1j * wj * t_arr) + exp_iwjt) / (wj * (1j * (wj - Cap_Delta) - gam / 2.0) * psi * psis)
    l6 = (uj2 / (2.0 * beta)) * (t6_a + t6_b) + (1j * gam * uj2 / (2.0 * beta)) * t6_c

    # Line 7
    sum7 = np.zeros(N_pts, dtype=complex)
    for n in range(1, N_MATS + 1):
        nu = 2.0 * np.pi * n / beta
        t7_a = -psi * (np.exp(-alpha * t_arr + 1j * psi * t_arr) - 1.0 - np.exp(-alpha * t_arr + 1j * wj * t_arr)) / ((psi**2 + nu**2) * (wj - psi) * (1j * (wj - psi - Cap_Delta) - gam / 2.0))
        t7_b = psis * (np.exp(-alphas * t_arr - 1j * psis * t_arr) - 1.0 - np.exp(-alpha * t_arr + 1j * wj * t_arr)) / ((psis**2 + nu**2) * (wj - psis) * (1j * (wj - psis - Cap_Delta) - gam / 2.0))
        t7_c = -1j * nu * (np.exp(-alpha * t_arr - nu * t_arr) - 1.0 - np.exp(-alpha * t_arr + 1j * wj * t_arr)) / ((psi - 1j * nu) * (psis - 1j * nu) * (wj - 1j * nu) * (1j * (wj - 1j * nu - Cap_Delta) - gam / 2.0))
        t7_d = 1j * nu * (np.exp(-alphas * t_arr - nu * t_arr) - 1.0 - np.exp(-alpha * t_arr + 1j * wj * t_arr)) / ((psi + 1j * nu) * (psis + 1j * nu) * (wj + 1j * nu) * (1j * (wj + 1j * nu - Cap_Delta) - gam / 2.0))
        sum7 += (t7_a + t7_b + t7_c + t7_d)
    l7 = (gam * uj2 / (2.0 * beta)) * sum7

    # Line 8
    t8_a = (np.exp(-alpha * t_arr + 1j * psi * t_arr) - 1.0 - np.exp(-alpha * t_arr + 1j * wj * t_arr)) / ((wj - psi) * (1j * (wj - psi - Cap_Delta) - gam / 2.0))
    t8_b = (np.exp(-alphas * t_arr - 1j * psis * t_arr) - 1.0 - np.exp(-alpha * t_arr + 1j * wj * t_arr)) / ((wj - psis) * (1j * (wj - psis - Cap_Delta) - gam / 2.0))
    l8 = - (uj2 / 4.0) * (t8_a + t8_b)

    # Line 9
    t9_a = (np.exp(-alphas * t_arr - 1j * psis * t_arr) - 1.0 - np.exp(-alphas * t_arr - 1j * wj * t_arr)) / (psis * (wj - psis) * (-1j * (wj - psis - Cap_Delta) - gam / 2.0))
    t9_b = (np.exp(-alpha * t_arr + 1j * psi * t_arr) - 1.0 - np.exp(-alphas * t_arr - 1j * wj * t_arr)) / (psi * (wj - psi) * (-1j * (wj - psi - Cap_Delta) - gam / 2.0))
    l9 = (uj2 / (2.0 * beta)) * (t9_a + t9_b)

    # Line 10
    t10_val = (exp_alpsat - 1.0 - np.exp(-alphas * t_arr - 1j * wj * t_arr) + exp_miwjt) / (wj * (-1j * (wj - Cap_Delta) - gam / 2.0) * psi * psis)
    l10 = - (1j * gam * uj2 / (2.0 * beta)) * t10_val

    # Line 11
    sum11 = np.zeros(N_pts, dtype=complex)
    for n in range(1, N_MATS + 1):
        nu = 2.0 * np.pi * n / beta
        t11_a = -psis * (np.exp(-alphas * t_arr - 1j * psis * t_arr) - 1.0 - np.exp(-alphas * t_arr - 1j * wj * t_arr)) / ((psis**2 + nu**2) * (wj - psis) * (-1j * (wj - psis - Cap_Delta) - gam / 2.0))
        t11_b = psi * (np.exp(-alpha * t_arr + 1j * psi * t_arr) - 1.0 - np.exp(-alphas * t_arr - 1j * wj * t_arr)) / ((psi**2 + nu**2) * (wj - psi) * (-1j * (wj - psi - Cap_Delta) - gam / 2.0))
        t11_c = 1j * nu * (np.exp(-alphas * t_arr - nu * t_arr) - 1.0 - np.exp(-alphas * t_arr - 1j * wj * t_arr)) / ((psis + 1j * nu) * (psi + 1j * nu) * (wj + 1j * nu) * (-1j * (wj + 1j * nu - Cap_Delta) - gam / 2.0))
        t11_d = -1j * nu * (np.exp(-alpha * t_arr - nu * t_arr) - 1.0 - np.exp(-alphas * t_arr - 1j * wj * t_arr)) / ((psis - 1j * nu) * (psi - 1j * nu) * (wj - 1j * nu) * (-1j * (wj - 1j * nu - Cap_Delta) - gam / 2.0))
        sum11 += (t11_a + t11_b + t11_c + t11_d)
    l11 = (gam * uj2 / (2.0 * beta)) * sum11

    # Line 12
    t12_a = (np.exp(-alphas * t_arr - 1j * psis * t_arr) - 1.0 - np.exp(-alphas * t_arr - 1j * wj * t_arr)) / ((wj - psis) * (-1j * (wj - psis - Cap_Delta) - gam / 2.0))
    t12_b = (np.exp(-alpha * t_arr + 1j * psi * t_arr) - 1.0 - np.exp(-alphas * t_arr - 1j * wj * t_arr)) / ((wj - psi) * (-1j * (wj - psi - Cap_Delta) - gam / 2.0))
    l12 = - (uj2 / 4.0) * (t12_a + t12_b)

    return l1 + l2 + l3 + l4_5 + l6 + l7 + l8 + l9 + l10 + l11 + l12


def compute_long_time_limit(t_arr):
    """Evaluates the structural long-time limit expression (I_infinity)."""
    N_pts = len(t_arr)

    # Block 1 & 2
    I_l1 = (2.0 * uj2 / beta) * (1.0 / (psi * (wj - psi)**2) + 1.0 / (psis * (wj - psis)**2))
    I_l2 = (gam * uj2 / (beta * psi * psis * wj**2)) * (1.0 - np.cos(wj * t_arr))

    # Block 3 Matsubara Series
    sum3 = np.zeros(N_pts, dtype=complex)
    for n in range(1, N_MATS + 1):
        nu = 2.0 * np.pi * n / beta
        sum3 += (
            psi / ((psi**2 + nu**2) * (wj - psi)**2) -
            psis / ((psis**2 + nu**2) * (wj - psis)**2) +
            1j * nu / ((psi - 1j * nu) * (psis - 1j * nu) * (wj - 1j * nu)**2) -
            1j * nu / ((psi + 1j * nu) * (psis + 1j * nu) * (wj + 1j * nu)**2)
        )
    I_l3 = (2.0 * gam * uj2 / (np.pi * beta)) * sum3

    # Block 4, 5 & 6
    I_l4 = -uj2 * (1.0 / (wj - psi)**2 + 1.0 / (wj - psis)**2)
    I_l5 = -(uj2 / (2.0 * beta)) * (
        1.0 / (psi * (wj - psi) * (1j * (wj - psi - Cap_Delta) - gam / 2.0)) +
        1.0 / (psis * (wj - psis) * (1j * (wj - psis - Cap_Delta) - gam / 2.0))
    )
    I_l6 = -(uj2 / (2.0 * beta)) * (
        1.0 / (psis * (wj - psis) * (-1j * (wj - psis - Cap_Delta) - gam / 2.0)) +
        1.0 / (psi * (wj - psi) * (-1j * (wj - psi - Cap_Delta) - gam / 2.0))
    )

    # Block 7 & 8
    I_l7 = (1j * gam * uj2 / (2.0 * beta)) * (-1.0 + np.exp(1j * wj * t_arr)) / (wj * (1j * (wj - Cap_Delta) - gam / 2.0) * psi * psis)
    I_l8 = -(1j * gam * uj2 / (2.0 * beta)) * (-1.0 + np.exp(-1j * wj * t_arr)) / (wj * (-1j * (wj - Cap_Delta) - gam / 2.0) * psi * psis)

    # Block 9 Matsubara Series
    sum9 = np.zeros(N_pts, dtype=complex)
    for n in range(1, N_MATS + 1):
        nu = 2.0 * np.pi * n / beta
        sum9 += (
            psi / ((psi**2 + nu**2) * (wj - psi) * (1j * (wj - psi - Cap_Delta) - gam / 2.0)) -
            psis / ((psis**2 + nu**2) * (wj - psis) * (1j * (wj - psis - Cap_Delta) - gam / 2.0)) +
            1j * nu / ((psi - 1j * nu) * (psis - 1j * nu) * (wj - 1j * nu) * (1j * (wj - 1j * nu - Cap_Delta) - gam / 2.0)) -
            1j * nu / ((psi + 1j * nu) * (psis + 1j * nu) * (wj + 1j * nu) * (1j * (wj + 1j * nu - Cap_Delta) - gam / 2.0))
        )
    I_l9 = (gam * uj2 / (2.0 * beta)) * sum9

    # Block 10 Matsubara Series
    sum10 = np.zeros(N_pts, dtype=complex)
    for n in range(1, N_MATS + 1):
        nu = 2.0 * np.pi * n / beta
        sum10 += (
            psis / ((psis**2 + nu**2) * (wj - psis) * (-1j * (wj - psis - Cap_Delta) - gam / 2.0)) -
            psi / ((psi**2 + nu**2) * (wj - psi) * (-1j * (wj - psi - Cap_Delta) - gam / 2.0)) -
            1j * nu / ((psis - 1j * nu) * (psi - 1j * nu) * (wj - 1j * nu) * (-1j * (wj - 1j * nu - Cap_Delta) - gam / 2.0)) +
            1j * nu / ((psis + 1j * nu) * (psi + 1j * nu) * (wj + 1j * nu) * (-1j * (wj + 1j * nu - Cap_Delta) - gam / 2.0))
        )
    I_l10 = (gam * uj2 / (2.0 * beta)) * sum10

    return I_l1 + I_l2 + I_l3 + I_l4 + I_l5 + I_l6 + I_l7 + I_l8 + I_l9 + I_l10

# Calculate dynamics over multiple panels
panels = []
for tmax in TMAX_6:
    t_space = np.linspace(0.0, tmax, NPTS)
    panels.append({
        't': t_space,
        'full': compute_full_transient(t_space),
        'limit': compute_long_time_limit(t_space),
        'tmax': tmax
    })

# ==============================================================================
#  3. GRAPHICAL USER INTERFACE
# ==============================================================================
fig = plt.figure(figsize=(15, 8), facecolor='white')
fig.suptitle('Convergence Dynamics Sandbox (Corrected User $\psi$ Configuration)', fontsize=12, fontweight='bold')

outer = gridspec.GridSpec(1, 2, figure=fig, left=0.02, right=0.98, top=0.90, bottom=0.08, wspace=0.04, width_ratios=[1, 4])

# Multi-trace selectors
chk_ax = fig.add_subplot(outer[0])
chk_ax.set_facecolor('#f7f7f7')
selector = CheckButtons(chk_ax, ['Full Transient', 'I_infinity Limit'], [True, True])
chk_ax.set_title('Toggle Expressions', fontsize=9, fontweight='bold')

plots_gs = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=outer[1], hspace=0.35, wspace=0.25)
plot_axes = [fig.add_subplot(plots_gs[r, c]) for r in range(2) for c in range(3)]

def get_exponent(val):
    return int(np.floor(np.log10(abs(val)))) if val != 0 else 0

def update_plots(_=None):
    status = selector.get_status()
    
    for idx, (ax, pd) in enumerate(zip(plot_axes, panels)):
        ax.cla()
        ax.grid(True, linestyle=':', alpha=0.5)
        
        t, tmax = pd['t'], pd['tmax']
        t_exp = get_exponent(tmax)
        t_scale = 10**t_exp
        
        max_y = 1e-15
        if status[0]: max_y = max(max_y, np.max(np.abs(pd['full'])))
        if status[1]: max_y = max(max_y, np.max(np.abs(pd['limit'])))
        y_exp = get_exponent(max_y)
        y_scale = 10**y_exp
        
        if status[0]:
            ax.plot(t / t_scale, np.real(pd['full']) / y_scale, color='#1f77b4', lw=1.6, label='Transient')
        if status[1]:
            ax.plot(t / t_scale, np.real(pd['limit']) / y_scale, color='#d62728', lw=1.2, linestyle='--', label='$I_{\\infty}$')

        ax.set_xlabel(rf'$t\ (\times10^{{{t_exp}}}$ a.u.$)$', fontsize=8)
        ax.set_ylabel(rf'Real Part $\ (\times10^{{{y_exp}}})$', fontsize=8)
        ax.set_title(rf'Panel {idx+1}: $t_{{max}}={tmax:.1e}$', fontsize=8.5, pad=4)
        ax.set_xlim(0, tmax / t_scale)
        ax.tick_params(labelsize=8)
        if idx == 0: ax.legend(fontsize=7, loc='best')
        
    fig.canvas.draw_idle()

selector.on_clicked(update_plots)
update_plots()
plt.show()