"""
Bath Mode Dynamics Sandbox: Term E Transient vs. Long-Time Limit
===================================================================
Implements the exact full transient expressions and long-time limits 
from your formulas with the updated custom parameter setup.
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

SERIES_TABLE = {
    1: dict(gamma_eV=1e-6,   N=3000,  ujmax_eV=0.1),
    2: dict(gamma_eV=1e-6,   N=3000,  ujmax_eV=0.001),
    3: dict(gamma_eV=0.001,  N=10000, ujmax_eV=0.1),
    4: dict(gamma_eV=0.0025, N=3000,  ujmax_eV=0.1),
    5: dict(gamma_eV=0.005,  N=10000, ujmax_eV=0.1),
}

SERIES = 1
NPTS   = 600
pick_i = 5  # Corresponds to the i-th bath mode being observed
N_MATS = 200 # Truncation limit for the Matsubara infinite sum

cfg      = SERIES_TABLE[SERIES]
gamma_eV = cfg['gamma_eV']
nbath    = cfg['N']
ujmax_eV = cfg['ujmax_eV']

TMAX_6 = [1.5e3, 1.5e4, 1.5e5, 1.5e7, 1.5e8, 1.5e9]

kT   = 0.025 * eV2Ha
beta = 1.0 / kT
w0   = 0.025 * eV2Ha
ns0  = 1.0
gam  = gamma_eV * eV2Ha
u0 = ujmax_eV*eV2Ha
wbath = np.linspace((0.1)**10, kT, nbath)
ucoup = u0 * wbath        #np.linspace(0, ujmax_eV * eV2Ha, nbath)
nk0   = 1.0 / (np.exp(beta * wbath) - 1.0)

wi = wbath[pick_i]
ui = ucoup[pick_i]
ni = nk0[pick_i]
# Compute exact parameter shifts
Cap_Delta = np.sum(ucoup**2 / (2.0 * wbath))
alpha     = (gam / 2.0) + 1j * (w0 + Cap_Delta)

# User's exact requested configuration mappings
Omega  = 2*w0 + Cap_Delta - 1j * (gam / 2.0)  # Your updated psi configuration
Lambda = w0 + Cap_Delta - 1j * (gam / 2.0)
a      = w0
c      = 1j * wi - alpha
cons   = 1j * wi - alpha

N_MATS = 200   # Matsubara summation cutoff limit
NPTS   = 800   # Timeline resolution grid
TMAX_6 = [1.0e2, 5.0e2, 2.0e3, 1.0e4, 5.0e4, 1.0e6]

print(f"--> Initializing with target Term E configuration:")
print(f"    Delta     = {Cap_Delta:.4e}")
print(f"    Omega (ψ) = {Omega.real:.4e} + {Omega.imag:.4e}i")
print(f"    Lambda    = {Lambda.real:.4e} + {Lambda.imag:.4e}i")

# ==============================================================================
#  2. EVALUATION ENGINES FOR TERM E
# ==============================================================================
def compute_E_transient(t_arr):
    """Evaluates the full multi-block transient expression for E(t)"""
    N_pts = len(t_arr)
    prefactor = 2.0 * (u0**2) * (ui**2) * (gam / (2.0 * np.pi))

    # Shared time-dependent brackets
    t1_bracket = (
        (np.exp(1j * w0 * t_arr) - np.exp(1j * (wi - Omega) * t_arr) + 1.0) / (wi - Omega) -
        (np.exp((-alpha + 1j * wi) * t_arr) + 1.0) / c
    )
    t2_bracket = (
        (np.exp(1j * w0 * t_arr) - np.exp(1j * (wi - Lambda) * t_arr) + 1.0) / (wi - Lambda) -
        (np.exp((-alpha + 1j * wi) * t_arr) + 1.0) / c
    )

    # Outside the Matsubara Summation
    term1 = - (np.conj(Omega)**2) / (Omega * (Omega - Lambda)) * t1_bracket
    term2 = - (np.conj(Lambda)**2) / (Lambda * (Omega - Lambda)) * t2_bracket
    outside_sum = (2.0 * np.pi * 1j / beta) * (term1 + term2)

    # Matsubara Series Loop
    matsubara = np.zeros(N_pts, dtype=complex)
    for n in range(1, N_MATS + 1):
        vn = 2.0 * np.pi * n / beta
        
        l1 = - (np.conj(Omega)**2 * Omega) / ((Omega**2 + vn**2) * (Omega - Lambda)) * t1_bracket
        l2 = - (np.conj(Lambda)**2) / ((Lambda**2 + vn**2) * (Omega - Lambda)) * t2_bracket
        
        l3_num = np.exp(-1j * w0 * t_arr) - np.exp(1j * (a + 1j * vn) * t_arr) - np.exp(1j * (wi + 1j * vn) * t_arr) + 1.0
        l3_bracket = l3_num / (wi + 1j * vn) - (-np.exp((1j * wi - alpha) * t_arr) + 1.0) / cons
        l3 = - 0.5 * (1j * vn**3) / ((Omega - 1j * vn) * (1j * vn - Lambda)) * l3_bracket
        
        l4_num = np.exp(-1j * w0 * t_arr) + 1.0
        l4_bracket = l4_num / (wi - 1j * vn) - (
            np.exp((-alpha - 1j * (w0 - 1j * vn)) * t_arr) - 
            np.exp(-1j * (a - 1j * vn) * t_arr) - 
            np.exp((1j * wi - alpha) * t_arr) + 1.0
        ) / cons
        l4 = - 0.5 * (1j * vn**3) / ((Omega + 1j * vn) * (1j * vn + Lambda)) * l4_bracket
        
        matsubara += (4.0 * np.pi * 1j / beta) * (l1 + l2 + l3 + l4)

    # Resonant Semicircle Pole term (\pi i block)
    pi_term = - np.pi * 1j * (
        - (np.conj(Omega)**2) / (Omega - Lambda) * t1_bracket -
        (np.conj(Lambda)**2) / (Omega - Lambda) * t2_bracket
    )

    total_E = prefactor * (outside_sum + matsubara + pi_term)
    return np.real(total_E)


def compute_E_limit(t_arr):
    """Evaluates the corresponding long-time limit expression lim_{t->inf} E"""
    N_pts = len(t_arr)
    prefactor = 2.0 * (u0**2) * (ui**2) * (gam / (2.0 * np.pi))

    # Shared static limit brackets
    t1_bracket_inf = (np.exp(1j * w0 * t_arr) + 1.0) / (wi - Omega) - 1.0 / c
    t2_bracket_inf = (np.exp(1j * w0 * t_arr) + 1.0) / (wi - Lambda) - 1.0 / c

    # Outside the Matsubara Summation
    term1_inf = - (np.conj(Omega)**2) / (Omega * (Omega - Lambda)) * t1_bracket_inf
    term2_inf = - (np.conj(Lambda)**2) / (Lambda * (Omega - Lambda)) * t2_bracket_inf
    outside_sum_inf = (2.0 * np.pi * 1j / beta) * (term1_inf + term2_inf)

    # Matsubara Series Loop
    matsubara_inf = np.zeros(N_pts, dtype=complex)
    for n in range(1, N_MATS + 1):
        vn = 2.0 * np.pi * n / beta
        
        l1_inf = - (np.conj(Omega)**2 * Omega) / ((Omega**2 + vn**2) * (Omega - Lambda)) * t1_bracket_inf
        l2_inf = - (np.conj(Lambda)**2) / ((Lambda**2 + vn**2) * (Omega - Lambda)) * t2_bracket_inf
        
        l3_bracket_inf = (np.exp(-1j * w0 * t_arr) + 1.0) / (wi + 1j * vn) - 1.0 / cons
        l3_inf = 0.5 * (1j * vn**3) / ((Omega - 1j * vn) * (1j * vn - Lambda)) * l3_bracket_inf
        
        l4_bracket_inf = (np.exp(-1j * w0 * t_arr) + 1.0) / (wi - 1j * vn) - 1.0 / cons
        l4_inf = - 0.5 * (1j * vn**3) / ((Omega + 1j * vn) * (1j * vn + Lambda)) * l4_bracket_inf
        
        matsubara_inf += (4.0 * np.pi * 1j / beta) * (l1_inf + l2_inf + l3_inf + l4_inf)

    # Resonant Semicircle Pole term (\pi i block)
    pi_term_inf = - np.pi * 1j * (
        - (np.conj(Omega)**2) / (Omega - Lambda) * t1_bracket_inf -
        (np.conj(Lambda)**2) / (Omega - Lambda) * t2_bracket_inf
    )

    total_E_inf = prefactor * (outside_sum_inf + matsubara_inf + pi_term_inf)
    return np.real(total_E_inf)

# Calculate dynamics across sandbox panels
panels = []
for tmax in TMAX_6:
    t_space = np.linspace(0.0, tmax, NPTS)
    panels.append({
        't': t_space,
        'full': compute_E_transient(t_space),
        'limit': compute_E_limit(t_space),
        'tmax': tmax
    })

# ==============================================================================
#  3. GRAPHICAL USER INTERFACE
# ==============================================================================
fig = plt.figure(figsize=(15, 8), facecolor='white')
fig.suptitle('Convergence Sandbox: Term E Dynamics (Corrected $\psi \equiv \Omega$ Configuration)', fontsize=12, fontweight='bold')

outer = gridspec.GridSpec(1, 2, figure=fig, left=0.02, right=0.98, top=0.90, bottom=0.08, wspace=0.04, width_ratios=[1, 4])

# Multi-trace selectors
chk_ax = fig.add_subplot(outer[0])
chk_ax.set_facecolor('#f7f7f7')
selector = CheckButtons(chk_ax, ['Full Transient E(t)', 'Long-Time Limit E_inf'], [True, True])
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
            ax.plot(t / t_scale, pd['full'] / y_scale, color='#1f77b4', lw=1.6, label='Transient E(t)')
        if status[1]:
            ax.plot(t / t_scale, pd['limit'] / y_scale, color='#d62728', lw=1.2, linestyle='--', label='Limit $E_{\infty}$')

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