import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ============================================================
#  SYSTEM PARAMETERS & ATOMIC UNITS (a.u.) CONVERSION
# ============================================================
eV2Ha = 1.0 / 27.211

gamma_eV = 1e-6
gam = gamma_eV * eV2Ha
w0 = 0.025 * eV2Ha
kT = 0.025 * eV2Ha
beta = 1.0 / kT

# Mode settings
ui = 0.005 
wi = 0.024 * eV2Ha  # Mode frequency \omega_i
Delta_val = 0.005 * eV2Ha  # Shift \Delta

# Poles definition
Omega = w0 + Delta_val - 1j * gam / 2
Omega_star = np.conj(Omega)

# Handle the (\Omega - \Omega)* term safely:
# Physically, this represents (\Omega - \Omega^*)^* = -1j * gam. 
# If literally evaluated as (\Omega - \Omega)*, it is 0 (causing division by zero).
Omega_diff = -1j * gam 

# Matsubara cutoff definition
MATSUBARA_MAX = 200
NPTS = 600
TMAX_6 = [1.0e2, 5.0e2, 2.0e3, 1.0e4, 5.0e4, 1.0e6]

# ============================================================
#  NUMERICAL EVALUATION FUNCTIONS
# ============================================================
def safe_exp(x):
    """Clamps extreme negative exponents to prevent underflow noise."""
    real_part = np.real(x)
    imag_part = np.imag(x)
    if real_part < -300:
        return 0.0
    return np.exp(real_part + 1j * imag_part)

def compute_F_and_F_inf(t_arr):
    N = len(t_arr)
    F_transient = np.zeros(N)
    F_infinity = np.zeros(N)
    
    # Precompute Matsubara variables
    n_vec = np.arange(1, MATSUBARA_MAX + 1)
    nu_vec = 2.0 * np.pi * n_vec / beta
    
    # Common Denominators across both equations
    den_shared_1 = Omega_diff * (wi - 2.0 * w0 - Delta_val + 0.5j * gam) * (w0 + 2.0 * Delta_val - 1j * gam)
    den_shared_2 = (w0 + 2.0 * Delta_val + 1j * gam) * (wi - w0 + Delta_val - 0.5j * gam)
    den_2A = Omega_star * wi * (w0 - Delta_val + 0.5j * gam)
    
    # Global factor specific to F_infinity
    global_factor_inf = (1j * gam * (ui**2)) / (w0 * (wi + w0 - Omega_star))

    for it, t in enumerate(t_arr):
        # --- 1. TRANSIENT EXHAUSTIVE EXPONENTS ---
        exp_w0_gam = safe_exp(-1j * w0 * t - gam * t)
        exp_wi_w0_OmegaStar = safe_exp(-1j * (wi + w0 - Omega_star) * t)
        exp_2w0_Delta_wi_gam = safe_exp(-1j * (2.0 * w0 + Delta_val - wi) * t - 0.5 * gam * t)
        exp_2Delta = safe_exp(2j * Delta_val * t)
        exp_wi_w0_Delta_gam = safe_exp(1j * (wi - w0 + Delta_val) * t - 0.5 * gam * t)
        exp_w0_Delta_gam = safe_exp(1j * (w0 + Delta_val) * t - 0.5 * gam * t)
        exp_wi = safe_exp(1j * wi * t)

        # Transient Numerators
        num_shared_1 = exp_w0_gam - exp_wi_w0_OmegaStar - exp_2w0_Delta_wi_gam + 1.0
        num_shared_2 = exp_2Delta - exp_wi_w0_OmegaStar - exp_wi_w0_Delta_gam + 1.0
        num_2A = exp_w0_Delta_gam - exp_wi_w0_OmegaStar - exp_wi + 1.0

        # Transient Fractions
        frac_shared_1 = num_shared_1 / den_shared_1
        frac_shared_2 = num_shared_2 / den_shared_2
        frac_2A = num_2A / den_2A

        # Core blocks for F(t)
        block1 = -0.5 * (-frac_shared_1 + frac_shared_2)
        block2 = (1.0 / beta) * (-frac_2A - frac_shared_1 + frac_shared_2)

        # Matsubara Infinite Sum Loop for Transient
        matsubara_sum_trans = 0.0
        matsubara_sum_inf = 0.0
        
        for nu in nu_vec:
            exp_nu = safe_exp(-nu * t)
            
            # Denominator 3A
            den_3A = (Omega + 1j * nu).conjugate() * (wi + 1j * nu) * (w0 - Delta_val + 0.5j * gam + 1j * nu)
            
            # Transient component 3A
            num_3A = exp_nu * safe_exp(-1j * (w0 - Omega_star) * t) - exp_wi_w0_OmegaStar - exp_nu * exp_wi + 1.0
            frac_3A = num_3A / den_3A
            
            matsubara_sum_trans += (frac_3A - frac_shared_1 + frac_shared_2)
            
            # --- 2. LONG-TIME LIMIT COMPONENTS (F_inf) ---
            frac_3A_inf = 1.0 / den_3A
            frac_shared_1_inf = 1.0 / den_shared_1
            frac_shared_2_inf = (1.0 + exp_2Delta) / den_shared_2
            
            matsubara_sum_inf += (frac_3A_inf - frac_shared_1_inf + frac_shared_2_inf)

        block3 = (2.0 / beta) * matsubara_sum_trans
        
        # Combine everything for Transient F(t)
        total_core_trans = block1 + block2 + block3
        F_transient[it] = (ui**2) * np.real(total_core_trans)

        # --- FINALIZING F_inf VALUES ---
        frac_shared_1_inf = 1.0 / den_shared_1
        frac_shared_2_inf = (1.0 + exp_2Delta) / den_shared_2
        frac_2A_inf = 1.0 / den_2A

        block1_inf = -0.5 * (-frac_shared_1_inf + frac_shared_2_inf)
        block2_inf = (1.0 / beta) * (-frac_2A_inf - frac_shared_1_inf + frac_shared_2_inf)
        block3_inf = (2.0 / beta) * matsubara_sum_inf
        
        total_core_inf = block1_inf + block2_inf + block3_inf
        F_infinity[it] = np.real(global_factor_inf * total_core_inf)

    return F_transient, F_infinity

# ============================================================
#  PRECOMPUTATION LOOP ACROSS VISUAL PANELS
# ============================================================
print("Evaluating calculations across time windows...")
panels_data = []
for tmax in TMAX_6:
    t_space = np.linspace(0.0, tmax, NPTS)
    trans, inf_lim = compute_F_and_F_inf(t_space)
    panels_data.append({'t': t_space, 'transient': trans, 'limit': inf_lim, 'tmax': tmax})

# ============================================================
#  MULTI-PANEL DASHBOARD
# ============================================================
fig = plt.figure(figsize=(15, 8), facecolor='white')
fig.suptitle(r'Dynamics Breakdown: Full Transient $F(t)$ vs Analytical Long-Time Limit $F_{\infty}(t)$', fontsize=12, fontweight='bold')

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.3, bottom=0.1)
axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(3)]

for idx, (ax, pd) in enumerate(zip(axes, panels_data)):
    t = pd['t']
    tmax = pd['tmax']
    
    te = int(np.floor(np.log10(tmax))) if tmax != 0 else 0
    t_scale = 10**te
    
    # Plot curves
    ax.plot(t / t_scale, pd['transient'], color='#1f77b4', lw=1.3, label=r'Transient $F(t)$')
    ax.plot(t / t_scale, pd['limit'], color='#d62728', lw=1.1, linestyle='--', label=r'Limit $F_{\infty}(t)$')
    
    ax.set_facecolor('white')
    for spine in ax.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(0.8)
        
    ax.set_xlabel(rf'$t\ (\times10^{{{te}}}$ a.u.$)$', fontsize=9)
    ax.set_ylabel(r'Response Amplitude', fontsize=9)
    ax.set_title(rf'Panel {idx+1}: $t_{{max}}=10^{{{te}}}$ a.u.', fontsize=9, pad=4)
    ax.grid(True, linestyle=':', alpha=0.6)
    
    if idx == 0:
        ax.legend(fontsize=8, loc='best')

plt.show()