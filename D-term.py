import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ============================================================
#  PHYSICAL CONSTANTS & CONFIGURATION
# ============================================================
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
Delta_val = 0.005 * eV2Ha  # Shift factor (Δ)

MATSUBARA_MAX = 200  # Number of Matsubara frequencies
NPTS = 600
TMAX_6 = [1.5e3, 1.5e4, 1.5e5, 1.5e7, 1.5e8, 1.5e9]

# ============================================================
#  NUMERICAL UTILITIES
# ============================================================
def safe_exp(x):
    """Clips the real part of complex exponentials to prevent overflow crashes."""
    real_part = np.real(x)
    imag_part = np.imag(x)
    clipped_real = np.clip(real_part, -700, 700)
    return np.exp(clipped_real + 1j * imag_part)

# ============================================================
#  CORE DYNAMICS EVALUATION (TERM E)
# ============================================================
def compute_E_terms(t_arr, Delta_val):
    N = len(t_arr)
    transient_E = np.zeros(N)
    limit_E = np.zeros(N)
    
    # Setup complex poles
    Lambda = w0 + Delta_val - 1j * gam / 2
    Omega = w0 + Delta_val + 1j * gam / 2  # Omega is Lambda*
    alpha = gam / 2 + 1j * (w0 + Delta_val)
    
    # Precompute Matsubara frequencies
    n_vec = np.arange(1, MATSUBARA_MAX + 1)
    nu_vec = 2.0 * np.pi * n_vec / beta
    
    # Global prefactor
    prefactor = 2.0 * (u0**2) * (ui**2) * (gam / (2.0 * np.pi))

    for it, t in enumerate(t_arr):
        # --------------------------------------------------------
        # 1. FULL TRANSIENT E(t)
        # --------------------------------------------------------
        # Evaluate standard oscillatory terms
        term1_num_trans = (safe_exp(1j*w0*t) - safe_exp((1j*(wi - Omega))*t) + 1.0) / (wi - Omega)
        term1_num_trans -= (safe_exp((-alpha + 1j*wi)*t) + 1.0) / 1j
        
        matsubara_sum_trans = 0.0
        matsubara_sum_lim = 0.0
        
        for nu in nu_vec:
            exp_decay = safe_exp(-nu * t)
            # The full transient numerator inside the bracket ("The Box")
            num_mats_trans = (safe_exp(-1j*w0*t) - safe_exp(1j*wi*t)*exp_decay - safe_exp(1j*(wi+1j*nu)*t) + 1.0) / (wi + 1j*nu)
            
            # Complex denominator weights
            denom_factor = 1.0 / (2.0 * (Omega - 1j*nu) * (1j*nu - Lambda))
            matsubara_sum_trans += (1j * (nu**3) * denom_factor * num_mats_trans)
            
            # --------------------------------------------------------
            # 2. LONG-TIME LIMIT E_inf ("The Box = 1")
            # --------------------------------------------------------
            # As t -> infinity, transient exponentials decay/average out.
            # The numerator bracket ("The Box") simplifies to exactly 1.0
            num_mats_lim = 1.0 / (wi + 1j*nu)
            matsubara_sum_lim += (1j * (nu**3) * denom_factor * num_mats_lim)

        # Long-time static components (Transient components dropped out)
        term1_num_lim = 1.0 / (wi - Omega) - 1.0 / 1j
        
        # Combine terms using correct Python syntax for np.pi (fixing 2\pi and 4\pi)
        core_transient = (2.0 * np.pi * 1j / beta) * (term1_num_trans) + (2.0 * 2.0 * np.pi * 1j / beta) * matsubara_sum_trans
        core_limit = (2.0 * np.pi * 1j / beta) * (term1_num_lim) + (2.0 * 2.0 * np.pi * 1j / beta) * matsubara_sum_lim
        
        transient_E[it] = prefactor * np.real(core_transient)
        limit_E[it] = prefactor * np.real(core_limit)
        
    return transient_E, limit_E

# ============================================================
#  PRECOMPUTATION LOOP
# ============================================================
print("Precomputing 6 panels for Transient vs. Long-Time Stable Limit...")
panels_data = []
for tmax in TMAX_6:
    t_space = np.linspace(0.0, tmax, NPTS)
    trans, lim = compute_E_terms(t_space, Delta_val)
    panels_data.append({'t': t_space, 'transient': trans, 'limit': lim, 'tmax': tmax})
    print(f"  tmax={tmax:.1e} computed successfully.")

# ============================================================
#  DASHBOARD VISUALIZATION
# ============================================================
fig = plt.figure(figsize=(16, 9), facecolor='white')
fig.suptitle(
    r'Convergence Sandbox: Term E Dynamics (Corrected Python $\pi$ Implementation)',
    fontsize=12, fontweight='bold'
)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.3, bottom=0.1)
axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(3)]

for idx, (ax, pd) in enumerate(zip(axes, panels_data)):
    t = pd['t']
    tmax = pd['tmax']
    
    # Scale time coordinates cleanly for display
    te = int(np.floor(np.log10(tmax))) if tmax != 0 else 0
    t_scale = 10**te
    
    # Plot Transient vs Limit lines
    ax.plot(t / t_scale,  color='#2a7cb8', lw=1.2, label='Transient E(t)')
    ax.plot(t / t_scale, pd['limit'], color='#d62728', lw=1.2, linestyle='--', label=r'Limit $E_{\infty}$')
    
    ax.set_facecolor('white')
    for spine in ax.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(0.8)
        
    ax.set_xlabel(rf'$t\ (\times10^{{{te}}}$ a.u.$)$', fontsize=9)
    ax.set_ylabel(r'$n_i^{(N)}(t)$', fontsize=9)
    ax.set_title(rf'Panel {idx+1}: $t_{{max}}=10^{{{te}}}$ a.u.', fontsize=9, pad=4)
    ax.grid(True, linestyle=':', alpha=0.6)
    
    if idx == 0:
        ax.legend(fontsize=8, loc='best')

plt.show()