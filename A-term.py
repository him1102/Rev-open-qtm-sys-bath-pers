"""
Term A(t) and Long-Time Limit
=================================================
Calculates the exact time-dependent Term A and its t->∞ limit 
based on the provided complex mathematical expansion.

Run this script to visualize the numerical stability and 
convergence of the long-time limits.
"""

import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import CheckButtons, Slider

# ============================================================
#  SERIES TABLE & CONFIGURATION
# ============================================================
eV2Ha = 1.0 / 27.211

SERIES_TABLE = {
    1: dict(gamma_eV=1e-6,   N=3000,  ujmax_eV=0.1),
    2: dict(gamma_eV=1e-6,   N=3000,  ujmax_eV=0.001),
    3: dict(gamma_eV=0.001,  N=10000, ujmax_eV=0.1),
    4: dict(gamma_eV=0.0025, N=3000,  ujmax_eV=0.1),
    5: dict(gamma_eV=0.005,  N=10000, ujmax_eV=0.1),
}

SERIES = 4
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

# We assume u0 is the total integrated coupling strength as a proxy.
# If u0 means something else in your framework, adjust this constant.
#np.sum(ucoup)

print(f"Series {SERIES} | γ={gam:.2e} Ha | ωi={wi:.4e} Ha")
print(f"Precomputing {len(TMAX_6)} panels × {NPTS} pts for Term A...")

# ============================================================
#  PRECOMPUTE MATRICES AND CONSTANTS
# ============================================================
delta_lamb = np.sum(ucoup**2 / (2 * wbath))

# Psi definition from image
psi = 2*w0 + delta_lamb - 1j*gam/2
psi_star = np.conj(psi)

# Parameter 'a' from the exponential e^{i(a-psi)t} is assumed to be the mode frequency
a_val = wi 

# ============================================================
#  TIME LOOP PRECOMPUTATION
# ============================================================
def precompute(t_arr):
    N_pts = len(t_arr)
    d = {}

    # ----------------------------------------------------
    # TERM 1
    # ----------------------------------------------------
    pref_1 = ui**2 * (psi_star**2 * psi) * (u0**4) / (4 * beta * w0**2)
    const_1 = 8 * np.real(psi**3) / gam
    
    numer_1 = (psi_star**2 * psi * np.exp(1j*(a_val - psi)*t_arr) - 
               psi**2 * psi_star * np.exp(-1j*(a_val - psi_star)*t_arr))
    time_1 = numer_1 / (psi_star - psi)
    
    T1 = pref_1 * (const_1 - time_1)
    L1 = pref_1 * const_1

    # ----------------------------------------------------
    # TERM 2 (Matsubara Sum)
    # ----------------------------------------------------
    pref_2 = ui**2 * np.pi**2 * u0**4 / (2 * w0**2 * beta)
    T2 = np.zeros(N_pts, dtype=complex)
    L2 = np.zeros(N_pts, dtype=complex)

    for n in range(1, N_MATS + 1):
        nu = 2 * np.pi * n / beta

        c1 = 4 * np.pi * psi**3 * psi_star**2 / (gam * (psi**2 + nu**2))
        c2 = 2 * np.pi * psi**3 * psi_star**2 * np.exp(1j*(a_val - psi)*t_arr) / (gam * (psi**2 + nu**2))
        c3 = 2 * np.pi * psi_star**3 * psi**2 * np.exp(-1j*(a_val - psi_star)*t_arr) / (gam * (psi_star**2 + nu**2))
        
        c4 = 2 * np.pi * 1j * nu**4 / ((psi + 1j*nu) * (psi_star + 1j*nu))
        c5 = np.pi * 1j * nu**4 * np.exp(1j*(a_val + 1j*nu)*t_arr) / ((psi + 1j*nu) * (psi_star + 1j*nu))
        c6 = np.pi * 1j * nu**4 * np.exp(-1j*(a_val - 1j*nu)*t_arr) / ((psi - 1j*nu) * (psi_star - 1j*nu))

        T2 += (c1 - c2 - c3 - c4 + c5 + c6)
        L2 += (c1 - c4) # Limit drops decaying exponentials

    T2 *= pref_2
    L2 *= pref_2

    # ----------------------------------------------------
    # TERM 3
    # ----------------------------------------------------
    pref_3 = ui**2 * np.pi**3 * u0**4 / (8 * w0**2)
    const_3 = 8 * np.real(np.abs(psi)**4) / gam
    
    numer_3 = (np.abs(psi)**4 * np.exp(1j*(a_val - psi)*t_arr) - 
               np.abs(psi)**4 * np.exp(-1j*(a_val - psi_star)*t_arr))
    time_3 = numer_3 / (psi_star - psi)
    
    T3 = -pref_3 * (const_3 - time_3)
    L3 = -pref_3 * const_3

    # ----------------------------------------------------
    # AGGREGATION (Taking Real parts as standard for observables)
    # ----------------------------------------------------
    d['A_t']   = np.real(T1 + T2 + T3)
    d['A_lim'] = np.real(L1 + L2 + L3)
    d['T1']    = np.real(T1)
    d['T2']    = np.real(T2)
    d['T3']    = np.real(T3)

    return d

panels = []
for tmax in TMAX_6:
    t = np.linspace(0.0, tmax, NPTS)
    panels.append({'t': t, 'd': precompute(t), 'tmax': tmax})
    print(f"  tmax={tmax:.1e} done")

# ============================================================
#  FIGURE & GUI
# ============================================================
ALL_KEYS = ['A_t', 'A_lim', 'T1', 'T2', 'T3']
LABELS   = ['A(t): Full Exact Term',
            'A_lim: Limit (t→∞)',
            'T1: Time Term 1',
            'T2: Time Term 2 (Matsubara)',
            'T3: Time Term 3']

def p10(v):
    return int(np.floor(np.log10(abs(v)))) if v != 0 else 0

fig = plt.figure(figsize=(17, 9), facecolor='white')
fig.suptitle(
    rf'Term $A(t)$ and Limits  |  '
    rf'Series {SERIES}: $\gamma={gamma_eV}$ eV,  '
    rf'$u_i^{{max}}={ujmax_eV}$ eV,  $N={nbath}$,  $i={pick_i}$',
    fontsize=10)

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
checks = CheckButtons(chk_ax, LABELS, [True, True, False, False, False])
for lbl in checks.labels: lbl.set_fontsize(8.5)
chk_ax.set_title('Toggle terms [TERM A]',
                 fontsize=8.5, fontweight='bold', pad=4)

active = set(['A_t', 'A_lim'])

def redraw(_=None):
    global active
    active = {k for k, s in zip(ALL_KEYS, checks.get_status()) if s}

    dw_au  = slider.val * eV2Ha
    t_cut  = 1.0/dw_au if dw_au > 0 else np.inf
    tc_exp = p10(t_cut) if t_cut < 1e35 else 99

    for idx, (ax, pd) in enumerate(zip(plot_axes, panels)):
        ax.cla()
        ax.set_facecolor('white')
        for sp in ax.spines.values():
            sp.set_edgecolor('black'); sp.set_linewidth(0.8)

        t    = pd['t']
        tmax = pd['tmax']
        d    = pd['d']

        te = p10(tmax);  ts = 10**te
        
        # We plot the selected terms independently rather than summing them
        # so you can compare the full A(t) vs its Limit directly.
        max_y = 0.0
        
        for k in active:
            y = d[k]
            ym_local = np.max(np.abs(y)) if np.any(y != 0) else 1.0
            max_y = max(max_y, ym_local)

        ye = p10(max_y) if max_y > 0 else 0;  ys = 10**ye

        # Plot active keys
        colors = {'A_t': '#d95f02', 'A_lim': '#1b9e77', 'T1': '#7570b3', 'T2': '#e7298a', 'T3': '#66a61e'}
        styles = {'A_t': '-', 'A_lim': '--', 'T1': '-', 'T2': '-', 'T3': '-'}
        
        for k in active:
            ax.plot(t/ts, d[k]/ys, color=colors[k], linestyle=styles[k], lw=1.2, label=k)

        ax.axvline(x=2.0/gam, color='black', linestyle=':', linewidth=0.8, alpha=0.5)
        
        ax.set_xlabel(rf'$t\ (\times10^{{{te}}}$ a.u.$)$', fontsize=8)
        ax.set_ylabel(
            rf'Amplitude $\ (\times10^{{{ye}}})$',
            fontsize=7)
        ax.set_title(
            rf'Panel {idx+1}: $t_{{max}}=10^{{{te}}}$ a.u.  |  '
            rf'$t_{{cut}}\approx10^{{{tc_exp}}}$',
            fontsize=7.5, pad=3)
        ax.set_xlim(0, tmax/ts)
        ax.ticklabel_format(style='plain')
        ax.tick_params(labelsize=7)
        
        if idx == 0:
            ax.legend(fontsize=6, loc='upper right')
        
    fig.canvas.draw_idle()

slider.on_changed(redraw)
checks.on_clicked(redraw)
redraw()
plt.show()