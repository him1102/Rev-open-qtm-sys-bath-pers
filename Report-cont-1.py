"""
Interactive n(ω,t) dashboard — MATLAB style
- Total = sum of only checked terms (updates live)
- Panels update live, white background, single blue line
- Sidebar: Series selector (Table 1) + Δω slider + term checkboxes (T0, Λ1-Λ5, T1-T8)

Series (from Table 1: "Parameter sets used in the numerical simulations")
  Series 1: γ=1e-6 eV,  N=3000 for t_max=1e3..1e8, N=1e4 for t_max=1e9,  u_max=0.1 eV
  Series 2: γ=1e-6 eV,  N=3000 for t_max=1e4,      N=1e4 for t_max=1e5,1e7, u_max=0.001 eV
  Series 3: γ=0.001 eV, N=1e4,  t_max=1e4,1e5,1e6,1e7,                    u_max=0.1 eV
  Series 4: γ=0.0025 eV,N=3000, t_max=1e3,1e4,1e5,1e6,1e7,                u_max=0.1 eV
  Series 5: γ ∈ {0.005,0.004,0.003,0.002,0.0024,0.0023,0.0022} eV (scanned),
            N=1e4, t_max=1e6 (fixed),                                    u_max=0.1 eV
"""

import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import CheckButtons, Slider, RadioButtons

# ============================================================
#  FIXED PHYSICAL PARAMETERS (independent of series)
# ============================================================
eV2Ha = 1.0 / 27.211
NPTS  = 600

kT   = 0.025 * eV2Ha
beta = 1.0 / kT
w0   = 0.025 * eV2Ha

wbath = np.linspace((0.1)**10, kT, 3000)
w     = wbath[5]
n0_w  = 1.0 / (np.exp(beta * w) - 1.0)

ALL_KEYS = ['T0','L1','L2','L3','L4','L5','T1','T2','T3','T4','T5','T6','T7','T8']
LABELS   = ['T0','Λ1','Λ2','Λ3','Λ4','Λ5','T1','T2','T3','T4','T5','T6','T7','T8']

# ============================================================
#  TABLE 1 — SERIES DEFINITIONS
#  For 'tmax' mode: entries = list of (t_max, N_matsubara), γ fixed.
#  For 'gamma' mode: gammas = list of γ values, N & t_max fixed.
# ============================================================
SERIES = {
    'Series 1': {
        'mode': 'tmax',
        'gamma_eV': 1e-6,
        'entries': [(1e6, 3000), (1e8, 3000), (1e9, int(1e4))],
        'u_max_eV': 0.1,
        'shared_scale': True,   # plot all panels on the same x/y power-of-ten scale
    },
    'Series 2': {
        'mode': 'tmax',
        'gamma_eV': 1e-6,
        'entries': [(1e4, 3000), (1e5, int(1e4)), (1e7, int(1e4))],
        'u_max_eV': 0.001,
    },
    'Series 3': {
        'mode': 'tmax',
        'gamma_eV': 0.001,
        'entries': [(1e4, int(1e4)), (1e5, int(1e4)),
                    (1e6, int(1e4)), (1e7, int(1e4))],
        'u_max_eV': 0.1,
    },
    'Series 4': {
        'mode': 'tmax',
        'gamma_eV': 0.0025,
        'entries': [(1e3, 3000), (1e4, 3000), (1e5, 3000),
                    (1e6, 3000), (1e7, 3000)],
        'u_max_eV': 0.1,
    },
    'Series 5': {
        'mode': 'gamma',
        'gammas_eV': [0.005, 0.004, 0.003, 0.002, 0.0024, 0.0023, 0.0022],
        'N': int(1e4),
        't_max': 1e6,
        'u_max_eV': 0.1,
    },
}
SERIES_NAMES = list(SERIES.keys())

# ============================================================
#  CONSTANTS THAT DEPEND ON (γ, N_matsubara)
# ============================================================
def compute_constants(gamma_eV, N_MATS):
    gam = gamma_eV * eV2Ha
    u2  = gam / (2.0 * np.pi)

    dW       = w - w0
    denom_sq = dW**2 + (gam/2)**2
    denom_w0 = w0**2 + (gam/2)**2
    alpha    = 1j*dW + gam/2
    alpha7   = 1j*dW - gam/2
    Omega_p  = w0 + 1j*gam/2
    Omega_m  = w0 - 1j*gam/2

    nu = 2.0 * np.pi * np.arange(1, N_MATS+1, dtype=float) / beta

    P_n = Omega_p / (Omega_p**2+nu**2) / (1j*w-1j*w0+gam/2)
    Q_n = (1j*gam/2) / ((w0-1j*nu)**2+(gam/2)**2) / (1j*w+nu)
    R_n = Omega_m / (Omega_m**2+nu**2) / (1j*w-1j*w0-gam/2)
    S_n = (1j*gam/2) / ((w0+1j*nu)**2+(gam/2)**2) / (1j*w-nu)
    A_n = Omega_p / (Omega_p**2+nu**2)
    B_n = (1j*gam/2) / ((w0-1j*nu)**2+(gam/2)**2)
    C_n = Omega_m / (Omega_m**2+nu**2)
    D_n = (1j*gam/2) / ((w0+1j*nu)**2+(gam/2)**2)

    sum_PQ     = np.real(np.sum(P_n+Q_n))
    sum_RS     = np.real(np.sum(R_n-S_n))
    T2_bracket = 1.0 + w0/denom_w0 + np.real(np.sum(1j*gam/((w0-1j*nu)**2+(gam/2)**2)))
    prefac4    = 1j*gam / ((w0-1j*nu)**2+(gam/2)**2)
    denom4     = (w-1j*nu)*(w-w0+1j*gam/2)

    return dict(gam=gam, u2=u2, dW=dW, denom_sq=denom_sq, denom_w0=denom_w0,
                alpha=alpha, alpha7=alpha7, Omega_p=Omega_p, Omega_m=Omega_m,
                nu=nu, sum_PQ=sum_PQ, sum_RS=sum_RS, T2_bracket=T2_bracket,
                prefac4=prefac4, denom4=denom4, A_n=A_n, B_n=B_n, C_n=C_n, D_n=D_n)

# ============================================================
#  PRECOMPUTE EVERY TERM  (now takes the constants dict `c`)
# ============================================================
def precompute(t_arr, c):
    gam, u2       = c['gam'], c['u2']
    dW            = c['dW']
    denom_sq      = c['denom_sq']
    denom_w0      = c['denom_w0']
    alpha, alpha7 = c['alpha'], c['alpha7']
    Omega_p, Omega_m = c['Omega_p'], c['Omega_m']
    nu            = c['nu']
    sum_PQ, sum_RS = c['sum_PQ'], c['sum_RS']
    T2_bracket    = c['T2_bracket']
    prefac4, denom4 = c['prefac4'], c['denom4']
    A_n, B_n, C_n, D_n = c['A_n'], c['B_n'], c['C_n'], c['D_n']

    N = len(t_arr)
    d = {}
    d['T0'] = np.full(N, n0_w)

    d['L1'] = u2*n0_w/denom_sq * (gam*t_arr/2)
    d['L2'] = u2/(beta*denom_w0) * (gam*t_arr/w + gam*t_arr*(2*w0-w)/denom_sq)
    d['L3'] = 2*t_arr*u2/beta * sum_PQ
    d['L4'] = -2*t_arr*u2/beta * sum_RS
    d['L5'] = -t_arr*u2/2 * dW/denom_sq

    exp1 = np.exp((1j*dW-gam/2)*t_arr)-1
    d['T1'] = 2*np.real(u2*n0_w*exp1/(-(1j*dW+gam/2))**2)

    cf = np.exp(-gam*t_arr)-2*np.exp(-gam*t_arr/2)*np.cos(dW*t_arr)+1
    d['T2'] = u2*cf/denom_sq*T2_bracket

    n3 = (np.exp((-1j*w0-gam/2)*t_arr)-np.exp(-1j*w*t_arr)
          -np.exp((1j*dW-gam/2)*t_arr)+1)
    d['T3'] = np.real(-u2/(beta*denom_w0)*(1j*gam)*n3/(w-w0+1j*gam/2))

    T4 = np.zeros(N)
    for it, t in enumerate(t_arr):
        n4 = (np.exp((-1j*w0-nu-gam/2)*t)-np.exp(-1j*w*t-nu*t)
              -np.exp((1j*dW-gam/2)*t)+1)
        T4[it] = u2/beta*np.real(np.sum(prefac4*n4/denom4))
    d['T4'] = T4

    e5 = np.exp(-alpha*t_arr)-1
    d['T5'] = u2/(beta*denom_w0)*(2*np.real(Omega_m*e5/alpha**2)
                                   -gam*np.sin(w*t_arr)/w**2)

    e6a = (np.exp(-alpha*t_arr)-1)/alpha**2
    T6  = np.zeros(N)
    for it, t in enumerate(t_arr):
        e6b = (np.exp(-(1j*w+nu)*t)-1)/(1j*w+nu)**2
        T6[it] = 2*u2/beta*np.real(np.sum(A_n)*e6a[it]+np.sum(B_n*e6b))
    d['T6'] = T6

    e7a = (np.exp(alpha7*t_arr)-1)/alpha7**2
    T7  = np.zeros(N)
    for it, t in enumerate(t_arr):
        e7b = (np.exp((1j*w-nu)*t)-1)/(1j*w-nu)**2
        T7[it] = 2*u2/beta*np.real(np.sum(C_n)*e7a[it]-np.sum(D_n*e7b))
    d['T7'] = T7

    d['T8'] = -u2/2*2*np.real((np.exp(-alpha*t_arr)-1)/alpha**2)
    return d

# ============================================================
#  BUILD PANELS FOR A GIVEN SERIES
# ============================================================
def build_panels(series_name):
    spec = SERIES[series_name]
    panels = []
    if spec['mode'] == 'tmax':
        gamma_eV = spec['gamma_eV']
        for tmax, N_MATS in spec['entries']:
            c = compute_constants(gamma_eV, N_MATS)
            t = np.linspace(0, tmax, NPTS)
            panels.append({
                't': t, 'd': precompute(t, c), 'tmax': tmax,
                'gamma_eV': gamma_eV, 'N': N_MATS,
                'label': rf'$t_{{max}}=10^{{{int(round(np.log10(tmax)))}}}$'
            })
    else:  # 'gamma' scan (Series 5)
        N_MATS = spec['N']
        tmax   = spec['t_max']
        for gamma_eV in spec['gammas_eV']:
            c = compute_constants(gamma_eV, N_MATS)
            t = np.linspace(0, tmax, NPTS)
            panels.append({
                't': t, 'd': precompute(t, c), 'tmax': tmax,
                'gamma_eV': gamma_eV, 'N': N_MATS,
                'label': rf'$\gamma={gamma_eV}$ eV'
            })
    return panels

print("Precomputing Series 1 (default)...")
current_series = 'Series 1'
panels = build_panels(current_series)
print("  done")

# ============================================================
#  FIGURE  — MATLAB style (white, clean)
# ============================================================
def p10(v):
    return int(np.floor(np.log10(abs(v)))) if v != 0 else 0

fig = plt.figure(figsize=(17, 9), facecolor='white')
title_txt = fig.suptitle('', fontsize=10)

outer = gridspec.GridSpec(1, 2, figure=fig,
    left=0.005, right=0.995, top=0.94, bottom=0.09,
    wspace=0.02, width_ratios=[1, 4])

plots_container = outer[1]
plot_axes = []

def rebuild_axes(n_panels):
    """(Re)build the grid of plot axes to fit n_panels panels."""
    global plot_axes
    for ax in plot_axes:
        ax.remove()
    plot_axes = []

    ncols = 3 if n_panels > 4 else min(n_panels, 3)
    ncols = max(ncols, 1)
    nrows = int(np.ceil(n_panels / ncols))

    inner = gridspec.GridSpecFromSubplotSpec(
        nrows, ncols, subplot_spec=plots_container, hspace=0.45, wspace=0.30)
    for i in range(n_panels):
        r, c = divmod(i, ncols)
        plot_axes.append(fig.add_subplot(inner[r, c]))

rebuild_axes(len(panels))

# Series selector (radio buttons)
ax_series = plt.axes([0.008, 0.775, 0.185, 0.145])
ax_series.set_facecolor('#eef2f7')
ax_series.set_title('Series (Table 1)', fontsize=9, fontweight='bold', pad=4)
radio = RadioButtons(ax_series, SERIES_NAMES, active=0)
for lbl in radio.labels:
    lbl.set_fontsize(8)

# Slider
ax_sl = plt.axes([0.018, 0.040, 0.170, 0.022])
slider = Slider(ax_sl, r'$\Delta\omega$ (eV)',
                1e-5, 0.05, valinit=0.005, color='steelblue')

# Checkboxes
chk_ax = plt.axes([0.008, 0.090, 0.185, 0.670])
chk_ax.set_facecolor('#f5f5f5')
checks = CheckButtons(chk_ax, LABELS, [True]*len(LABELS))
for lbl in checks.labels:
    lbl.set_fontsize(9)
chk_ax.set_title('Terms', fontsize=9, fontweight='bold', pad=4)

active = set(ALL_KEYS)

# ============================================================
#  REDRAW
# ============================================================
def redraw(_=None):
    global active
    active = {k for k, s in zip(ALL_KEYS, checks.get_status()) if s}

    dw_au  = slider.val * eV2Ha
    t_cut  = 1/dw_au if dw_au > 0 else np.inf
    tc_exp = p10(t_cut) if t_cut < 1e35 else 99

    spec = SERIES[current_series]
    if spec['mode'] == 'tmax':
        header = (rf'$n(\omega,t)-n(\omega,0)$   {current_series}: '
                   rf'$\gamma=${spec["gamma_eV"]:g} eV,  $u_j^{{max}}=${spec["u_max_eV"]:g} eV,  '
                   rf'$\omega={w:.3e}$ Ha')
    else:
        header = (rf'$n(\omega,t)-n(\omega,0)$   {current_series}: '
                   rf'$\gamma$-scan (N={spec["N"]}, $t_{{max}}=10^{{{int(round(np.log10(spec["t_max"])))}}}$ a.u.),  '
                   rf'$u_j^{{max}}=${spec["u_max_eV"]:g} eV,  $\omega={w:.3e}$ Ha')
    title_txt.set_text(header)

    shared_te = None
    if spec.get('shared_scale'):
        shared_te = p10(max(pd['tmax'] for pd in panels))

    for idx, (ax, pd) in enumerate(zip(plot_axes, panels)):
        ax.cla()
        ax.set_facecolor('white')
        for sp in ax.spines.values():
            sp.set_edgecolor('black'); sp.set_linewidth(0.8)

        t    = pd['t']
        tmax = pd['tmax']
        d    = pd['d']

        # Total = ONLY active terms
        y = np.zeros(NPTS)
        for k in active:
            y += d[k]
        y -= n0_w          # subtract equilibrium → show deviation

        te = shared_te if shared_te is not None else p10(tmax)
        ts = 10**te
        ym = np.max(np.abs(y)) if np.any(y != 0) else 1.0
        ye = p10(ym) if ym > 0 else 0;  ys = 10**ye

        ax.plot(t/ts, y/ys, color='#2a7cb8', lw=0.9)

        # t_cut line
        if t_cut < tmax:
            xc = t_cut/ts
            ax.axvline(xc, color='red', lw=1.0, ls='--')
            ax.axvspan(0, xc, alpha=0.06, color='orange')
            xl = tmax/ts
            if xc/xl < 0.85:
                ax.text(xc/2/xl, 0.05, r'$t^2$',
                    transform=ax.transAxes,
                    color='darkorange', fontsize=7, ha='center', fontweight='bold')

        ax.set_xlabel(rf'$t\ (\times10^{{{te}}})$', fontsize=8)
        ax.set_ylabel(rf'$\delta n\ (\times10^{{{ye}}})$', fontsize=7)
        ax.set_title(rf'Panel {idx+1}: {pd["label"]}  |  '
                     rf'$t_{{cut}}\approx10^{{{tc_exp}}}$',
                     fontsize=7.5, pad=3)
        ax.set_xlim(0, tmax/ts)
        ax.ticklabel_format(style='plain')
        ax.tick_params(labelsize=7)

    fig.canvas.draw_idle()

def on_series_select(label):
    global current_series, panels
    if label == current_series:
        return
    current_series = label
    print(f"Precomputing {label}...")
    panels = build_panels(current_series)
    rebuild_axes(len(panels))
    redraw()
    print("  done")

slider.on_changed(redraw)
checks.on_clicked(redraw)
radio.on_clicked(on_series_select)
redraw()

plt.show()