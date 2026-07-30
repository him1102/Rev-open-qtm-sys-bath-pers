"""
Plot  n(t),  n(∞),  and  n(t) - n(∞)  for discrete bath
=========================================================
n(t)   : full time-dependent terms from Eq.(42) + TA + TB
n(∞)   : t→∞ limit of each term (exponentials→0, oscillatory→const)
          D1_inf : exp(alpha_j·t)→0  ⟹  bracket → -1/alpha_j
          D2_inf : e^{-γt}→0, e^{-γt/2}→0  ⟹  cos_factor → 1
          D3_inf : same cos_factor→1; exp terms in B→0
          TA_inf : (2-2cos) oscillates, time-average = 2  → TA_pre·2
          TB_inf : same, → 2·Σ TB_weight/safe_jk²

Toggle buttons: show  n(t) | n(∞) | n(t)-n(∞)
Checkboxes    : include/exclude each term (affects all three views)
Slider        : Δω → t_cut line
"""

import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import CheckButtons, Slider, RadioButtons

# ============================================================
#  PARAMETERS
# ============================================================
eV2Ha   = 1.0 / 27.211
AU2SEC  = 2.418884326e-17

SERIES_TABLE = {
    1: dict(gamma_eV=1e-6,   N=3000,  ujmax_eV=0.1),
    2: dict(gamma_eV=1e-6,   N=3000,  ujmax_eV=0.001),
    3: dict(gamma_eV=0.001,  N=10000, ujmax_eV=0.1),
    4: dict(gamma_eV=0.0025, N=3000,  ujmax_eV=0.1),
    5: dict(gamma_eV=0.005,  N=10000, ujmax_eV=0.1),
}

SERIES = 1    #<======= to change seires
NPTS   = 600
pickj  = 5

cfg      = SERIES_TABLE[SERIES]
gamma_eV = cfg['gamma_eV']
nbath    = cfg['N']
ujmax_eV = cfg['ujmax_eV']

# ── CHANGE TIME SCALES ────────────────────────────────────
TMAX_6 = [1.5e3, 1.5e4, 1.5e5, 1.5e7, 1.5e8, 1.5e9]
# ─────────────────────────────────────────────────────────

kT   = 0.025 * eV2Ha
beta = 1.0 / kT
w0   = 0.025 * eV2Ha
ns0  = 1.0
gam  = gamma_eV * eV2Ha

wbath = np.linspace((0.1)**10, kT, nbath)
ucoup = np.linspace(0, ujmax_eV * eV2Ha, nbath)
nk0   = 1.0 / (np.exp(beta * wbath) - 1.0)

wj  = wbath[pickj]
uj  = ucoup[pickj]
nj  = nk0[pickj]

delta_j  = w0 - wj
denom_j  = delta_j**2 + (gam/2)**2
denom_jr = (wj - w0)**2 + (gam/2)**2
alpha_j  = 1j*delta_j - gam/2
denom_Bc = (wj - w0 - 1j*gam/2)

diff_jk  = wj - wbath
safe_jk  = np.where(np.abs(diff_jk) < 1e-30, 1e-30, diff_jk)
denom_k  = (w0 - wbath)**2 + (gam/2)**2
wgt      = ucoup**2 * nk0 / denom_k

sum_uk    = np.sum(ucoup)
TA_pre    = (ns0+1.0)*uj**2*sum_uk**2 / (4.0*w0**2*(wj+w0)**2)
TB_weight = uj**2 * ucoup**2 * nk0 / (4.0*w0**2)

print(f"Series {SERIES} | γ={gam:.2e} Ha | ωj={wj:.4e} Ha | nj(0)={nj:.4f}")

# ============================================================
#  n(∞,t) — exact long-time limit from the image equation
#
#  n∞(t) = D0 + D1_inf + D2_inf + D3_inf
#
#  D0     : nj                                  (constant)
#  D1_inf : Re{ i|uj|²nj/(ω̃₀-ωj+iγ/2)
#               × [-1/(iω̃₀-iωj-γ/2)] }         (constant)
#  D2_inf : |uj|²ns0 / denom_j                  (constant)
#  D3_inf : |uj|² Σk |uk|²nk/denom_k ×
#             [ 1/denom_jr
#               - Re{(1-e^{i(ωj-ωk)t}) /
#                    ((ωj-ω̃₀-iγ/2)(ωj-ωk))}    (oscillates)
#               + (2-2cos((ωj-ωk)t))/(ωj-ωk)²  (oscillates) ]
#
#  NOTE: TA and TB do NOT appear in n∞(t)
# ============================================================
def precompute_ninf(t_arr):
    N = len(t_arr)
    d = {}

    # D0
    d['D0'] = np.full(N, nj)

    # D1
    denom_D1 = delta_j + 1j*gam/2
    if abs(alpha_j) > 1e-30:
        bracket = ( - 1.0)/alpha_j - t_arr
    else:
        bracket = np.zeros(N, dtype=complex)
    d['D1'] = np.real(1j * uj**2 * nj / denom_D1 * bracket)

    # D2
    cos_j = (0
             - 2.0*0*np.cos(delta_j*t_arr)
             + 1.0)
    d['D2'] = uj**2 * ns0 / denom_j * cos_j

    # D3A, D3B, D3C
    D3A = np.zeros(N)
    D3B = np.zeros(N)
    D3C = np.zeros(N)
    wgt = ucoup**2 * nk0 / denom_k

    for it, t in enumerate(t_arr):
        cos_jt = (0
                  - 2.0*0*np.exp(-gam*t/2)*np.cos(delta_j*t)
                  + 1.0)

        # A: raw
        A_val = cos_jt / denom_jr

        # B: raw division by safe_jk
        exp1    = 0*np.exp((1j*(w0 - wbath) - gam/2)*t)
        exp2    = 0*np.exp((1j*(w0 - wj)    - gam/2)*t)
        exp3    = np.exp(1j*diff_jk*t)
        numer_B = exp1 - exp2 - exp3 + 1.0
        B_val   = -np.real(numer_B / (denom_Bc * safe_jk))

        # C: raw division by safe_jk**2
        C_val = (2.0 - 2.0*np.cos(diff_jk*t)) / safe_jk**2

        D3A[it] = uj**2 * np.sum(wgt * A_val)
        D3B[it] = uj**2 * np.sum(wgt * B_val)
        D3C[it] = uj**2 * np.sum(wgt * C_val)

    d['D3A'] = D3A
    d['D3B'] = D3B
    d['D3C'] = D3C

    # TA — safe (wj+w0 never zero)
    d['TA'] = TA_pre * (2.0 - 2.0*np.cos((wj + w0)*t_arr))

    # TB — raw
    TB = np.zeros(N)
    for it, t in enumerate(t_arr):
        TB[it] = np.sum(TB_weight * (2.0 - 2.0*np.cos(diff_jk*t)) / safe_jk**2)
    d['TB'] = TB

    return d
def precompute_nt(t_arr):
    N = len(t_arr)
    d = {}

    # D0
    d['D0'] = np.full(N, nj)

    # D1
    denom_D1 = delta_j + 1j*gam/2
    if abs(alpha_j) > 1e-30:
        bracket = ( - 1.0)/alpha_j - t_arr
    else:
        bracket = np.zeros(N, dtype=complex)
    d['D1'] = np.real(1j * uj**2 * nj / denom_D1 * bracket)

    # D2
    cos_j = (np.exp(-gam*t_arr)
             - 2.0*np.exp(-gam*t_arr/2)*np.cos(delta_j*t_arr)
             + 1.0)
    d['D2'] = uj**2 * ns0 / denom_j * cos_j

    # D3A, D3B, D3C
    D3A = np.zeros(N)
    D3B = np.zeros(N)
    D3C = np.zeros(N)
    wgt = ucoup**2 * nk0 / denom_k

    for it, t in enumerate(t_arr):
        cos_jt = (np.exp(-gam*t)
                  - 2.0*np.exp(-gam*t/2)*np.cos(delta_j*t)
                  + 1.0)

        # A: raw
        A_val = cos_jt / denom_jr

        # B: raw division by safe_jk
        exp1    = np.exp((1j*(w0 - wbath) - gam/2)*t)
        exp2    = np.exp((1j*(w0 - wj)    - gam/2)*t)
        exp3    = np.exp(1j*diff_jk*t)
        numer_B = exp1 - exp2 - exp3 + 1.0
        B_val   = -np.real(numer_B / (denom_Bc * safe_jk))

        # C: raw division by safe_jk**2
        C_val = (2.0 - 2.0*np.cos(diff_jk*t)) / safe_jk**2

        D3A[it] = uj**2 * np.sum(wgt * A_val)
        D3B[it] = uj**2 * np.sum(wgt * B_val)
        D3C[it] = uj**2 * np.sum(wgt * C_val)

    d['D3A'] = D3A
    d['D3B'] = D3B
    d['D3C'] = D3C

    # TA — safe (wj+w0 never zero)
    d['TA'] = TA_pre * (2.0 - 2.0*np.cos((wj + w0)*t_arr))

    # TB — raw
    TB = np.zeros(N)
    for it, t in enumerate(t_arr):
        TB[it] = np.sum(TB_weight * (2.0 - 2.0*np.cos(diff_jk*t)) / safe_jk**2)
    d['TB'] = TB

    return d



#---------------


#------------------------------------------------------------------------
print(f"\nPrecomputing {len(TMAX_6)} panels × {NPTS} pts ...")
panels = []
for tmax in TMAX_6:
    t = np.linspace(0.0, tmax, NPTS)
    panels.append({
        't'   : t,
        'nt'  : precompute_nt(t),
        'ninf': precompute_ninf(t),
        'tmax': tmax
    })
    print(f"  tmax={tmax:.1e} done")

# ============================================================
####------ t-relax -----

# frequency differences
diff_k = w0 - wbath

# Lorentzian denominator
denom_k = diff_k**2 + (gam/2)**2

# avoid exact resonance
safe_diff = diff_k.copy()
safe_diff[np.abs(safe_diff)<1e-12] = np.inf

# Full bath transient amplitude A
A = np.abs(

      uj**2 * ns0 / denom_j

    -2.0*uj**2*nj/denom_j

    -2.0*uj**2*np.sum(
          (ucoup**2 * nk0 / denom_k)
          *
          ((wj-w0)/safe_diff)
      )

)
# ----- relaxation time -----

ALL_KEYS = ['D0','D1','D2','D3A','D3B','D3C','TA','TB']
# long-time grid for n_infinite


ninf = precompute_ninf(t)

# total n∞
ninf_sum = np.zeros(NPTS)

for k in ALL_KEYS:
    ninf_sum += ninf[k]

# steady-state oscillation amplitude
A_inf = 0.5*(np.max(ninf_sum)-np.min(ninf_sum))

alpha = 0.1
eps = alpha*A

t_relax = (2.0/gam)*np.log(A/eps)
print('A+' , A)
print("A_inf =",A_inf)
print("eps =",eps)
print("t_relax =",t_relax)
print("Relaxation time =",t_relax*AU2SEC)



# ============================================================
#  FIGURE
# ============================================================



ALL_KEYS = ['D0','D1','D2','D3A','D3B','D3C','TA','TB']
LABELS   = ['D0: n_j(0)',
            'D1: self-evol',
            'D2: sys→bath j',
            'D3A: k→j (cos)',
            'D3B: k→j (Re)',
            'D3C: k→j (2-2cos)',
            'TA: (ns+1)ΣΣ',
            'TB: |uj|²Σ|uk|²']

def p10(v):
    return int(np.floor(np.log10(abs(v)))) if v != 0 else 0

fig = plt.figure(figsize=(18, 9), facecolor='white')
fig.suptitle(
    rf'Discrete Bath  |  Series {SERIES}: $\gamma={gamma_eV}$ eV  '
    rf'$u_j^{{max}}={ujmax_eV}$ eV  $N={nbath}$  $j={pickj}$'
    rf'  [1 a.u.$=2.419\times10^{{-17}}$ s]',
    fontsize=10)

outer = gridspec.GridSpec(1, 2, figure=fig,
    left=0.005, right=0.995, top=0.94, bottom=0.09,
    wspace=0.02, width_ratios=[1, 4])

plots_gs = gridspec.GridSpecFromSubplotSpec(
    2, 3, subplot_spec=outer[1], hspace=0.48, wspace=0.30)
plot_axes = [fig.add_subplot(plots_gs[r, c])
             for r in range(2) for c in range(3)]

# Δω slider
ax_sl = plt.axes([0.018, 0.040, 0.170, 0.020])
slider = Slider(ax_sl, r'$\Delta\omega$ (eV)',
                1e-5, 0.05, valinit=0.005, color='steelblue')

# Radio: which quantity to plot
ax_radio = plt.axes([0.010, 0.750, 0.190, 0.120],
                    facecolor='#eef4fb')
radio = RadioButtons(ax_radio,
    [r'$n(t)$', r'$n(\infty)$', r'$n(t)-n(\infty)$'],
    active=2)
for lbl in radio.labels: lbl.set_fontsize(9)
ax_radio.set_title('View', fontsize=9, fontweight='bold', pad=3)
# Checkboxes
chk_ax = plt.axes([0.008, 0.110, 0.190, 0.620])
chk_ax.set_facecolor('#f5f5f5')
for sp in chk_ax.spines.values(): sp.set_edgecolor('#cccccc')
checks = CheckButtons(chk_ax, LABELS, [True]*len(LABELS))
for lbl in checks.labels: lbl.set_fontsize(8.5)
chk_ax.set_title('Toggle terms', fontsize=8.5, fontweight='bold', pad=4)

active  = set(ALL_KEYS)
view    = 2   # 0=n(t), 1=n(inf), 2=n(t)-n(inf)

VIEW_LABELS = [r'$n(t)$', r'$n(\infty)$', r'$n(t)-n(\infty)$']
YLAB        = [r'$n(t)$', r'$n(\infty)$', r'$n(t)-n(\infty)$']

def redraw(_=None):
    global active, view
    active = {k for k, s in zip(ALL_KEYS, checks.get_status()) if s}
    view   = radio.value_selected

    dw_au   = slider.val * eV2Ha
    t_cut  = 1.0/dw_au if dw_au > 0 else np.inf
    t_cut_s = t_cut * AU2SEC
    tc_exp  = p10(t_cut_s) if t_cut_s < 1e35 else 99



    for idx, (ax, pd) in enumerate(zip(plot_axes, panels)):
        ax.cla()
        ax.set_facecolor('white')
        for sp in ax.spines.values():
            sp.set_edgecolor('black'); sp.set_linewidth(0.8)

        t    = pd['t']
        tmax = pd['tmax']
        nt   = pd['nt']
        ninf = pd['ninf']

        nt_sum   = sum(nt[k]   for k in active) if active else np.zeros(NPTS)
        # For ninf: D3A/B/C are combined into 'D3'; TA/TB are zero arrays
        ninf_keys = active.copy()
        ninf_sum  = sum(ninf[k] for k in ninf_keys) if ninf_keys else np.zeros(NPTS)

        if view == r'$n(t)$':
            y = nt_sum
        elif view == r'$n(\infty)$':
            y = ninf_sum
        else:
            y = nt_sum - ninf_sum

        tmax_s = tmax * AU2SEC
        te     = p10(tmax_s)
        ts     = (10**te) / AU2SEC        # scale in a.u.

        ym = np.max(np.abs(y)) if np.any(y != 0) else 1.0
        ye = p10(ym) if ym > 0 else 0
        ys = 10**ye

        ax.plot(t/ts, y/ys, color='#2a7cb8', lw=0.9)

        # permanent n(∞) reference line (always shown, regardless of view)
        ninf_ref = np.mean(ninf_sum) / ys
        ax.axhline(y=ninf_ref, color='green', linestyle=':', linewidth=1.3)

        ax.set_xlabel(rf'$t\ (\times10^{{{te}}}$ s$)$', fontsize=6)
        ax.set_ylabel(rf'{view} $(\times10^{{{ye}}})$', fontsize=6)
        ax.set_title(
            rf'Panel {idx+1}: $t_{{max}}\approx10^{{{te}}}$ s  |  '
            rf'$t_{{cut}}\approx10^{{{tc_exp}}}$ s',
            fontsize=6.5, pad=3)
        ax.set_xlim(0, tmax/ts)
        ax.ticklabel_format(style='plain')
        ax.tick_params(labelsize=6)
        # relaxation time line (no label)
        ax.axvline(x=t_relax/ts, color='magenta', linestyle='--', linewidth=2)
    fig.canvas.draw_idle()

slider.on_changed(redraw)
radio.on_clicked(redraw)
checks.on_clicked(redraw)
redraw()
plt.show()
