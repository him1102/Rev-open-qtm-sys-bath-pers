"""
Isolated Evaluation of a Single Term from the Bath Expansion
============================================================
Computes and plots only the specified term:
   |u_i|^2 * (γ^3 / (8*π*ω0^2)) * [Time Factor] * [Bracketed Content]
"""

import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
# 1. PHYSICAL CONSTANTS & PARAMETERS (Atomic Units / Hartree)
# ==============================================================================
eV2Ha = 1.0 / 27.211

# System configuration
w0 = 2.0 * eV2Ha         # Central oscillator frequency (e.g., 2 eV)
gam = 0.1 * eV2Ha        # Damping rate γ (e.g., 0.1 eV)
kT = 0.025 * eV2Ha       # Thermal energy at room temperature (~25 meV)
beta = 1.0 / kT          # Inverse temperature β

# Selected mode i properties
wi = 1.95 * eV2Ha        # Frequency of mode i (near resonance)
ui = 0.05 * eV2Ha        # Coupling strength u_i
Cap_Delta = 0.02 * eV2Ha # Principal value shift Δ

# Derived complex frequency Ω = ω0 + Δ - iγ/2
Om = (w0 + Cap_Delta) - 1j * (gam / 2.0)
Oms = np.conj(Om)

# Matsubara summation cutoff
N_MATS = 500

# Time array for plotting
t_max = 200.0 / gam      # Plot up to a few relaxation times
t = np.linspace(0, t_max, 1000)

print("--- Parameter Set ---")
print(f"ω0        = {w0:.5f} Ha ({w0/eV2Ha:.3f} eV)")
print(f"γ         = {gam:.5f} Ha ({gam/eV2Ha:.3f} eV)")
print(f"β         = {beta:.2f} Ha^-1")
print(f"Ω         = {Om.real:.5f} + {Om.imag:.5f}i")
print(f"Mode ω_i  = {wi:.5f} Ha")
print(f"Coupling  = {ui:.5f} Ha")

# ==============================================================================
# 2. EVALUATING THE COMPONENT PARTS
# ==============================================================================

# Constant Prefactor
prefactor = (ui**2) * (gam**3) / (8.0 * np.pi * (w0**2))

# Time-Dependent Factor
# Note: Added 't' into the cosine argument as implied by the transient damping e^(-γt/2)
denominator = (wi - w0 - Cap_Delta)**2 + (gam**2 / 4.0)
time_factor = (1.0 - np.exp(-1j * gam * t) - 2.0 * np.exp(-gam * t / 2.0) * np.cos((w0 + Cap_Delta - wi) * t)) / denominator

# Matsubara Summation inside the bracket
matsubara_sum = 0.0 + 0.0j
for n in range(1, N_MATS + 1):
    nu_n = 2 * np.pi * n / beta
    term_n = 1.0 / (2.0 * (-1j * nu_n - Om) * (-1j * nu_n - Oms)) - Om / (1j * gam * (Om**2 + nu_n**2))
    matsubara_sum += term_n

# --- Bracket Variant A: Literal Interpretation (Multiplied together) ---
bracket_literal = (
    (np.pi / gam) * (2.0 * np.pi * 1j / beta) * (1.0 / (np.abs(Om)**2) - 1.0 / (1j * gam * Om)) * (4.0 * np.pi * 1j / beta) * matsubara_sum
)

# --- Bracket Variant B: Standard Contour Sign Convention (Additive/Subtractive) ---
bracket_standard = (
    (np.pi / gam) 
    - (2.0 * np.pi * 1j / beta) * (1.0 / (np.abs(Om)**2) - 1.0 / (1j * gam * Om)) 
    - (4.0 * np.pi * 1j / beta) * matsubara_sum
)

# Full Term Calculation
term_variant_A = prefactor * time_factor * bracket_literal
term_variant_B = prefactor * time_factor * bracket_standard

# ==============================================================================
# 3. PLOTTING THE RESULT
# ==============================================================================
plt.figure(figsize=(12, 6))

# Plot Real and Imaginary parts of Variant B (Standard Sign Convention)
plt.plot(t * gam, np.real(term_variant_B),  color="blue", lw=2)
plt.plot(t * gam, np.imag(term_variant_B), color="red", linestyle="--", lw=1.5)

# Plot Real part of Variant A for comparison
plt.plot(t * gam, np.real(term_variant_A),  color="green", linestyle=":", lw=1.5)

plt.axhline(0, color="black", lw=0.5, alpha=0.5)
plt.xlabel(r"Normalized Time ($\gamma t$)", fontsize=11)
plt.ylabel("Term Amplitude", fontsize=11)
plt.title(r"Isolated Evaluation of $|u_i|^2 \frac{\gamma^3}{8\pi\omega_0^2} \frac{1-e^{-i\gamma t}-2e^{-\gamma t/2}\cos((\omega_0+\Delta-\omega_i)t)}{(\omega_i-\omega_0-\Delta)^2+\gamma^2/4} \times [\text{Bracket}]$", fontsize=11, pad=15)
plt.legend(loc="best", fontsize=10)
plt.grid(True, linestyle=":", alpha=0.6)

plt.tight_layout()
plt.show()