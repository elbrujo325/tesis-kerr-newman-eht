#!/usr/bin/env python3
"""
=================================================================================
TESIS UNMSM — FIGURAS DE RESUMEN (Kerr-Newman carga débil)
=================================================================================

Genera figura de resumen con:
  (1) χ² vs δ (escaneo)
  (2) Predicción de u1 vs δ
  (3) Radio de sombra Reff vs δ
  (4) Exponente de Lyapunov γp vs δ (subanillos)
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from eht_tesis.modelo import (
    racio_Reff_taylor, desplazamiento_nulo_u1,
    radio_sombra_estatica, primer_nulo_u1, Reff_angular, rg,
)
from eht_tesis.subanillos import lyapunov_exponent, thinning_factor


def main():
    print("=" * 70)
    print("FIGURAS DE RESUMEN — Tesis Kerr-Newman")
    print("=" * 70)

    deltas = np.linspace(0.0, 0.5, 200)
    r_g = 1.0
    theta_g_uas = 5.08  # Sgr A*

    # (1) ratio Reff vs delta
    ratios = [racio_Reff_taylor(d, orden=2) for d in deltas]

    # (2) u1 vs delta (radio del anillo = 21 µas para Sgr A*, diámetro 42 µas)
    u1_vals = [primer_nulo_u1(21.0, delta=d) for d in deltas]

    # (3) Reff angular vs delta
    reff_vals = [Reff_angular(d, theta_g_uas, a=0.0) for d in deltas]

    # (4) Lyapunov vs delta
    gamma_vals = [lyapunov_exponent(0.0, d, r_g) for d in deltas]
    fthin_vals = [thinning_factor(g) for g in gamma_vals]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    ax = axes[0, 0]
    ax.plot(deltas, ratios, "b-", linewidth=2)
    ax.axhline(1.0, color="gray", linestyle=":", alpha=0.5)
    ax.set_xlabel("δ (carga débil)")
    ax.set_ylabel("Reff(δ) / Reff(0)")
    ax.set_title("Contracción de la sombra por carga débil")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(deltas, u1_vals, "b-", linewidth=2)
    ax.set_xlabel("δ (carga débil)")
    ax.set_ylabel("u₁ (Gλ)")
    ax.set_title("Desplazamiento del primer nulo de visibilidad")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.plot(deltas, reff_vals, "b-", linewidth=2)
    ax.set_xlabel("δ (carga débil)")
    ax.set_ylabel("Reff angular (µas)")
    ax.set_title(f"Radio angular efectivo (θ_g = {theta_g_uas} µas)")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(deltas, gamma_vals, "b-", linewidth=2, label="γ_p")
    ax.set_xlabel("δ (carga débil)")
    ax.set_ylabel("Exponente de Lyapunov γ_p")
    ax.set_title("γ_p vs δ (subanillos, a=0)")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("tesis_resumen.png", dpi=200, bbox_inches="tight")
    print("--> Figura guardada: tesis_resumen.png")

    # Imprimir valores clave
    print("\n--- Valores clave ---")
    print(f"Reff(0)/Reff(0)      = {ratios[0]:.6f}")
    print(f"Reff(0.1)/Reff(0)    = {racio_Reff_taylor(0.1):.6f}")
    print(f"u1(0)/u1(0)          = {desplazamiento_nulo_u1(0.0):.6f}")
    print(f"u1(0.1)/u1(0)        = {desplazamiento_nulo_u1(0.1):.6f}")
    print(f"γ_p(0)               = {lyapunov_exponent(0.0, 0.0, r_g):.6f}")
    print(f"γ_p(0.1)             = {lyapunov_exponent(0.0, 0.1, r_g):.6f}")
    print(f"D = 1/27             = {1.0/27.0:.6f}")


if __name__ == "__main__":
    main()
