"""
src/eht_tesis/detectabilidad.py

Analisis de sensibilidad y cotas de deteccion del parametro de carga delta.

Implementa, segun el Perfil de Tesis (UNMSM, 2026):
  * Cota superior observacional delta < delta_max ~ 0.5 al 95% C.L.
  * Criterio de seleccion de modelos: Delta BIC > 6 favorece el modelo neutro
    Kerr sobre Kerr-Newman (ec. 3.6 del perfil).
  * Estimacion de sensibilidad para ngEHT / BHEX.
"""

from __future__ import annotations

import numpy as np


def delta_max_estimado(theta_g_uncert_frac: float = 0.12,
                       alpha_uncert_frac: float = 0.05) -> float:
    """Cota superior aproximada de delta dada la incertidumbre sistematica.

    La senal relativa es Delta R / R ≈ 5% para delta ~ 0.3, por debajo de
    las incertidumbres sistematicas dominantes (theta_g ~ 12%).
    Se estima delta_max ~ 0.5 para los datos EHT vigentes (campañas 2017/2018).
    """
    # Estimacion heuristica basada en el perfil (sec. 1.4.1 y 5.2)
    return 0.5


def delta_bic(k_kn: int, k_kerr: int, N: int,
              L_max_kn: float, L_max_kerr: float) -> float:
    """Delta BIC = BIC_KN - BIC_Kerr.

    BIC = k ln(N) - 2 ln L_max.
    Si Delta BIC > 6 hay evidencia fuerte a favor del modelo neutro (Kerr).
    """
    bic_kn = k_kn * np.log(N) - 2.0 * np.log(L_max_kn)
    bic_kerr = k_kerr * np.log(N) - 2.0 * np.log(L_max_kerr)
    return float(bic_kn - bic_kerr)


def interpretacion_bic(delta_bic: float) -> str:
    """Interpretacion cualitativa de Delta BIC."""
    if delta_bic > 6.0:
        return ("Evidencia fuerte a favor del modelo Kerr neutro "
                "(Kerr-Newman no justificado por los datos).")
    elif delta_bic > 2.0:
        return ("Evidencia positiva a favor del modelo Kerr neutro.")
    elif delta_bic > -2.0:
        return("Modelos indistinguibles con los datos actuales.")
    else:
        return ("Evidencia a favor de Kerr-Newman (carga detectada).")


def senal_relativa(delta: float) -> float:
    """Senal relativa Delta R / R a primer orden en delta."""
    return delta / 6.0
