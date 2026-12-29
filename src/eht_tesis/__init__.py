"""eht_tesis - Paquete para análisis de tesis Kerr-Newman carga débil con espín.

Módulos:
  modelo        - Métrica Kerr-Newman, Hamilton-Jacobi, R(r), (xi_c, eta_c),
                  R_bar(a, delta, theta_obs), desplazamiento de nulos u1.
  subanillos    - Exponente de Lyapunov gamma_p(a, delta) y asimetria azimutal
                  delta_p(a, delta) para jerarquia de subanillos n >= 1.
  ajuste        - Modelo de visibilidad anillo gaussiano-Bessel, ajuste chi^2.
  mcmc          - Inferencia bayesiana MCMC (emcee + dynesty) sobre visibilidades EHT.
  detectabilidad - Analisis de sensibilidad y cotas de deteccion de delta.
"""

__version__ = "2.0.0"
__author__ = "Henry Paolo Alfaro Sotil"
__description__ = ("Analisis perturbativo de la esfera de fotones y detectabilidad "
                   "de la sombra en Kerr-Newman con carga debil")

from .modelo import (
    G,
    C_LIGHT,
    EPS0,
    UAS,
    rg,
    theta_g,
    delta_param,
    validar_delta,
    validar_spin,
    Delta,
    Sigma,
    horizontes,
    potencial_R,
    parametros_criticos,
    radio_orbita_foton_estatica,
    coeficiente_D,
    racio_Reff_taylor,
    desplazamiento_nulo_u1,
    radio_sombra_estatica,
    radio_medio_aparente,
    Reff_angular,
    visibilidad_anillo,
    primer_nulo_u1,
)

try:
    from .subanillos import (
        lyapunov_exponent,
        azimuthal_asymmetry,
        thinning_factor,
        subring_flux_ratio,
    )
    _has_subanillos = True
except ImportError:
    _has_subanillos = False

__all__ = [
    "G", "C_LIGHT", "EPS0", "UAS",
    "rg", "theta_g", "delta_param",
    "validar_delta", "validar_spin",
    "Delta", "Sigma", "horizontes",
    "potencial_R", "parametros_criticos",
    "radio_orbita_foton_estatica",
    "coeficiente_D", "racio_Reff_taylor",
    "desplazamiento_nulo_u1", "radio_sombra_estatica",
    "radio_medio_aparente", "Reff_angular",
    "visibilidad_anillo", "primer_nulo_u1",
    "__version__", "__author__", "__description__",
]

if _has_subanillos:
    __all__ += [
        "lyapunov_exponent", "azimuthal_asymmetry",
        "thinning_factor", "subring_flux_ratio",
    ]
