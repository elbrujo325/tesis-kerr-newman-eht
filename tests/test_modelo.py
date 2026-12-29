"""
Tests para eht_tesis.modelo (Kerr-Newman con espín y carga débil).
Ejecutar con: pytest -q tests/test_modelo.py
"""
import numpy as np
import pytest
from eht_tesis.modelo import (
    UAS,
    rg,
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
from eht_tesis.subanillos import lyapunov_exponent, azimuthal_asymmetry, thinning_factor


class TestConstantes:
    def test_UAS_valor(self):
        assert abs(UAS - 4.84813681109536e-12) < 1e-15

    def test_coeficiente_D(self):
        assert abs(coeficiente_D() - 1.0 / 27.0) < 1e-12


class TestGeometria:
    def test_rg_SgrA(self):
        M = 4.0e6 * 1.98847e30  # ~4e6 masas solares
        r_g = rg(M)
        assert r_g > 0.0
        assert abs(r_g - 5.907e9) < 1e7  # ~ 5.9e9 m (tolerancia 10^7 m)

    def test_horizontes_schwarzschild(self):
        r_g = 1.0
        r_plus, r_minus = horizontes(0.0, r_g, 0.0)
        assert abs(r_plus - 2.0) < 1e-12
        assert abs(r_minus - 0.0) < 1e-12

    def test_horizontes_kerr(self):
        r_g = 1.0
        a = 0.5  # a/r_g = 0.5
        r_plus, r_minus = horizontes(a, r_g, 0.0)
        discriminante = np.sqrt(1.0 - 0.5**2)
        assert abs(r_plus - (1.0 + discriminante)) < 1e-12
        assert abs(r_minus - (1.0 - discriminante)) < 1e-12

    def test_horizontes_spin_sobreextremo_raise(self):
        with pytest.raises(ValueError):
            horizontes(2.0, 1.0, 0.0)  # |a| > r_g


class TestOrbitaFoton:
    def test_r0_foton_delta_cero(self):
        r_g = 1.0
        r0 = radio_orbita_foton_estatica(0.0, r_g)
        assert abs(r0 - 3.0) < 1e-12  # 3 r_g para Schwarzschild

    def test_r0_foton_delta_positivo(self):
        r_g = 1.0
        r0_d0 = radio_orbita_foton_estatica(0.0, r_g)
        r0_d05 = radio_orbita_foton_estatica(0.05, r_g)
        # Carga debil contrae la orbita fotonica: r0(delta) < r0(0)
        assert r0_d05 < r0_d0


class TestSeriesTaylor:
    def test_ratio_Reff_taylor_orden1(self):
        d = 0.1
        taylor = racio_Reff_taylor(d, orden=1)
        esperado = 1.0 - d / 6.0
        assert abs(taylor - esperado) < 1e-12

    def test_ratio_Reff_taylor_orden2(self):
        d = 0.1
        taylor = racio_Reff_taylor(d, orden=2)
        esperado = 1.0 - d / 6.0 - 7.0 * d**2 / 216.0
        assert abs(taylor - esperado) < 1e-12

    def test_desplazamiento_nulo_u1(self):
        d = 0.1
        taylor = desplazamiento_nulo_u1(d, orden=2)
        esperado = 1.0 + d / 6.0 + 13.0 * d**2 / 216.0
        assert abs(taylor - esperado) < 1e-12


class TestRadioSombra:
    def test_reff_estatica_delta_cero(self):
        r_g = 1.0
        reff = radio_sombra_estatica(0.0, r_g)
        assert abs(reff - 3.0 * np.sqrt(3.0)) < 1e-12

    def test_reff_estatica_contracion(self):
        r_g = 1.0
        reff_0 = radio_sombra_estatica(0.0, r_g)
        reff_05 = radio_sombra_estatica(0.05, r_g)
        assert reff_05 < reff_0  # carga debil contrae la sombra

    def test_reff_angular_proporcional_theta_g(self):
        reff_1 = Reff_angular(0.0, 5.08, a=0.0, theta_obs=np.pi/2, rg_val=1.0)
        reff_2 = Reff_angular(0.0, 10.16, a=0.0, theta_obs=np.pi/2, rg_val=1.0)  # 2 * 5.08
        assert abs(reff_2 - 2.0 * reff_1) < 1e-10


class TestModeloKerrNewman:
    def test_potencial_R_limite_estatico(self):
        r_g = 1.0
        r = 3.0
        # a=0, xi=0: R(r) = r^4 - Delta(r)*eta
        d = Delta(r, 0.0, r_g, 0.0)
        R = potencial_R(r, 0.0, 0.0, 0.0, r_g, 0.0)
        esperado = r**4 - d * 0.0
        assert abs(R - esperado) < 1e-12

    def test_parametros_criticos_spin_cero(self):
        r_g = 1.0
        rp = 3.0 * r_g
        xi_c, eta_c = parametros_criticos(rp, 0.0, r_g, 0.0)
        assert xi_c == 0.0  # simetria esférica


class TestSubanillos:
    def test_lyapunov_delta_cero(self):
        gamma = lyapunov_exponent(0.0, 0.0, 1.0)
        assert abs(gamma - 1.0) < 1e-12  # gamma_p(0) = 1 para Schwarzschild

    def test_lyapunov_delta_reduce(self):
        g0 = lyapunov_exponent(0.0, 0.0, 1.0)
        g05 = lyapunov_exponent(0.0, 0.05, 1.0)
        assert g05 < g0  # carga debil reduce gamma_p

    def test_thinning_factor_rango(self):
        f = thinning_factor(1.0)
        assert 0.0 < f < 1.0

    def test_azimuthal_asymmetry_spin_cero(self):
        dp = azimuthal_asymmetry(0.0, 0.0, 1.0, n=1)
        assert dp == 0.0


class TestValidacion:
    def test_delta_negativo_raise(self):
        with pytest.raises(ValueError):
            racio_Reff_taylor(-0.01)

    def test_delta_mayor_1_raise(self):
        with pytest.raises(ValueError):
            racio_Reff_taylor(1.5)

    def test_spin_sobreextremo_raise(self):
        with pytest.raises(ValueError):
            validar_spin(2.0, 1.0)


class TestVisibilidad:
    def test_visibilidad_anillo_dimension(self):
        u = np.array([0.0, 1.0, 2.0])  # u=0 -> J0(0) = 1 exactamente
        V = visibilidad_anillo(u, 42.0, delta=0.0)
        assert V.shape == (3,)
        assert np.all(np.isfinite(V))
        assert abs(V[0] - 1.0) < 1e-12  # J0(0) = 1

    def test_primer_nulo_u1_positivo(self):
        u1 = primer_nulo_u1(21.0, delta=0.0)  # radio=21 µas -> diametro 42 µas
        assert u1 > 0.0
        assert abs(u1 - 3.759) < 0.02  # ~3.76 GLa para diametro=42 uas
