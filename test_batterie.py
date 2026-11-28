"""Tests unitaires du modèle de batterie. Lancer : python -m pytest -q"""
import numpy as np
from batterie import ParamsBatterie, ocv, docv_dsoc, simuler

P = ParamsBatterie()


def test_ocv_bornes():
    assert np.isclose(ocv(1.0, P), 3 * 4.20)
    assert np.isclose(ocv(0.0, P), 3 * 3.27)


def test_ocv_croissante():
    s = np.linspace(0, 1, 501)
    assert np.all(np.diff(ocv(s, P)) >= 0)
    assert np.all(docv_dsoc(s, P) > 0)


def test_conservation_charge():
    # 2,3 A pendant 30 min doivent consommer exactement 50 % d'une batterie de 2,3 Ah
    dt = 1.0
    sim = simuler(np.full(1801, 2.3), dt, P, soc0=1.0)
    assert np.isclose(sim["soc"][-1], 0.5, atol=1e-9)


def test_chute_ohmique_instantanee():
    # au premier instant d'un échelon, V1 = 0 : la chute vaut exactement R0 * I
    sim = simuler(np.full(10, 20.0), 0.1, P, soc0=0.8)
    assert np.isclose(ocv(0.8, P) - sim["v"][0], P.R0 * 20.0)


def test_regime_permanent_rc():
    # après 10 constantes de temps à courant constant, V1 tend vers R1 * I
    dt = 0.1
    n = int(10 * P.tau / dt)
    sim = simuler(np.full(n, 10.0), dt, P, soc0=0.9)
    assert np.isclose(sim["v1"][-1], P.R1 * 10.0, rtol=1e-3)


def test_repos_sans_courant():
    sim = simuler(np.zeros(100), 0.1, P, soc0=0.6)
    assert np.allclose(sim["soc"], 0.6)
    assert np.allclose(sim["v"], ocv(0.6, P))
