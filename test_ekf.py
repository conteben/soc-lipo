"""Tests unitaires des estimateurs. Lancer : python -m pytest -q"""
import numpy as np
from batterie import ParamsBatterie, simuler, mesurer
from ekf_soc import ComptageCoulombs, EKFSOC, executer

P = ParamsBatterie()
DT = 0.1


def _vol(soc0=0.9, n=3000, courant=12.0, seed=0):
    rng = np.random.default_rng(seed)
    sim = simuler(np.full(n, courant), DT, P, soc0=soc0)
    v, i = mesurer(sim, rng=rng)
    return sim, v, i


def test_comptage_sans_bruit_exact():
    sim = simuler(np.full(1000, 10.0), DT, P, soc0=0.8)
    est, _, _ = executer(ComptageCoulombs(P, DT, 0.8), sim["I"], sim["v"])
    assert np.allclose(est, sim["soc"], atol=1e-12)


def test_ekf_converge_depuis_mauvaise_init():
    sim, v, i = _vol(soc0=0.85)
    est, _, _ = executer(EKFSOC(P, DT, soc0=1.0), i, v)
    cc, _, _ = executer(ComptageCoulombs(P, DT, 1.0), i, v)
    assert abs(est[-1] - sim["soc"][-1]) < 0.02          # EKF : moins de 2 points de SOC
    assert abs(cc[-1] - sim["soc"][-1]) > 0.14           # comptage : garde l'erreur de 15 points


def test_ekf_covariance_decroit():
    _, v, i = _vol(soc0=0.85)
    ekf = EKFSOC(P, DT, soc0=1.0)
    s0 = ekf.sigma_soc
    executer(ekf, i, v)
    assert ekf.sigma_soc < s0 / 3


def test_ekf_coherent_nis():
    # en régime établi, la moyenne du NIS doit être proche de 1 (dimension de la mesure)
    sim, v, i = _vol(soc0=0.9, n=6000, seed=3)
    _, _, nis = executer(EKFSOC(P, DT, soc0=0.9, sigma_soc0=0.01), i, v)
    assert 0.6 < np.mean(nis[1000:]) < 1.4


def test_ekf_biais_estime_le_biais():
    from ekf_soc import EKFSOCBiais
    rng = np.random.default_rng(7)
    sim = simuler(np.full(6000, 12.0) + 3 * np.sin(np.arange(6000) * DT / 5), DT, P, soc0=0.9)
    v, i = mesurer(sim, biais_i=0.5, rng=rng)
    ekf = EKFSOCBiais(P, DT, soc0=0.9, sigma_soc0=0.05)
    est, _, _ = executer(ekf, i, v)
    assert abs(ekf.biais - 0.5) < 0.1
    assert abs(est[-1] - sim["soc"][-1]) < 0.01
