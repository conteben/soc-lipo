"""Tests de la prédiction RTH. Lancer : python -m pytest -q"""
import numpy as np
from batterie import ParamsBatterie
from rth import Mission, Incertitudes, predire_soc_atterrissage, simuler_vol

P = ParamsBatterie()
M = Mission()


def test_prediction_bilan_de_charge():
    # retour de 150 s à 14 A + 15 s à 9 A = 0,621 Ah, soit 27 points sur 2,3 Ah
    soc = predire_soc_atterrissage(0.5, i_recent=M.i_station, m=M, p=P)
    attendu = 0.5 - (14.0 * 150 + 9.0 * 15) / 3600 / 2.3
    assert np.isclose(soc, attendu)


def test_vol_sans_incertitude_atterrit_a_la_reserve():
    inc = Incertitudes(soc0=(1.0, 1.0), sigma_capacite=0, sigma_r0=0, sigma_biais=0,
                       sigma_vent=0, sigma_station=0)
    reel, pred = simuler_vol(M, inc, marge=0.0, rng=np.random.default_rng(0))
    assert abs(reel - M.soc_reserve) < 0.015
    assert abs(pred - reel) < 0.015
