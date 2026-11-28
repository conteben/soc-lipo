"""Prédiction de l'énergie du retour automatique (RTH) et simulation d'une mission avec déclenchement du RTH.

Scénario : le drone part à D mètres du point de départ, puis reste en stationnaire.
Le logiciel déclenche le retour quand l'énergie estimée restante atteint
« énergie du retour prédite + réserve à l'atterrissage + marge de sécurité ».
"""
from dataclasses import dataclass, replace
import numpy as np
from batterie import ParamsBatterie, ocv
from ekf_soc import EKFSOC


@dataclass
class Mission:
    distance: float = 1500.0     # distance au point de départ (m)
    vitesse: float = 10.0        # vitesse aller et retour (m/s)
    i_aller: float = 13.0        # courant moyen à l'aller (A)
    i_station: float = 11.0      # courant moyen en stationnaire (A)
    i_retour: float = 14.0       # courant moyen au retour, sans vent (A)
    t_atterro: float = 15.0      # durée de l'atterrissage (s)
    i_atterro: float = 9.0       # courant à l'atterrissage (A)
    soc_reserve: float = 0.10    # SOC visé à l'atterrissage


@dataclass
class Incertitudes:
    """Ce que le logiciel ne connaît pas exactement (un tirage par vol)."""
    soc0: tuple = (0.90, 1.00)   # SOC réel au décollage, tiré uniformément (le logiciel suppose 1,00)
    sigma_capacite: float = 0.10 # Ah
    sigma_r0: float = 0.003      # ohm
    sigma_biais: float = 0.20    # A, biais du capteur de courant
    sigma_vent: float = 0.10     # facteur multiplicatif sur le courant du retour (vent de face ou arrière)
    sigma_station: float = 0.10  # facteur multiplicatif sur le courant en stationnaire


def predire_soc_atterrissage(soc_est, i_recent, m: Mission, p: ParamsBatterie):
    """SOC prédit à l'atterrissage si le retour est déclenché maintenant.

    Le courant du retour est prédit à partir du courant mesuré récemment, corrigé du rapport
    nominal retour/stationnaire (on ne connaît pas le vent du retour)."""
    t_retour = m.distance / m.vitesse
    i_ret_pred = i_recent * m.i_retour / m.i_station
    q_besoin = (i_ret_pred * t_retour + m.i_atterro * m.t_atterro) / 3600.0
    return soc_est - q_besoin / p.Q_Ah


def simuler_vol(m: Mission, inc: Incertitudes, marge: float, rng, dt=0.5, p_nom=ParamsBatterie()):
    """Simule un vol complet. Retourne (SOC réel à l'atterrissage, SOC prédit au déclenchement)."""
    # --- tirage de la « vraie » batterie et des conditions du vol
    vrai = replace(p_nom,
                   Q_Ah=max(1.5, rng.normal(p_nom.Q_Ah, inc.sigma_capacite)),
                   R0=max(0.005, rng.normal(p_nom.R0, inc.sigma_r0)))
    soc = rng.uniform(*inc.soc0)
    biais = rng.normal(0.0, inc.sigma_biais)
    f_vent = rng.normal(1.0, inc.sigma_vent)
    f_station = rng.normal(1.0, inc.sigma_station)

    ekf = EKFSOC(p_nom, dt, soc0=1.0)
    a = np.exp(-dt / vrai.tau); v1 = 0.0
    fen = int(60 / dt); hist_i = []            # fenêtre de 60 s pour le courant récent
    t_aller = m.distance / m.vitesse

    def avancer(I):
        nonlocal soc, v1
        v = ocv(soc, vrai) - v1 - vrai.R0 * I + 0.010 * rng.standard_normal()
        i_mes = I + biais + 0.20 * rng.standard_normal()
        est = ekf.pas(i_mes, v)
        soc -= I * dt / (3600.0 * vrai.Q_Ah)
        v1 = a * v1 + vrai.R1 * (1 - a) * I
        return est, i_mes

    # --- aller
    for _ in range(int(t_aller / dt)):
        est, i_mes = avancer(m.i_aller + 1.0 * rng.standard_normal())
        hist_i.append(i_mes)
    # --- stationnaire jusqu'au déclenchement du RTH
    soc_pred = None
    for _ in range(int(3600 / dt)):
        est, i_mes = avancer(m.i_station * f_station + 1.0 * rng.standard_normal())
        hist_i.append(i_mes)
        soc_pred = predire_soc_atterrissage(est, np.mean(hist_i[-fen:]), m, p_nom)
        if soc_pred <= m.soc_reserve + marge:
            break
    # --- retour puis atterrissage, avec le vrai vent
    for _ in range(int(m.distance / m.vitesse / dt)):
        avancer(m.i_retour * f_vent + 1.0 * rng.standard_normal())
    for _ in range(int(m.t_atterro / dt)):
        avancer(m.i_atterro)
    return soc, soc_pred
