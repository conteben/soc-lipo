"""Profil de courant d'un vol de drone : décollage, montée, croisière, stationnaire, retour (RTH), atterrissage."""
import numpy as np


def profil_mission(dt=0.1, rng=None, echelle=1.0):
    """Retourne le courant (A) d'une mission type d'environ 9 minutes.

    echelle permet de faire varier la consommation (vent, masse...) pour le Monte-Carlo.
    """
    rng = np.random.default_rng() if rng is None else rng
    phases = [  # (durée en s, courant moyen en A)
        (5, 25.0),    # décollage
        (20, 18.0),   # montée
        (200, 13.0),  # croisière aller
        (120, 11.0),  # stationnaire (prise de vue)
        (180, 14.0),  # retour automatique (RTH)
        (15, 9.0),    # descente et atterrissage
    ]
    I = np.concatenate([np.full(int(d / dt), c) for d, c in phases]) * echelle
    # fluctuations de pilotage et de vent (bruit filtré, corrélé dans le temps)
    w = rng.standard_normal(len(I))
    alpha = np.exp(-dt / 2.0)
    fluct = np.empty_like(w); acc = 0.0
    for k in range(len(w)):
        acc = alpha * acc + np.sqrt(1 - alpha**2) * w[k]
        fluct[k] = acc
    return np.clip(I + 1.5 * fluct, 0.0, None)
