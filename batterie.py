"""Modèle de batterie LiPo à circuit équivalent (modèle de Thévenin à une branche RC).

    V_borne = OCV(SOC) - V1 - R0 * I          (I > 0 en décharge)
    dSOC/dt = -I / (3600 * Q)
    dV1/dt  = -V1 / (R1*C1) + I / C1

Paramètres par défaut : pack 3S 2300 mAh (type Tattu 45C), valeurs typiques à identifier
plus tard sur la vraie batterie.
"""
from dataclasses import dataclass, field
import numpy as np

# Courbe OCV(SOC) typique d'un élément LiPo (V), de 0 % à 100 %
SOC_TABLE = np.array([0.00, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00])
OCV_CELL = np.array([3.27, 3.50, 3.61, 3.70, 3.75, 3.79, 3.83, 3.87, 3.93, 4.00, 4.08, 4.20])


@dataclass
class ParamsBatterie:
    n_cells: int = 3          # éléments en série
    Q_Ah: float = 2.3         # capacité (Ah)
    R0: float = 0.020         # résistance ohmique du pack (ohm)
    R1: float = 0.010         # résistance de polarisation (ohm)
    C1: float = 2000.0        # capacité de polarisation (F) -> tau = 20 s
    ocv_soc: np.ndarray = field(default_factory=lambda: SOC_TABLE.copy())
    ocv_cell: np.ndarray = field(default_factory=lambda: OCV_CELL.copy())

    @property
    def tau(self) -> float:
        return self.R1 * self.C1


def ocv(soc, p: ParamsBatterie):
    """Tension à vide du pack (V) pour un état de charge soc (0 à 1)."""
    s = np.clip(soc, 0.0, 1.0)
    return p.n_cells * np.interp(s, p.ocv_soc, p.ocv_cell)


def docv_dsoc(soc, p: ParamsBatterie):
    """Pente de la courbe OCV(SOC) du pack (V par unité de SOC), utile pour l'EKF."""
    s = np.clip(soc, 0.0, 1.0)
    pentes = np.diff(p.ocv_cell) / np.diff(p.ocv_soc)
    i = np.clip(np.searchsorted(p.ocv_soc, s, side="right") - 1, 0, len(pentes) - 1)
    return p.n_cells * pentes[i]


def simuler(courant, dt, p: ParamsBatterie, soc0=1.0, v1_0=0.0):
    """Simule la batterie (modèle exact discrétisé) pour un profil de courant.

    Retourne un dict de tableaux : t, I, soc, v1, v (tension aux bornes).
    """
    n = len(courant)
    a = np.exp(-dt / p.tau)
    soc = np.empty(n); v1 = np.empty(n); v = np.empty(n)
    s, x1 = soc0, v1_0
    for k, I in enumerate(courant):
        soc[k], v1[k] = s, x1
        v[k] = ocv(s, p) - x1 - p.R0 * I
        s = s - I * dt / (3600.0 * p.Q_Ah)
        x1 = a * x1 + p.R1 * (1.0 - a) * I
    return {"t": np.arange(n) * dt, "I": np.asarray(courant, float), "soc": soc, "v1": v1, "v": v}


def mesurer(sim, sigma_v=0.010, sigma_i=0.20, biais_i=0.0, rng=None):
    """Ajoute des erreurs de capteurs : bruit blanc sur la tension et le courant,
    biais éventuel sur le courant (défaut classique d'un capteur à effet Hall)."""
    rng = np.random.default_rng() if rng is None else rng
    n = len(sim["t"])
    v_mes = sim["v"] + sigma_v * rng.standard_normal(n)
    i_mes = sim["I"] + biais_i + sigma_i * rng.standard_normal(n)
    return v_mes, i_mes
