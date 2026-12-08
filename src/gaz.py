"""
Modèle 2 : gaz de particules avec vitesses (mouvement balistique).

Par rapport au modèle brownien (particles.py), chaque particule porte en plus :
- vitesses : tableau NumPy (N, 2) de flottants, composantes vx et vy en µm/s ;
- masses   : tableau NumPy (N,) de flottants, en unités réduites u (voir config.py).

Entre deux chocs, une particule va en ligne droite à vitesse constante. Sur une paroi,
la composante normale de sa vitesse change de signe (réflexion spéculaire) : l'énergie
cinétique est conservée, la quantité de mouvement totale ne l'est pas.
Étape suivante (pas encore ici) : chocs élastiques entre particules, puis réaction A + B → C.
"""

import numpy as np

from config import A, B, C, M_A, M_B

MASSES_ESPECES = {A: M_A, B: M_B, C: M_A + M_B}  # masse de chaque espèce (u)


def init_masses(labels):
    """
    Donne à chaque particule la masse de son espèce.

    Paramètres
    ----------
    labels : ndarray (N,)
        Espèces (A, B ou C).

    Retour
    ------
    ndarray (N,)
        Masses (u) : M_A pour A, M_B pour B, M_A + M_B pour C.
    """
    masses = np.empty(len(labels))
    for espece, masse in MASSES_ESPECES.items():
        masses[labels == espece] = masse
    return masses


def init_velocities(masses, k_b_t, rng):
    """
    Tire les vitesses initiales selon la loi de Maxwell-Boltzmann à la température T.

    À l'équilibre thermique, chaque composante de la vitesse d'une particule de masse m suit
    une loi normale de moyenne 0 et d'écart-type sqrt(k_B·T / m) : les particules légères
    vont plus vite. En 2D, l'énergie cinétique moyenne par particule vaut alors k_B·T
    (½·k_B·T par degré de liberté, 2 degrés de liberté).

    Paramètres
    ----------
    masses : ndarray (N,)
        Masses des particules (u).
    k_b_t : float
        Énergie thermique k_B·T (u·µm²/s²).
    rng : numpy.random.Generator
        Générateur aléatoire.

    Retour
    ------
    ndarray (N, 2)
        Vitesses (µm/s).
    """
    ecart_type = np.sqrt(k_b_t / masses)  # (N,), en µm/s
    # ecart_type[:, None] a la forme (N, 1) : même écart-type pour vx et vy d'une particule
    return ecart_type[:, None] * rng.standard_normal((len(masses), 2))


def reflect_walls(positions, vitesses, L):
    """
    Parois réfléchissantes pour le gaz : replie les positions dans la boîte et inverse
    la composante de vitesse normale à chaque paroi touchée.

    Les positions sont repliées comme dans particles.reflect : modulo 2L, puis x -> 2L - x
    sur ]L, 2L[. Pour la vitesse, il faut savoir combien de fois la particule a rebondi
    pendant le pas : k = floor(x / L) (k = 1 si L < x < 2L, k = -1 si x < 0, k = 0 si elle
    n'est pas sortie). Chaque rebond change le signe de la composante : on l'inverse si
    k est impair. Le calcul est fait séparément pour x (avec Lx) et pour y (avec Ly).

    Paramètres
    ----------
    positions : ndarray (N, 2)
        Positions (µm), éventuellement hors de la boîte.
    vitesses : ndarray (N, 2)
        Vitesses (µm/s) avant les rebonds.
    L : float ou array-like (2,)
        Côté de la boîte carrée (µm), ou dimensions (Lx, Ly) d'une boîte rectangulaire (µm).

    Retour
    ------
    positions : ndarray (N, 2)
        Positions (µm), toutes dans la boîte.
    vitesses : ndarray (N, 2)
        Vitesses (µm/s) après les rebonds.
    """
    L = np.asarray(L)
    n_rebonds = np.floor(positions / L).astype(int)  # (N, 2) : nombre de parois franchies par axe
    signe = np.where(n_rebonds % 2 == 1, -1.0, 1.0)  # en NumPy, -1 % 2 vaut 1 : x < 0 compte bien
    positions = np.mod(positions, 2 * L)
    positions = np.where(positions > L, 2 * L - positions, positions)
    return positions, vitesses * signe


def step_gaz(positions, vitesses, dt, L):
    """
    Effectue un pas de temps de mouvement balistique, puis applique les parois.

    Schéma d'Euler : x(t + dt) = x(t) + v·dt. Il est exact ici puisque la vitesse est
    constante entre deux chocs (aucune force à distance). Pas de tirage aléatoire :
    tout l'aléa du modèle gaz vient des conditions initiales.

    Paramètres
    ----------
    positions : ndarray (N, 2)
        Positions actuelles (µm).
    vitesses : ndarray (N, 2)
        Vitesses actuelles (µm/s).
    dt : float
        Pas de temps (s).
    L : float ou array-like (2,)
        Côté de la boîte carrée (µm), ou dimensions (Lx, Ly) d'une boîte rectangulaire (µm).

    Retour
    ------
    positions : ndarray (N, 2)
        Positions après le pas (µm), dans la boîte.
    vitesses : ndarray (N, 2)
        Vitesses après le pas (µm/s), inversées sur les parois touchées.
    """
    return reflect_walls(positions + vitesses * dt, vitesses, L)


def kinetic_energy(masses, vitesses):
    """
    Énergie cinétique totale ½·Σ m·|v|².

    Paramètres
    ----------
    masses : ndarray (N,)
        Masses (u).
    vitesses : ndarray (N, 2)
        Vitesses (µm/s).

    Retour
    ------
    float
        Énergie cinétique totale (u·µm²/s²).
    """
    return 0.5 * np.sum(masses * np.sum(vitesses ** 2, axis=1))


def momentum(masses, vitesses):
    """
    Quantité de mouvement totale Σ m·v.

    Paramètres
    ----------
    masses : ndarray (N,)
        Masses (u).
    vitesses : ndarray (N, 2)
        Vitesses (µm/s).

    Retour
    ------
    ndarray (2,)
        Composantes (px, py) (u·µm/s).
    """
    return np.sum(masses[:, None] * vitesses, axis=0)


def temperature(masses, vitesses):
    """
    Température cinétique mesurée, exprimée par k_B·T = (énergie cinétique) / N en 2D.

    Paramètres
    ----------
    masses : ndarray (N,)
        Masses (u).
    vitesses : ndarray (N, 2)
        Vitesses (µm/s).

    Retour
    ------
    float
        k_B·T mesuré (u·µm²/s²).
    """
    return kinetic_energy(masses, vitesses) / len(masses)


if __name__ == "__main__":
    from config import SEED, L as L_BOITE, N_A, N_B, K_B_T, DT_GAZ
    from particles import init_particles

    rng = np.random.default_rng(SEED)

    # Test 1 — masses : A -> M_A, B -> M_B, C -> M_A + M_B
    masses_test = init_masses(np.array([A, B, C]))
    print(f"Test 1 — masses de A, B, C : {masses_test.tolist()} u")
    assert np.allclose(masses_test, [M_A, M_B, M_A + M_B])

    # Test 2 — Maxwell-Boltzmann sur 10 000 particules : k_B·T mesuré ≈ K_B_T et
    # vitesse moyenne ≈ sqrt(π·k_B·T / (2m)) (moyenne de la loi de Rayleigh, cas 2D).
    # Erreur statistique relative attendue sur k_B·T ≈ 1 / sqrt(N) = 1 %.
    positions, labels = init_particles(5000, 5000, L_BOITE, rng)
    masses = init_masses(labels)
    vitesses = init_velocities(masses, K_B_T, rng)
    kt_mesure = temperature(masses, vitesses)
    v_moy = np.mean(np.linalg.norm(vitesses, axis=1))
    v_moy_theorie = np.sqrt(np.pi * K_B_T / (2 * M_A))  # M_A = M_B : une seule masse
    print(f"Test 2 — 10 000 particules : k_B·T mesuré = {kt_mesure:.2f} (attendu {K_B_T:g}, "
          f"écart {abs(kt_mesure / K_B_T - 1):.2%}) ; vitesse moyenne = {v_moy:.2f} µm/s "
          f"(attendu {v_moy_theorie:.2f}, écart {abs(v_moy / v_moy_theorie - 1):.2%})")
    assert abs(kt_mesure / K_B_T - 1) < 0.03
    assert abs(v_moy / v_moy_theorie - 1) < 0.03

    # Test 3 — parois, cas calculés à la main, boîte 200 x 50 µm, v = (+10, -5) µm/s :
    #   (210, -3) : sort à droite et en bas -> position (190, 3), vitesse (-10, +5)
    #   (5, 60)   : sort en haut seulement   -> position (5, 40),  vitesse (+10, +5)
    #   (5, 20)   : reste dans la boîte      -> inchangée
    #   (450, 20) : 2 rebonds en x (> 2Lx)   -> position (50, 20), vx inchangé (nombre pair)
    boite = (200.0, 50.0)
    pos = np.array([[210.0, -3.0], [5.0, 60.0], [5.0, 20.0], [450.0, 20.0]])
    vit = np.tile([10.0, -5.0], (4, 1))
    pos, vit = reflect_walls(pos, vit, boite)
    print(f"Test 3 — positions {pos.tolist()}, vitesses {vit.tolist()}")
    assert np.allclose(pos, [[190.0, 3.0], [5.0, 40.0], [5.0, 20.0], [50.0, 20.0]])
    assert np.allclose(vit, [[-10.0, 5.0], [10.0, 5.0], [10.0, -5.0], [10.0, -5.0]])

    # Test 4 — 5000 pas balistiques (50 s, chaque particule traverse la boîte ≈ 6 fois) :
    # aucune particule hors de la boîte, énergie cinétique conservée (seuls des changements
    # de signe : écart attendu nul, aux erreurs d'arrondi près), quantité de mouvement non conservée.
    positions, labels = init_particles(N_A, N_B, L_BOITE, rng)
    masses = init_masses(labels)
    vitesses = init_velocities(masses, K_B_T, rng)
    e0, p0 = kinetic_energy(masses, vitesses), momentum(masses, vitesses)
    for _ in range(5000):
        positions, vitesses = step_gaz(positions, vitesses, DT_GAZ, L_BOITE)
    e1, p1 = kinetic_energy(masses, vitesses), momentum(masses, vitesses)
    n_hors = np.sum((positions < 0) | (positions > L_BOITE))
    print(f"Test 4 — 5000 pas de {DT_GAZ} s, {N_A + N_B} particules : {n_hors} coordonnée(s) hors "
          f"de la boîte ; énergie {e0:.6g} -> {e1:.6g} (écart relatif {abs(e1 / e0 - 1):.1e}) ; "
          f"quantité de mouvement ({p0[0]:.1f}, {p0[1]:.1f}) -> ({p1[0]:.1f}, {p1[1]:.1f}) u·µm/s")
    assert n_hors == 0
    assert abs(e1 / e0 - 1) < 1e-12

    print("Tous les tests passent.")
