"""
Modèle 2 : gaz de particules avec vitesses (mouvement balistique).

Par rapport au modèle brownien (particles.py), chaque particule porte en plus :
- vitesses : tableau NumPy (N, 2) de flottants, composantes vx et vy en µm/s ;
- masses   : tableau NumPy (N,) de flottants, en unités réduites u (voir config.py).

Entre deux chocs, une particule va en ligne droite à vitesse constante. Sur une paroi,
la composante normale de sa vitesse change de signe (réflexion spéculaire) : l'énergie
cinétique est conservée, la quantité de mouvement totale ne l'est pas.
Les particules sont des disques de rayon a : deux particules dont les centres sont à distance
< 2a se choquent élastiquement (quantité de mouvement et énergie cinétique conservées).
Les parois agissent sur le centre des particules : le centre reste dans [0, Lx] x [0, Ly].
Réaction A + B → C : une paire A-B à distance < r_action fusionne (choc totalement inélastique,
quantité de mouvement conservée, énergie cinétique non conservée). Toutes les particules,
C compris, ont le même rayon a.
"""

import numpy as np

from config import A, B, C, M_A, M_B
from particles import init_particles
from reactions import detect_collisions, react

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


def init_gaz(n_a, n_b, L, k_b_t, rng, mode="uniforme"):
    """
    État initial complet du modèle gaz : positions et espèces comme dans le modèle brownien
    (particles.init_particles, réactifs mélangés ou séparés), puis masses et vitesses de
    Maxwell-Boltzmann à la température T.

    Paramètres
    ----------
    n_a, n_b : int
        Nombres initiaux de particules A et B.
    L : float ou array-like (2,)
        Côté de la boîte carrée (µm), ou dimensions (Lx, Ly) d'une boîte rectangulaire (µm).
    k_b_t : float
        Énergie thermique k_B·T (u·µm²/s²).
    rng : numpy.random.Generator
        Générateur aléatoire.
    mode : str
        "uniforme" (A et B mélangés dans toute la boîte) ou "separe" (A dans la moitié
        gauche, B dans la moitié droite), voir particles.init_particles.

    Retour
    ------
    positions : ndarray (N, 2), en µm
    vitesses : ndarray (N, 2), en µm/s
    masses : ndarray (N,), en u
    labels : ndarray (N,), codes des espèces
    """
    positions, labels = init_particles(n_a, n_b, L, rng, mode=mode)
    masses = init_masses(labels)
    vitesses = init_velocities(masses, k_b_t, rng)
    return positions, vitesses, masses, labels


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


def detect_contacts(positions, rayon):
    """
    Renvoie les paires de particules qui se touchent : distance entre centres < 2·rayon.

    On réutilise la grille de cellules de reactions.detect_collisions en cherchant les
    paires entre le nuage et lui-même. Elle renvoie alors chaque paire deux fois ([i, j] et
    [j, i]) ainsi que les paires [i, i] (distance nulle) : on ne garde que les paires i < j.

    Paramètres
    ----------
    positions : ndarray (N, 2)
        Positions (µm).
    rayon : float
        Rayon des particules (µm).

    Retour
    ------
    ndarray (n_paires, 2) d'entiers
        Paires [i, j] avec i < j, triées par i puis par j.
    """
    paires = detect_collisions(positions, positions, 2 * rayon)
    return paires[paires[:, 0] < paires[:, 1]]


def collide(positions, vitesses, masses, paires, rayon):
    """
    Applique un choc élastique à chaque paire de particules en contact.

    Pour une paire (i, j), n est le vecteur unitaire qui va du centre de i au centre de j.
    Seules les composantes des vitesses selon n changent (les disques sont lisses : aucune
    force tangentielle). En notant u = (v_i - v_j)·n la vitesse de rapprochement :
        v_i' = v_i - 2·m_j / (m_i + m_j) · u · n
        v_j' = v_j + 2·m_i / (m_i + m_j) · u · n
    Ces formules conservent m_i·v_i + m_j·v_j et ½m_i|v_i|² + ½m_j|v_j|², et donnent
    (v_i' - v_j')·n = -u : les particules repartent avec la même vitesse relative normale,
    changée de signe. Le choc n'est appliqué que si u > 0 (les particules se rapprochent) :
    une paire qui s'éloigne déjà, après un choc au pas précédent, n'est pas « rechoquée ».

    Interpénétration : avec un pas de temps fixe, deux particules sont détectées alors
    qu'elles se recouvrent un peu (distance d < 2a). On les écarte le long de n jusqu'à
    d = 2a, chacune d'une part inversement proportionnelle à sa masse, ce qui laisse le
    centre de masse de la paire en place.

    Les paires sont traitées l'une après l'autre (boucle Python), avec les vitesses déjà
    mises à jour : si une particule touche deux voisines au même pas, les deux chocs
    s'enchaînent et chacun conserve exactement énergie et quantité de mouvement. Le nombre
    de paires en contact par pas est faible (quelques dizaines pour 1000 particules).

    Paramètres
    ----------
    positions : ndarray (N, 2)
        Positions (µm).
    vitesses : ndarray (N, 2)
        Vitesses (µm/s).
    masses : ndarray (N,)
        Masses (u).
    paires : ndarray (n_paires, 2) d'entiers
        Paires en contact, renvoyées par detect_contacts.
    rayon : float
        Rayon des particules (µm).

    Retour
    ------
    positions : ndarray (N, 2)
        Positions après écartement des paires qui se recouvraient (µm).
    vitesses : ndarray (N, 2)
        Vitesses après les chocs (µm/s).
    n_chocs : int
        Nombre de chocs effectivement appliqués (paires qui se rapprochaient).
    """
    positions = positions.copy()
    vitesses = vitesses.copy()
    n_chocs = 0
    for i, j in paires:
        ecart = positions[j] - positions[i]      # de i vers j (µm)
        distance = np.sqrt(ecart @ ecart)        # (µm)
        if distance == 0:
            continue  # centres confondus (cas exceptionnel) : direction du choc non définie
        n = ecart / distance                     # vecteur unitaire de i vers j
        m_i, m_j = masses[i], masses[j]
        u = (vitesses[i] - vitesses[j]) @ n      # vitesse de rapprochement (µm/s)
        if u > 0:
            vitesses[i] -= 2 * m_j / (m_i + m_j) * u * n
            vitesses[j] += 2 * m_i / (m_i + m_j) * u * n
            n_chocs += 1
        recouvrement = 2 * rayon - distance      # (µm), positif si les disques se chevauchent
        if recouvrement > 0:
            positions[i] -= m_j / (m_i + m_j) * recouvrement * n
            positions[j] += m_i / (m_i + m_j) * recouvrement * n
    return positions, vitesses, n_chocs


def step_gaz_chocs(positions, vitesses, masses, dt, L, rayon):
    """
    Un pas de temps du gaz avec chocs : mouvement balistique et parois, puis chocs
    élastiques entre particules en contact, puis de nouveau les parois (l'écartement
    d'une paire collée à une paroi peut pousser un centre légèrement dehors : il est
    alors traité comme un rebond sur la paroi).

    Paramètres
    ----------
    positions : ndarray (N, 2)
        Positions (µm).
    vitesses : ndarray (N, 2)
        Vitesses (µm/s).
    masses : ndarray (N,)
        Masses (u).
    dt : float
        Pas de temps (s).
    L : float ou array-like (2,)
        Côté de la boîte carrée (µm), ou dimensions (Lx, Ly) d'une boîte rectangulaire (µm).
    rayon : float
        Rayon des particules (µm).

    Retour
    ------
    positions : ndarray (N, 2)
        Positions après le pas (µm), dans la boîte.
    vitesses : ndarray (N, 2)
        Vitesses après le pas (µm/s).
    n_chocs : int
        Nombre de chocs entre particules pendant le pas.
    """
    positions, vitesses = step_gaz(positions, vitesses, dt, L)
    paires = detect_contacts(positions, rayon)
    positions, vitesses, n_chocs = collide(positions, vitesses, masses, paires, rayon)
    positions, vitesses = reflect_walls(positions, vitesses, L)
    return positions, vitesses, n_chocs


def reaction_step_gaz(positions, vitesses, masses, labels, r_action, p, rng):
    """
    Réaction A + B → C dans le modèle gaz : fusion des paires A-B à distance < r_action.

    La détection et le tirage (probabilité p, au plus une réaction par particule) sont ceux
    du modèle brownien (reactions.detect_collisions et reactions.react). Pour chaque paire
    qui réagit, la particule C qui remplace A et B a :
        masse    m_C = m_A + m_B
        vitesse  v_C = (m_A·v_A + m_B·v_B) / m_C        (quantité de mouvement conservée)
        position x_C = (m_A·x_A + m_B·x_B) / m_C        (barycentre, donc dans la boîte)
    Énergie cinétique perdue par la paire (chaleur de la réaction, non suivie) :
        ½·m_A|v_A|² + ½·m_B|v_B|² - ½·m_C|v_C|² = ½·μ·|v_A - v_B|²,  μ = m_A·m_B / m_C.
    Comme dans reactions.reaction_step, la case de A devient C et celle de B est supprimée.

    Remarque : le cahier des charges écrit « distance <= R_action », detect_collisions teste
    « < r_c ». Pour des positions réelles, l'égalité exacte n'arrive jamais : c'est la même règle.

    Paramètres
    ----------
    positions : ndarray (N, 2)
        Positions (µm).
    vitesses : ndarray (N, 2)
        Vitesses (µm/s).
    masses : ndarray (N,)
        Masses (u).
    labels : ndarray (N,)
        Espèces (A, B ou C).
    r_action : float
        Rayon d'action (µm).
    p : float
        Probabilité de réaction par pas d'une paire A-B à distance < r_action (1 : toujours).
    rng : numpy.random.Generator
        Générateur aléatoire (utilisé même avec p = 1, pour l'ordre de traitement des paires).

    Retour
    ------
    positions, vitesses, masses, labels : état après la réaction (N - n_reactions lignes).
    n_reactions : int
        Nombre de réactions.
    energie_dissipee : float
        Énergie cinétique perdue par l'ensemble des réactions (u·µm²/s²).
    """
    indices_A = np.flatnonzero(labels == A)  # indices globaux des particules A
    indices_B = np.flatnonzero(labels == B)
    paires = detect_collisions(positions[indices_A], positions[indices_B], r_action)
    reactions = react(paires, p, rng)
    if len(reactions) == 0:
        return positions, vitesses, masses, labels, 0, 0.0

    ga = indices_A[reactions[:, 0]]  # indices globaux des A qui réagissent
    gb = indices_B[reactions[:, 1]]  # et des B associés
    m_a, m_b = masses[ga][:, None], masses[gb][:, None]  # (n_reactions, 1) : pour multiplier des (n, 2)
    m_c = m_a + m_b
    v_c = (m_a * vitesses[ga] + m_b * vitesses[gb]) / m_c
    x_c = (m_a * positions[ga] + m_b * positions[gb]) / m_c
    energie_avant = kinetic_energy(masses[ga], vitesses[ga]) + kinetic_energy(masses[gb], vitesses[gb])
    energie_dissipee = energie_avant - kinetic_energy(m_c[:, 0], v_c)

    positions, vitesses, masses, labels = positions.copy(), vitesses.copy(), masses.copy(), labels.copy()
    positions[ga], vitesses[ga], masses[ga], labels[ga] = x_c, v_c, m_c[:, 0], C
    garder = np.ones(len(labels), dtype=bool)
    garder[gb] = False
    return (positions[garder], vitesses[garder], masses[garder], labels[garder],
            len(reactions), energie_dissipee)


def step_gaz_reaction(positions, vitesses, masses, labels, dt, L, rayon, r_action, p, rng):
    """
    Un pas de temps complet du modèle gaz : réaction A + B → C sur l'état courant, puis
    mouvement balistique, chocs élastiques et parois (step_gaz_chocs).

    Paramètres
    ----------
    positions, vitesses, masses, labels : état courant (µm, µm/s, u, codes d'espèces).
    dt : float
        Pas de temps (s).
    L : float ou array-like (2,)
        Côté de la boîte carrée (µm), ou dimensions (Lx, Ly) d'une boîte rectangulaire (µm).
    rayon : float
        Rayon des particules (µm).
    r_action : float
        Rayon d'action de la réaction (µm), au moins 2·rayon.
    p : float
        Probabilité de réaction par pas d'une paire A-B à distance < r_action.
    rng : numpy.random.Generator
        Générateur aléatoire.

    Retour
    ------
    positions, vitesses, masses, labels : état après le pas.
    n_reactions : int
        Nombre de réactions pendant le pas.
    energie_dissipee : float
        Énergie cinétique perdue par les réactions pendant le pas (u·µm²/s²).
    """
    if r_action < 2 * rayon:
        raise ValueError(f"r_action = {r_action} µm < 2·rayon = {2 * rayon} µm : "
                         "A et B rebondiraient l'un sur l'autre sans jamais réagir.")
    positions, vitesses, masses, labels, n_reactions, energie_dissipee = reaction_step_gaz(
        positions, vitesses, masses, labels, r_action, p, rng)
    positions, vitesses, _ = step_gaz_chocs(positions, vitesses, masses, dt, L, rayon)
    return positions, vitesses, masses, labels, n_reactions, energie_dissipee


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

    # ---------------- Chocs élastiques entre particules ----------------
    from config import RAYON_PARTICULE
    import time

    def un_choc(pos, vit, mas):
        """Applique collide à 2 particules (rayon 0.5 µm) et renvoie positions et vitesses."""
        pos, vit, mas = np.array(pos, float), np.array(vit, float), np.array(mas, float)
        return collide(pos, vit, mas, detect_contacts(pos, 0.5), 0.5)

    # Test 5 — choc frontal, masses égales : les vitesses s'échangent
    #   i en (0, 0) à (+10, 0) µm/s, j en (0.9, 0) à (-10, 0) µm/s -> i : (-10, 0), j : (+10, 0)
    #   recouvrement 1 - 0.9 = 0.1 µm, partagé moitié-moitié -> positions (-0.05, 0) et (0.95, 0)
    pos, vit, n = un_choc([[0, 0], [0.9, 0]], [[10, 0], [-10, 0]], [1, 1])
    print(f"Test 5 — choc frontal, masses égales : vitesses {vit.tolist()}, positions {pos.tolist()}")
    assert n == 1 and np.allclose(vit, [[-10, 0], [10, 0]]) and np.allclose(pos, [[-0.05, 0], [0.95, 0]])

    # Test 6 — choc frontal, m_i = 1, m_j = 2, j immobile. Formule 1D classique :
    #   v_i' = (m_i - m_j)/(m_i + m_j)·v_i = -10/3 ;  v_j' = 2·m_i/(m_i + m_j)·v_i = 20/3
    pos, vit, _ = un_choc([[0, 0], [0.9, 0]], [[10, 0], [0, 0]], [1, 2])
    print(f"Test 6 — choc frontal, masses 1 et 2 : vitesses {np.round(vit, 4).tolist()} "
          f"(attendu [[-3.3333, 0], [6.6667, 0]])")
    assert np.allclose(vit, [[-10 / 3, 0], [20 / 3, 0]])

    # Test 7 — choc oblique, masses 1 et 3 : n = (0.6, 0.8). On vérifie la conservation de
    # p et de E, et que les composantes tangentielles (selon (-0.8, 0.6)) sont inchangées.
    mas = np.array([1.0, 3.0])
    pos0, vit0 = np.array([[0, 0], [0.54, 0.72]]), np.array([[7.0, 2.0], [-1.0, -4.0]])
    pos, vit, n = un_choc(pos0, vit0, mas)
    t_vec = np.array([-0.8, 0.6])
    print(f"Test 7 — choc oblique : écart de quantité de mouvement "
          f"{np.abs(momentum(mas, vit) - momentum(mas, vit0)).max():.1e} u·µm/s, écart d'énergie "
          f"{abs(kinetic_energy(mas, vit) - kinetic_energy(mas, vit0)):.1e} u·µm²/s²")
    assert n == 1
    assert np.allclose(momentum(mas, vit), momentum(mas, vit0))
    assert np.isclose(kinetic_energy(mas, vit), kinetic_energy(mas, vit0))
    assert np.allclose(vit @ t_vec, vit0 @ t_vec)

    # Test 8 — paire qui se recouvre mais s'éloigne déjà : vitesses inchangées, disques écartés à 2a
    pos, vit, n = un_choc([[0, 0], [0.9, 0]], [[-10, 0], [10, 0]], [1, 1])
    print(f"Test 8 — paire qui s'éloigne : {n} choc, distance après écartement "
          f"{np.linalg.norm(pos[1] - pos[0]):.3f} µm")
    assert n == 0 and np.allclose(vit, [[-10, 0], [10, 0]])
    assert np.isclose(np.linalg.norm(pos[1] - pos[0]), 1.0)

    # Test 9 — thermalisation, 1000 particules, masses m_A = 1 et m_B = 2 (choisies pour le test).
    # Départ hors équilibre : toutes les particules ont la même norme de vitesse (12.5 µm/s),
    # dans une direction aléatoire. Donc E_c(B) = 2·E_c(A) et <v⁴>/<v²>² = 1.
    # Les chocs doivent amener le gaz à l'équilibre de Maxwell-Boltzmann :
    #   - équipartition : énergie cinétique moyenne identique pour A et B (rapport -> 1) ;
    #   - en 2D, v² suit une loi exponentielle, donc <v⁴>/<v²>² -> 2.
    # L'énergie totale doit rester constante (chocs et parois élastiques).
    positions, labels = init_particles(N_A, N_B, L_BOITE, rng)
    masses = np.where(labels == A, 1.0, 2.0)
    angles = rng.uniform(0, 2 * np.pi, len(labels))
    vitesses = 12.5 * np.column_stack((np.cos(angles), np.sin(angles)))
    e0 = kinetic_energy(masses, vitesses)

    def mesures(vit):
        """Rapport des énergies cinétiques moyennes A/B et rapport <v⁴>/<v²>² des A."""
        e_a = np.mean(0.5 * masses[labels == A] * np.sum(vit[labels == A] ** 2, axis=1))
        e_b = np.mean(0.5 * masses[labels == B] * np.sum(vit[labels == B] ** 2, axis=1))
        v2 = np.sum(vit[labels == A] ** 2, axis=1)
        return e_a / e_b, np.mean(v2 ** 2) / np.mean(v2) ** 2

    print(f"Test 9 — départ : E_c(A)/E_c(B) = {mesures(vitesses)[0]:.2f}, "
          f"<v⁴>/<v²>² (A) = {mesures(vitesses)[1]:.2f}")
    debut = time.perf_counter()
    releves = []  # mesures sur la 2e moitié, moyennées pour réduire le bruit statistique
    for pas in range(5000):
        positions, vitesses, _ = step_gaz_chocs(positions, vitesses, masses, DT_GAZ, L_BOITE,
                                                RAYON_PARTICULE)
        if pas >= 2500 and pas % 100 == 0:
            releves.append(mesures(vitesses))
    duree = time.perf_counter() - debut
    rapport_e, rapport_v4 = np.mean(releves, axis=0)
    e1 = kinetic_energy(masses, vitesses)
    distances = np.linalg.norm(positions[:, None] - positions[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    n_hors = np.sum((positions < 0) | (positions > L_BOITE))
    print(f"         après 5000 pas ({duree:.1f} s de calcul) : E_c(A)/E_c(B) = {rapport_e:.3f} "
          f"(attendu 1), <v⁴>/<v²>² (A) = {rapport_v4:.3f} (attendu 2)")
    print(f"         énergie {e0:.6g} -> {e1:.6g} (écart relatif {abs(e1 / e0 - 1):.1e}) ; "
          f"{n_hors} coordonnée(s) hors de la boîte ; distance minimale entre centres "
          f"{distances.min():.3f} µm (contact à {2 * RAYON_PARTICULE} µm)")
    assert abs(e1 / e0 - 1) < 1e-10 and n_hors == 0
    assert abs(rapport_e - 1) < 0.1 and abs(rapport_v4 - 2) < 0.2

    # Test 10 — fréquence des chocs, gaz à l'équilibre (masses de config.py, M_A = M_B = m).
    # Théorie cinétique d'un gaz dilué de disques en 2D : une particule balaie par unité de temps
    # une bande de largeur 2·(2a) à la vitesse relative moyenne <v_rel> = sqrt(π·k_B·T / m)
    # (masse réduite m/2). Nombre de chocs par seconde dans tout le gaz :
    #   Z = ½ · N · n · 4a · <v_rel>   (½ : chaque choc concerne deux particules), n = N / L².
    # Correction attendue vers le haut à densité non nulle (volume exclu), de l'ordre de 10 %.
    positions, labels = init_particles(N_A, N_B, L_BOITE, rng)
    masses = init_masses(labels)
    vitesses = init_velocities(masses, K_B_T, rng)
    n_total = 0
    for pas in range(3000):
        positions, vitesses, n_chocs = step_gaz_chocs(positions, vitesses, masses, DT_GAZ, L_BOITE,
                                                      RAYON_PARTICULE)
        if pas >= 1000:  # on laisse passer les recouvrements de la position initiale
            n_total += n_chocs
    n_part = N_A + N_B
    z_mesure = n_total / (2000 * DT_GAZ)  # chocs par seconde
    z_theorie = 0.5 * n_part * (n_part / L_BOITE ** 2) * 4 * RAYON_PARTICULE * np.sqrt(np.pi * K_B_T / M_A)
    print(f"Test 10 — fréquence des chocs : {z_mesure:.0f} /s mesurés, {z_theorie:.0f} /s pour un gaz "
          f"dilué (rapport {z_mesure / z_theorie:.2f})")
    assert 0.9 < z_mesure / z_theorie < 1.3

    # ---------------- Réaction A + B → C ----------------
    # Test 11 — cas calculé à la main, r_action = 2 µm, p = 1 :
    #   A (m = 1) en (0, 0) à (10, 0) µm/s ; B (m = 2) en (1.5, 0) à (-2, 3) µm/s ; un C isolé en (50, 50)
    #   -> C (m = 3) en x = (0 + 2·1.5) / 3 = (1, 0), v = ((10, 0) + 2·(-2, 3)) / 3 = (2, 2)
    #   énergie : avant ½·1·100 + ½·2·13 = 63, après ½·3·8 = 12 -> 51 perdus
    #             = ½·μ·|v_A - v_B|² = ½·(2/3)·(12² + 3²) = 51
    pos = np.array([[0.0, 0.0], [1.5, 0.0], [50.0, 50.0]])
    vit = np.array([[10.0, 0.0], [-2.0, 3.0], [1.0, 1.0]])
    mas = np.array([1.0, 2.0, 2.0])
    lab = np.array([A, B, C])
    pos, vit, mas, lab, n, e_diss = reaction_step_gaz(pos, vit, mas, lab, 2.0, 1.0, rng)
    print(f"Test 11 — réaction à la main : {n} réaction, labels {lab.tolist()}, masses {mas.tolist()}, "
          f"positions {pos.tolist()}, vitesses {vit.tolist()}, énergie perdue {e_diss:g} (attendu 51)")
    assert n == 1 and lab.tolist() == [C, C] and np.allclose(mas, [3, 2])
    assert np.allclose(pos, [[1, 0], [50, 50]]) and np.allclose(vit, [[2, 2], [1, 1]])
    assert np.isclose(e_diss, 51)

    # Test 12 — un A à distance < r_action de deux B : une seule réaction, l'autre B reste
    pos = np.array([[0.0, 0.0], [1.5, 0.0], [-1.5, 0.0]])
    lab = np.array([A, B, B])
    _, _, mas, lab, n, _ = reaction_step_gaz(pos, np.zeros((3, 2)), init_masses(lab), lab, 2.0, 1.0, rng)
    print(f"Test 12 — un A entre deux B : {n} réaction, labels restants {lab.tolist()}")
    assert n == 1 and sorted(lab.tolist()) == [B, C]

    # Test 13 — refus d'un rayon d'action plus petit que le contact 2a
    try:
        step_gaz_reaction(pos, np.zeros((3, 2)), init_masses(lab), lab, DT_GAZ, L_BOITE, 0.5, 0.8, 1.0, rng)
        raise AssertionError("r_action < 2a aurait dû être refusé")
    except ValueError as erreur:
        print(f"Test 13 — r_action = 0.8 µm < 2a = 1 µm refusé : {erreur}")

    print("Tous les tests passent.")
