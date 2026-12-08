"""
Point d'entrée de la simulation SPARC : boucle temporelle.

Lancement depuis la racine du dépôt :
    python src/run_simulation.py                 # simulation de référence et vérifications (~8 s)
    python src/run_simulation.py --convergence   # étude de convergence en dt et en N (issue #9)
    python src/run_simulation.py --diffusion     # écart à l'action de masse en fonction de D
    python src/run_simulation.py --couche2       # réactifs séparés : profils de concentration (issue #11)
    python src/run_simulation.py --gaz           # modèle 2 (gaz avec chocs élastiques) : réaction, C(t)
    python src/run_simulation.py --gaz separe    # modèle 2, réactifs séparés vs mélangés, profils
    python src/run_simulation.py --comparaison   # modèle brownien vs modèle gaz (quelques minutes)
    python src/run_simulation.py --animation separe [--pas 25000] [--video fichier.mp4]
                                                 # animation en direct (ou enregistrée en vidéo)
    python src/run_simulation.py --animation uniforme --modele les-deux [--p 1]
                                                 # brownien et gaz côte à côte, en direct
                                                 # (--modele brownien | gaz | les-deux)
"""

import argparse
import time

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

from analysis import (plot_snapshot, plot_populations, plot_convergence_dt, plot_convergence_n, plot_diffusion,
                      count_species, relative_gaps, save_populations, load_populations, save_table,
                      compute_density_profile, plot_density_profiles, plot_c_comparison, plot_msd,
                      fit_rate_constant, plot_growth_exponent)
from config import (SEED, L, L_SEPARE, N_A, N_B, N_A_SEPARE, N_B_SEPARE, N_STEPS_SEPARE, PAS_PROFIL, N_BINS, D, DT, N_STEPS, R_C, P, A, B, C, NOMS_ESPECES,
                    COULEURS_ESPECES, PAS_PAR_IMAGE,
                    FACTEURS_DT, N_RUNS_DT, N_TOTAUX, N_RUNS_N, VALEURS_D, N_TOTAL_D, N_RUNS_D,
                    FACTEURS_P, VALEURS_D_P, K_B_T, M_A, M_B, DT_GAZ, RAYON_PARTICULE, P_GAZ, N_STEPS_GAZ,
                    N_STEPS_GAZ_SEPARE, N_MSD, DUREE_MSD, P_COMPARAISON, N_RUNS_COMPARAISON,
                    L_LONG, N_A_LONG, N_B_LONG, N_STEPS_LONG, N_RUNS_LONG, FENETRES_ALPHA)
from gaz import init_gaz, init_masses, init_velocities, step_gaz_chocs, step_gaz_reaction, kinetic_energy
from particles import init_particles, step
from reactions import reaction_step
from scipy.integrate import solve_ivp
from theory import rate_constant, border_factor, solve_mass_action, collision_rate_constant, rate_constant_gaz


def run_simulation(n_steps, positions, labels, D, dt, L, r_c, p, rng, save_every=None):
    """
    Fait évoluer le système pendant n_steps pas de temps.

    À chaque pas : déplacement brownien de toutes les particules (avec parois
    réfléchissantes), puis réaction A + B → C pour les paires en collision.

    Paramètres
    ----------
    n_steps : int
        Nombre de pas de temps.
    positions : ndarray (N, 2)
        Positions initiales (µm).
    labels : ndarray (N,)
        Espèces initiales (A, B ou C).
    D : float
        Coefficient de diffusion (µm²/s).
    dt : float
        Pas de temps (s).
    L : float
        Côté de la boîte carrée (µm).
    r_c : float
        Rayon de réaction (µm).
    p : float
        Probabilité de réaction d'une paire en collision par pas de temps (p = 0 : diffusion seule).
    rng : numpy.random.Generator
        Générateur aléatoire.
    save_every : int ou None
        Si renseigné, l'état est enregistré tous les save_every pas (ainsi qu'à l'instant initial).

    Retour
    ------
    positions, labels : état final.
    comptages : ndarray (n_steps + 1, 3) d'entiers
        Nombres de particules [N_A, N_B, N_C] à chaque pas, de l'instant initial (ligne 0)
        au dernier pas (ligne n_steps). L'instant du pas n est n·dt.
    historique : list de tuples (n, positions, labels)
        États enregistrés, n étant le numéro du pas (liste vide si save_every est None).
        Le nombre de particules diminue au fil des réactions, d'où une copie par instant.
    """
    comptages = np.zeros((n_steps + 1, 3), dtype=int)
    comptages[0] = count_species(labels)
    historique = [(0, positions.copy(), labels.copy())] if save_every else []
    for n in range(1, n_steps + 1):
        positions = step(positions, D, dt, L, rng)
        if p > 0:
            positions, labels, _ = reaction_step(positions, labels, r_c, p, rng)
        comptages[n] = count_species(labels)
        if save_every and n % save_every == 0:
            historique.append((n, positions.copy(), labels.copy()))
    return positions, labels, comptages, historique


def run_replicas(n_a, n_b, L, D, dt, n_steps, r_c, p, n_runs, rng):
    """
    Lance n_runs simulations indépendantes (nouvelles positions initiales à chaque fois).

    Paramètres
    ----------
    n_a, n_b : int
        Nombres initiaux de particules A et B.
    L : float
        Côté de la boîte carrée (µm).
    D : float
        Coefficient de diffusion (µm²/s).
    dt : float
        Pas de temps (s).
    n_steps : int
        Nombre de pas de temps de chaque simulation.
    r_c : float
        Rayon de réaction (µm).
    p : float
        Probabilité de réaction d'une paire en collision par pas de temps.
    n_runs : int
        Nombre de simulations.
    rng : numpy.random.Generator
        Générateur aléatoire, partagé par toutes les simulations.

    Retour
    ------
    trajectoires : ndarray (n_runs, n_steps + 1)
        N_A à chaque pas, pour chaque simulation.
    duree : float
        Temps de calcul moyen d'une simulation (s, temps réel de la machine).
    """
    trajectoires = np.zeros((n_runs, n_steps + 1))
    debut = time.perf_counter()
    for r in range(n_runs):
        positions, labels = init_particles(n_a, n_b, L, rng)
        _, _, comptages, _ = run_simulation(n_steps, positions, labels, D, dt, L, r_c, p, rng)
        trajectoires[r] = comptages[:, A]
    return trajectoires, (time.perf_counter() - debut) / n_runs


def convergence_dt(rng):
    """
    Convergence en dt (issue #9) : simulations avec dt = DT / facteur, à p / dt constant.

    p est une probabilité par pas : en divisant dt par 2 sans toucher à p, on diviserait
    aussi k par 2 et on changerait la physique. On divise donc p par le même facteur,
    pour que k = p·π·r_c²/dt reste identique. La durée simulée (N_STEPS·DT) est la même
    pour tous les dt, et on compare N_A aux instants communs multiples de DT.

    Écrit resultats/convergence_dt.csv et figures/fig_convergence_dt.png.
    """
    t = np.arange(N_STEPS + 1) * DT  # instants communs (s)
    k = rate_constant(P, R_C, DT)
    c0 = np.array([N_A, N_B, 0]) / L ** 2
    n_theorie = solve_mass_action(c0, k, t)[:, A] * L ** 2
    n_bord = solve_mass_action(c0, k * border_factor(R_C, L), t)[:, A] * L ** 2
    biais_bord = (n_bord - n_theorie) / n_theorie

    print(f"Convergence en dt : N_A = N_B = {N_A}, L = {L:g} µm, k = {k:.4f} µm²/s, "
          f"{N_RUNS_DT} simulations par dt, biais de bord prédit à t = {t[-1]:g} s : {biais_bord[-1]:+.2%}")
    resultats = []
    for facteur in FACTEURS_DT:
        dt, p = DT / facteur, P / facteur
        trajectoires, duree = run_replicas(N_A, N_B, L, D, dt, N_STEPS * facteur, R_C, p, N_RUNS_DT, rng)
        ecarts = relative_gaps(trajectoires[:, ::facteur], n_theorie)  # un point sur `facteur` : instants de t
        resultats.append({"dt": dt, "p": p, "duree": duree, **ecarts})
        print(f"  dt = {dt:<7g} s, p = {p:<8g} : écart final = {ecarts['moyen'][-1]:+.2%} "
              f"± {ecarts['incertitude'][-1]:.2%}, écart quadratique moyen = {ecarts['rms']:.2%}, "
              f"{duree:.1f} s par simulation")

    params = {"N_A": N_A, "N_B": N_B, "L": f"{L:g} µm", "D": f"{D:g} µm²/s", "r_c": f"{R_C:g} µm",
              "k": f"{k:.3g} µm²/s", "simulations par dt": N_RUNS_DT, "SEED": SEED}
    tableau = [[r["dt"], r["p"], r["moyen"][-1], r["incertitude"][-1], biais_bord[-1], r["rms"],
                r["rms_incertitude"], r["duree"]] for r in resultats]
    chemin = save_table("convergence_dt", ["dt (s)", "p", "ecart final", "incertitude ecart final",
                                           "biais de bord predit", "ecart rms", "incertitude ecart rms",
                                           "duree par simulation (s)"], tableau, params)
    print(f"  Tableau enregistré : {chemin}")
    chemin = plot_convergence_dt(t, resultats, biais_bord, params, nom="fig_convergence_dt")
    print(f"  Figure enregistrée : {chemin}")


def convergence_n(rng):
    """
    Convergence en N (issue #9) : N = N_A + N_B variable, avec N_A = N_B.

    La concentration initiale est gardée égale à celle de la configuration de référence
    (N_A / L² = 0.05 µm⁻²) : la boîte est agrandie, L = sqrt(N_A / c0). Ainsi la
    loi d'action de masse prédit la même évolution des concentrations pour tous les N,
    et seul le nombre de particules change.

    Écrit resultats/convergence_N.csv et figures/fig_convergence_N.png.
    """
    t = np.arange(N_STEPS + 1) * DT  # instants (s)
    k = rate_constant(P, R_C, DT)
    c_initiale = N_A / L ** 2  # concentration initiale de A et de B (µm⁻²)

    print(f"Convergence en N : [A]₀ = [B]₀ = {c_initiale:g} µm⁻², dt = {DT:g} s, k = {k:.4f} µm²/s")
    resultats = []
    for n_total, n_runs in zip(N_TOTAUX, N_RUNS_N):
        if n_total % 2:
            raise ValueError(f"N_TOTAUX doit contenir des nombres pairs (N_A = N_B) : {n_total}")
        n_a = n_total // 2
        L_n = np.sqrt(n_a / c_initiale)  # côté de la boîte (µm)
        c0 = np.array([n_a, n_a, 0]) / L_n ** 2
        n_theorie = solve_mass_action(c0, k, t)[:, A] * L_n ** 2
        n_bord = solve_mass_action(c0, k * border_factor(R_C, L_n), t)[:, A] * L_n ** 2
        trajectoires, duree = run_replicas(n_a, n_a, L_n, D, DT, N_STEPS, R_C, P, n_runs, rng)
        ecarts = relative_gaps(trajectoires, n_theorie)
        resultats.append({"N": n_total, "L": L_n, "n_runs": n_runs, "duree": duree,
                          "rms": ecarts["rms"], "rms_incertitude": ecarts["rms_incertitude"],
                          "final": ecarts["moyen"][-1], "final_incertitude": ecarts["incertitude"][-1],
                          "biais_bord": n_bord[-1] / n_theorie[-1] - 1})
        print(f"  N = {n_total:<5d} (L = {L_n:5.1f} µm, {n_runs} simulations) : "
              f"écart quadratique moyen = {ecarts['rms']:.2%} ± {ecarts['rms_incertitude']:.2%}, "
              f"écart final = {ecarts['moyen'][-1]:+.2%} ± {ecarts['incertitude'][-1]:.2%} "
              f"(bord prédit : {resultats[-1]['biais_bord']:+.2%}), {duree:.1f} s par simulation")

    params = {"[A]₀ = [B]₀": f"{c_initiale:g} µm⁻²", "D": f"{D:g} µm²/s", "dt": f"{DT:g} s",
              "r_c": f"{R_C:g} µm", "p": P, "k": f"{k:.3g} µm²/s", "SEED": SEED}
    tableau = [[r["N"], r["L"], r["n_runs"], r["rms"], r["rms_incertitude"], r["final"],
                r["final_incertitude"], r["biais_bord"], r["duree"]] for r in resultats]
    chemin = save_table("convergence_N", ["N", "L (um)", "simulations", "ecart rms", "incertitude ecart rms",
                                          "ecart final", "incertitude ecart final", "biais de bord predit",
                                          "duree par simulation (s)"], tableau, params)
    print(f"  Tableau enregistré : {chemin}")
    chemin = plot_convergence_n(resultats, t[-1], params, nom="fig_convergence_N")
    print(f"  Figure enregistrée : {chemin}")


def convergence_study():
    """Étude de convergence complète (issue #9) : en dt puis en N. Durée : plusieurs minutes."""
    rng = np.random.default_rng(SEED)
    convergence_dt(rng)
    convergence_n(rng)


def diffusion_study():
    """
    Limitation par la diffusion : simulations à p, dt et k fixés, pour plusieurs valeurs de D.

    La loi d'action de masse ne fait pas intervenir D : elle prédit la même évolution pour
    tous les D. Mais k = p·π·r_c²/dt suppose une répartition uniforme des particules. Quand
    une paire A-B proche réagit, elle disparaît ; si la diffusion est lente, les voisins ne
    sont pas remplacés assez vite, il y a moins de paires en collision que prévu, et la
    réaction est plus lente que la théorie (N_A simulé au-dessus de N_A théorique).
    Cet écart doit donc diminuer quand D augmente. On compare N_A à la loi d'action de masse
    déjà corrigée du bord (k · border_factor), pour isoler l'effet de la diffusion.

    2e partie : variation de p à k·t_final constant (p = P·f pendant N_STEPS / f pas), pour
    D = 10 et 40 µm²/s. La théorie prédit alors le même N_A final pour tous les p. Si l'écart
    vient de la diffusion, il dépend de k/D, donc de p/D, et doit tendre vers 0 quand p → 0 ;
    un biais d'une autre origine resterait à une valeur fixe.

    Écrit resultats/diffusion.csv, figures/fig_diffusion.png et resultats/diffusion_p.csv.
    """
    rng = np.random.default_rng(SEED)
    t = np.arange(N_STEPS + 1) * DT  # instants (s)
    k = rate_constant(P, R_C, DT)
    c_initiale = N_A / L ** 2  # concentration de référence (µm⁻²)
    if N_TOTAL_D % 2:
        raise ValueError(f"N_TOTAL_D doit être pair (N_A = N_B) : {N_TOTAL_D}")
    n_a = N_TOTAL_D // 2
    L_d = np.sqrt(n_a / c_initiale)  # côté de la boîte (µm)
    c0 = np.array([n_a, n_a, 0]) / L_d ** 2
    n_bord = solve_mass_action(c0, k * border_factor(R_C, L_d), t)[:, A] * L_d ** 2

    print(f"Limitation par la diffusion : N = {N_TOTAL_D}, L = {L_d:.1f} µm, k = {k:.4f} µm²/s, "
          f"facteur de bord = {border_factor(R_C, L_d):.4f}, {N_RUNS_D} simulations par D")
    resultats = []
    for d in VALEURS_D:
        trajectoires, duree = run_replicas(n_a, n_a, L_d, d, DT, N_STEPS, R_C, P, N_RUNS_D, rng)
        ecarts = relative_gaps(trajectoires, n_bord)
        resultats.append({"D": d, "duree": duree, **ecarts})
        print(f"  D = {d:<5g} µm²/s : écart final = {ecarts['moyen'][-1]:+.2%} ± {ecarts['incertitude'][-1]:.2%}, "
              f"écart quadratique moyen = {ecarts['rms']:.2%} ± {ecarts['rms_incertitude']:.2%}, "
              f"{duree:.1f} s par simulation")

    params = {"N_A": n_a, "N_B": n_a, "L": f"{L_d:.0f} µm", "dt": f"{DT:g} s", "r_c": f"{R_C:g} µm",
              "p": P, "k": f"{k:.3g} µm²/s", "simulations par D": N_RUNS_D, "SEED": SEED}
    tableau = [[r["D"], r["moyen"][-1], r["incertitude"][-1], r["rms"], r["rms_incertitude"], r["duree"]]
               for r in resultats]
    chemin = save_table("diffusion", ["D (um2/s)", "ecart final", "incertitude ecart final", "ecart rms",
                                      "incertitude ecart rms", "duree par simulation (s)"], tableau, params)
    print(f"  Tableau enregistré : {chemin}")
    chemin = plot_diffusion(t, resultats, params, nom="fig_diffusion")
    print(f"  Figure enregistrée : {chemin}")

    # 2e partie : variation de p à k·t_final constant
    print(f"Variation de p à k·t_final constant : {N_RUNS_D} simulations par couple (D, p)")
    lignes = []
    for d in VALEURS_D_P:
        for facteur in FACTEURS_P:
            if (N_STEPS / facteur) % 1:
                raise ValueError(f"N_STEPS / facteur doit être entier : {N_STEPS} / {facteur}")
            n_steps, p = int(N_STEPS / facteur), P * facteur
            t_p = np.arange(n_steps + 1) * DT  # instants (s)
            k_p = rate_constant(p, R_C, DT)
            n_bord_p = solve_mass_action(c0, k_p * border_factor(R_C, L_d), t_p)[:, A] * L_d ** 2
            trajectoires, duree = run_replicas(n_a, n_a, L_d, d, DT, n_steps, R_C, p, N_RUNS_D, rng)
            ecarts = relative_gaps(trajectoires, n_bord_p)
            lignes.append([d, p, t_p[-1], p / d, ecarts["moyen"][-1], ecarts["incertitude"][-1], duree])
            print(f"  D = {d:<4g} µm²/s, p = {p:<6g} ({t_p[-1]:g} s simulées), p/D = {p / d:.2e} s/µm² : "
                  f"écart final = {ecarts['moyen'][-1]:+.2%} ± {ecarts['incertitude'][-1]:.2%}, "
                  f"{duree:.1f} s par simulation")

    params_p = {"N_A": n_a, "N_B": n_a, "L": f"{L_d:.0f} µm", "dt": f"{DT:g} s", "r_c": f"{R_C:g} µm",
                "k·t_final": f"{k * N_STEPS * DT:.3g} µm²", "simulations par couple": N_RUNS_D, "SEED": SEED}
    chemin = save_table("diffusion_p", ["D (um2/s)", "p", "duree simulee (s)", "p/D (s/um2)", "ecart final",
                                        "incertitude ecart final", "duree par simulation (s)"], lignes, params_p)
    print(f"  Tableau enregistré : {chemin}")


def check_layer1():
    """
    Simulation de référence de la couche 1 et vérifications : confinement, conservation,
    comparaison à la loi d'action de masse, instantanés, déplacement quadratique moyen.
    """
    rng = np.random.default_rng(SEED)
    positions_init, labels_init = init_particles(N_A, N_B, L, rng)

    # Simulation avec réaction. L'état est enregistré tous les 100 pas seulement : le garder à
    # chaque pas coûterait N_STEPS copies des positions (≈ 85 Mo pour N = 1000). L'état final
    # est ajouté à part, pour que l'instantané de fin existe même si N_STEPS n'est pas un multiple de 100.
    pos_final, lab_final, comptages, historique = run_simulation(N_STEPS, positions_init, labels_init,
                                                                 D, DT, L, R_C, P, rng, save_every=100)
    etats = {n: (pos, lab) for n, pos, lab in historique} | {N_STEPS: (pos_final, lab_final)}

    # Test 1 — confinement : aucune coordonnée hors de la boîte, aux instants enregistrés
    # (reflect garantit le confinement à chaque pas par construction, voir aussi le test 2 de particles.py)
    n_hors_max = max(np.sum((pos < 0) | (pos > L)) for pos, _ in etats.values())
    print(f"Confinement sur {len(etats)} instants répartis sur {N_STEPS * DT:.0f} s : "
          f"max de coordonnées hors de [0, L] = {n_hors_max}")
    assert n_hors_max == 0, "des particules sont sorties de la boîte"

    # Test 2 — conservation de la matière : chaque C contient un A et un B,
    # donc N_A + N_C et N_B + N_C restent constants
    n_a, n_b, n_c = comptages[:, A], comptages[:, B], comptages[:, C]
    ecart_max = max(np.max(np.abs(n_a + n_c - N_A)), np.max(np.abs(n_b + n_c - N_B)))
    print(f"Conservation : écart maximal sur N_A + N_C et N_B + N_C = {ecart_max}")
    assert ecart_max == 0, "la matière n'est pas conservée"

    # Populations à quelques instants
    for n in (0, 300, N_STEPS):
        print(f"  t = {n * DT:5.1f} s : A = {n_a[n]}, B = {n_b[n]}, C = {n_c[n]}")

    # Sauvegarde de l'historique des populations, puis relecture pour vérifier le fichier
    params = {"N_A": N_A, "N_B": N_B, "L": f"{L:g} µm", "D": f"{D:g} µm²/s",
              "dt": f"{DT:g} s", "n_steps": N_STEPS, "r_c": f"{R_C:g} µm", "p": P, "SEED": SEED}
    t = np.arange(N_STEPS + 1) * DT
    chemin = save_populations("populations_couche1", t, comptages, L, params)
    t_relu, comptages_relus = load_populations("populations_couche1")
    relecture_ok = np.allclose(t_relu, t) and np.array_equal(comptages_relus, comptages)
    print(f"Populations enregistrées : {chemin} — relecture identique : {relecture_ok}")
    assert relecture_ok, "le CSV relu diffère des populations simulées"

    # Test 3 — comparaison à la loi d'action de masse (issue #8) : k = p·π·r_c²/dt,
    # résolution par solve_ivp en concentrations (µm⁻²), puis retour en nombres de particules (× L²)
    k = rate_constant(P, R_C, DT)
    c0 = comptages[0] / L ** 2
    comptages_theorie = solve_mass_action(c0, k, t) * L ** 2
    ecart_rel = np.abs(n_a - comptages_theorie[:, A]) / comptages_theorie[:, A]
    print(f"Loi d'action de masse : k = {k:.4f} µm²/s, "
          f"N_A(t = {N_STEPS * DT:.0f} s) simulé = {n_a[-1]}, théorique = {comptages_theorie[-1, A]:.1f}")
    print(f"  écart relatif sur N_A : moyen = {ecart_rel.mean():.1%}, max = {ecart_rel.max():.1%}")
    chemin = plot_populations(t, comptages, comptages_theorie,
                              params=params | {"k": f"{k:.3g} µm²/s"},
                              nom="fig_populations_couche1")
    print(f"Figure enregistrée : {chemin}")

    # Instantanés : début, après 300 pas (multiple de 100, donc enregistré), fin
    for n in (0, 300, N_STEPS):
        pos, lab = etats[n]
        # nom fixe (brouillon tmp_, ignoré par git) : réécrit à chaque lancement au lieu de s'accumuler
        chemin = plot_snapshot(pos, lab, n * DT, L, params=params, nom=f"tmp_snapshot_couche1_t={n * DT:.2f}s")
        print(f"Instantané enregistré : {chemin}")

    # Test 4 — validation de la diffusion (sans réaction, p = 0) : en 2D, le déplacement
    # quadratique moyen vaut <r²> = 4·D·t en milieu libre. On le mesure sur une durée courte
    # (déplacement typique sqrt(4Dt) ≈ 6 µm << L) et uniquement pour les particules
    # parties à plus de 15 µm des parois, que les parois n'ont presque pas pu atteindre.
    n_court = 100
    t_court = n_court * DT
    pos_fin, _, _, _ = run_simulation(n_court, positions_init, labels_init, D, DT, L, R_C, 0.0, rng)
    r2 = np.sum((pos_fin - positions_init) ** 2, axis=1)
    loin = np.all((positions_init > 15) & (positions_init < L - 15), axis=1)
    msd = r2[loin].mean()
    erreur_stat = r2[loin].std() / np.sqrt(loin.sum())  # écart-type de la moyenne
    theorie = 4 * D * t_court
    print(f"Déplacement quadratique moyen après {t_court:.1f} s ({loin.sum()} particules) : "
          f"mesuré = {msd:.1f} ± {erreur_stat:.1f} µm², théorique 4Dt = {theorie:.1f} µm², "
          f"écart = {abs(msd - theorie) / erreur_stat:.1f} écart-type(s)")
    # 3 écarts-types : un écart plus grand n'arrive par hasard qu'environ 3 fois sur 1000
    assert abs(msd - theorie) < 3 * erreur_stat, "le déplacement quadratique moyen s'écarte de 4·D·t"


def check_layer2():
    """
    Simulation de référence de la couche 2 (A à gauche, B à droite) : profils de concentration
    le long de x, calculés tous les PAS_PROFIL pas, et vérifications.
    """
    rng = np.random.default_rng(SEED)
    positions, labels = init_particles(N_A_SEPARE, N_B_SEPARE, L_SEPARE, rng, mode="separe")
    lx, ly = L_SEPARE
    c_a0, c_b0 = N_A_SEPARE / (lx / 2 * ly), N_B_SEPARE / (lx / 2 * ly)  # µm⁻², chaque espèce sur une moitié

    debut = time.perf_counter()
    _, _, comptages, historique = run_simulation(N_STEPS_SEPARE, positions, labels, D, DT, L_SEPARE, R_C, P,
                                                 rng, save_every=PAS_PROFIL)
    print(f"Couche 2 : {N_STEPS_SEPARE} pas ({N_STEPS_SEPARE * DT:g} s simulées) en "
          f"{time.perf_counter() - debut:.1f} s, profils tous les {PAS_PROFIL * DT:g} s")
    instants = [n * DT for n, _, _ in historique]
    profils = [compute_density_profile(pos, lab, N_BINS, L_SEPARE)[1] for _, pos, lab in historique]
    centres = compute_density_profile(*historique[0][1:], N_BINS, L_SEPARE)[0]
    aire_tranche = lx / N_BINS * ly  # µm²

    # Test 1 — état initial en marche d'escalier : [A] = [A]₀ à gauche et 0 à droite, l'inverse pour B.
    # Les moyennes sur chaque moitié sont exactes (toutes les particules y sont) ; d'une tranche à
    # l'autre, le nombre de particules fluctue comme une loi de Poisson, écart-type ≈ sqrt(n).
    gauche = centres < lx / 2
    p0 = profils[0]
    print(f"Test 1 — profil initial : [A] à gauche = {p0[gauche, A].mean():.4f} µm⁻² (attendu {c_a0:.4f}), "
          f"à droite = {p0[~gauche, A].max():g} ; [B] à droite = {p0[~gauche, B].mean():.4f} µm⁻² "
          f"(attendu {c_b0:.4f}), à gauche = {p0[gauche, B].max():g}")
    for espece, cote, c0 in ((A, gauche, c_a0), (B, ~gauche, c_b0)):
        dispersion = p0[cote, espece].std() * aire_tranche  # en nombre de particules par tranche
        print(f"         {NOMS_ESPECES[espece]} : dispersion entre tranches = {dispersion:.1f} particules, "
              f"Poisson sqrt(n) = {np.sqrt(c0 * aire_tranche):.1f}")
    assert np.isclose(p0[gauche, A].mean(), c_a0) and np.isclose(p0[~gauche, B].mean(), c_b0)
    assert np.all(p0[~gauche, A] == 0) and np.all(p0[gauche, B] == 0) and np.all(p0[:, C] == 0)

    # Test 2 — chaque profil contient toutes les particules : somme(concentration × aire) = effectif
    n_saves = [n for n, _, _ in historique]
    ecart = max(np.max(np.abs(np.rint(p.sum(axis=0) * aire_tranche) - comptages[n])) for p, n in zip(profils, n_saves))
    print(f"Test 2 — {len(profils)} profils : écart maximal entre profil intégré et effectifs = {ecart:g} particule")
    assert ecart == 0

    # Extraction d'un profil à un instant donné (critère de fin de l'issue #11)
    i = instants.index(100.0)
    j = np.argmax(profils[i][:, C])
    print(f"À t = 100 s : [C] maximal = {profils[i][j, C]:.4f} µm⁻² dans la tranche centrée en x = {centres[j]:g} µm")

    params = {"N_A": N_A_SEPARE, "N_B": N_B_SEPARE, "L": f"{lx:g} x {ly:g} µm", "D": f"{D:g} µm²/s",
              "dt": f"{DT:g} s", "r_c": f"{R_C:g} µm", "p": P, "tranches": f"{lx / N_BINS:g} µm", "SEED": SEED}
    choisis = [instants.index(t) for t in (0.0, 50.0, 100.0, N_STEPS_SEPARE * DT)]
    chemin = plot_density_profiles(centres, [profils[k] for k in choisis], [instants[k] for k in choisis],
                                   params=params, nom="tmp_profils_couche2")
    print(f"Figure enregistrée : {chemin}")
    return centres, instants, profils


def run_simulation_gaz(n_steps, positions, vitesses, masses, labels, dt, L, rayon, r_action, p, rng,
                       save_every=None):
    """
    Fait évoluer le modèle gaz (gaz.py) pendant n_steps pas : à chaque pas, réaction A + B → C,
    puis mouvement balistique, chocs élastiques et parois.

    Paramètres
    ----------
    n_steps : int
        Nombre de pas de temps.
    positions, vitesses, masses, labels : état initial (µm, µm/s, u, codes d'espèces).
    dt : float
        Pas de temps (s).
    L : float ou array-like (2,)
        Côté de la boîte carrée (µm), ou dimensions (Lx, Ly) (µm).
    rayon : float
        Rayon des particules (µm).
    r_action : float
        Rayon d'action de la réaction (µm).
    p : float
        Probabilité de réaction par pas d'une paire A-B à distance < r_action.
    rng : numpy.random.Generator
        Générateur aléatoire.
    save_every : int ou None
        Si renseigné, positions et espèces sont enregistrées tous les save_every pas (et à t = 0).

    Retour
    ------
    etat : tuple (positions, vitesses, masses, labels)
        État final.
    comptages : ndarray (n_steps + 1, 3) d'entiers
        [N_A, N_B, N_C] à chaque pas (ligne n : instant n·dt).
    k_b_t_ab : ndarray (n_steps + 1,)
        Température des réactifs, k_B·T = énergie cinétique moyenne des particules A et B
        (u·µm²/s²) : c'est elle qui fixe la vitesse relative des paires A-B. Quand il ne reste
        plus de A ni de B, la dernière valeur est recopiée.
    energie : ndarray (n_steps + 1,)
        Énergie cinétique totale (u·µm²/s²).
    energie_dissipee : ndarray (n_steps + 1,)
        Énergie cinétique perdue par les réactions depuis t = 0, cumulée (u·µm²/s²).
    historique : list de tuples (n, positions, labels)
        États enregistrés (n : numéro du pas), liste vide si save_every est None.
    """
    comptages = np.zeros((n_steps + 1, 3), dtype=int)
    k_b_t_ab = np.zeros(n_steps + 1)
    energie = np.zeros(n_steps + 1)
    energie_dissipee = np.zeros(n_steps + 1)

    def mesurer(n):
        """Remplit la ligne n des tableaux de mesures à partir de l'état courant."""
        comptages[n] = count_species(labels)
        reactifs = labels != C
        k_b_t_ab[n] = (kinetic_energy(masses[reactifs], vitesses[reactifs]) / reactifs.sum()
                       if reactifs.any() else k_b_t_ab[n - 1])
        energie[n] = kinetic_energy(masses, vitesses)

    mesurer(0)
    historique = [(0, positions.copy(), labels.copy())] if save_every else []
    for n in range(1, n_steps + 1):
        positions, vitesses, masses, labels, _, e_diss = step_gaz_reaction(
            positions, vitesses, masses, labels, dt, L, rayon, r_action, p, rng)
        energie_dissipee[n] = energie_dissipee[n - 1] + e_diss
        mesurer(n)
        if save_every and n % save_every == 0:
            historique.append((n, positions.copy(), labels.copy()))
    return (positions, vitesses, masses, labels), comptages, k_b_t_ab, energie, energie_dissipee, historique


def check_gaz():
    """
    Simulation de référence du modèle gaz (réactifs mélangés, p = P_GAZ) : mesure et export
    de C(t), bilans de conservation, comparaison à la théorie des collisions.

    Écrit resultats/populations_gaz.csv, resultats/energie_gaz.csv et figures/tmp_populations_gaz.png.
    """
    rng = np.random.default_rng(SEED)
    positions, vitesses, masses, labels = init_gaz(N_A, N_B, L, K_B_T, rng)
    masse_totale = masses.sum()

    debut = time.perf_counter()
    (pos, _, mas, _), comptages, k_b_t_ab, energie, e_diss, _ = run_simulation_gaz(
        N_STEPS_GAZ, positions, vitesses, masses, labels, DT_GAZ, L, RAYON_PARTICULE, R_C, P_GAZ, rng)
    t = np.arange(N_STEPS_GAZ + 1) * DT_GAZ
    n_a, n_b, n_c = comptages[:, A], comptages[:, B], comptages[:, C]
    print(f"Modèle gaz : N_A = {N_A}, N_B = {N_B}, L = {L:g} µm, k_B·T = {K_B_T:g} u·µm²/s², "
          f"a = {RAYON_PARTICULE:g} µm, R_action = {R_C:g} µm, p = {P_GAZ:g} ; "
          f"{N_STEPS_GAZ} pas ({t[-1]:g} s simulées) en {time.perf_counter() - debut:.1f} s")
    for n in (0, 1, 10, 50, N_STEPS_GAZ):
        print(f"  t = {t[n]:5.2f} s : A = {n_a[n]}, B = {n_b[n]}, C = {n_c[n]}, k_B·T(A, B) = {k_b_t_ab[n]:.1f}")

    # Test 1 — confinement et conservation de la matière et de la masse
    n_hors = np.sum((pos < 0) | (pos > L))
    ecart_matiere = max(np.max(np.abs(n_a + n_c - N_A)), np.max(np.abs(n_b + n_c - N_B)))
    print(f"Test 1 — {n_hors} coordonnée(s) hors de la boîte ; écart maximal sur N_A + N_C et N_B + N_C : "
          f"{ecart_matiere} ; masse totale {masse_totale:g} -> {mas.sum():g} u")
    assert n_hors == 0 and ecart_matiere == 0 and np.isclose(mas.sum(), masse_totale)

    # Test 2 — bilan d'énergie : chocs et parois sont élastiques, seule la réaction dissipe.
    # Donc énergie cinétique + énergie dissipée cumulée = énergie initiale, à chaque pas.
    bilan = np.max(np.abs(energie + e_diss - energie[0])) / energie[0]
    print(f"Test 2 — bilan d'énergie : écart relatif maximal {bilan:.1e} ; énergie cinétique "
          f"{energie[0]:.0f} -> {energie[-1]:.0f} u·µm²/s² ({e_diss[-1] / energie[0]:.0%} dissipés)")
    assert bilan < 1e-10

    # Test 3 — théorie des collisions : d N_A/dt = -k(t)·N_A·N_B / L², avec
    # k(t) = collision_rate_constant(R_action, k_B·T(A, B)(t)) calculé à partir de la température
    # MESURÉE des réactifs (la réaction refroidit le gaz, voir le bilan d'énergie).
    # Premier pas à part : les paires A-B placées à distance < R_action dès t = 0 réagissent toutes
    # d'un coup (artefact du placement uniforme : environ N_A·N_B·π·R²/L² paires). La théorie, qui
    # compte les paires qui arrivent de loin, part donc de l'état mesuré à t = dt.
    # Résultat observé (pas d'assert, c'est une mesure) : la simulation réagit 10 à 25 % moins vite
    # que cette théorie de champ moyen. L'écart ne vient ni de dt (identique avec dt/4), ni de la
    # loi des vitesses (même écart avec <|v_rel|> mesurée sur les réactifs restants), ni des chocs
    # élastiques (il existe aussi sans chocs) : autour d'un A, la densité de B qui se dirigent vers
    # lui à distance R..1.5R n'est que 0.75 à 0.95 fois la densité moyenne. A et B voisins sont
    # anti-corrélés, alors que l'action de masse suppose des positions indépendantes.
    paires_initiales = N_A * N_B * np.pi * R_C ** 2 / L ** 2
    print(f"Test 3 — 1er pas : {n_c[1]} réactions immédiates ({paires_initiales:.0f} paires attendues "
          f"à distance < R_action, moins les A ou B présents dans plusieurs paires)")
    k_t = collision_rate_constant(R_C, k_b_t_ab, M_A, M_B)  # µm²/s, à chaque instant
    ecart_ab = N_B - N_A  # N_B - N_A reste constant (chaque réaction retire un A et un B)
    solution = solve_ivp(lambda s, y: -np.interp(s, t, k_t) * y * (y + ecart_ab) / L ** 2,
                         (t[1], t[-1]), [n_a[1]], t_eval=t[1:], rtol=1e-8, atol=1e-8)
    n_a_theorie = np.concatenate(([N_A], solution.y[0]))
    # même calcul avec k constant, évalué à la température initiale : montre l'effet du refroidissement
    solution_t0 = solve_ivp(lambda s, y: -k_t[0] * y * (y + ecart_ab) / L ** 2,
                            (t[1], t[-1]), [n_a[1]], t_eval=t[1:], rtol=1e-8, atol=1e-8)
    n_a_t0 = np.concatenate(([N_A], solution_t0.y[0]))
    utiles = (t > 0) & (n_a_theorie > 0.1 * N_A)  # tant qu'il reste au moins 10 % des A (sinon bruit)
    ecart_k_t = np.sqrt(np.mean((n_a[utiles] / n_a_theorie[utiles] - 1) ** 2))
    ecart_k_0 = np.sqrt(np.mean((n_a[utiles] / n_a_t0[utiles] - 1) ** 2))
    print(f"         k(t = 0) = {k_t[0]:.1f} µm²/s, k(t = {t[-1]:g} s) = {k_t[-1]:.1f} µm²/s ; "
          f"écart quadratique moyen sur N_A (tant que N_A > 10 % de N_A(0)) : "
          f"{ecart_k_t:.1%} avec k(T mesurée), {ecart_k_0:.1%} avec k(T initiale)")

    # Export de C(t) et du bilan d'énergie
    params = {"modèle": "gaz", "N_A": N_A, "N_B": N_B, "L": f"{L:g} µm", "k_B·T": f"{K_B_T:g} u·µm²/s²",
              "m_A": f"{M_A:g} u", "m_B": f"{M_B:g} u", "a": f"{RAYON_PARTICULE:g} µm",
              "R_action": f"{R_C:g} µm", "p": P_GAZ, "dt": f"{DT_GAZ:g} s", "SEED": SEED}
    chemin = save_populations("populations_gaz", t, comptages, L, params)
    print(f"Populations enregistrées : {chemin}")
    chemin = save_table("energie_gaz", ["t (s)", "k_B.T reactifs (u.um2/s2)", "energie cinetique (u.um2/s2)",
                                        "energie dissipee cumulee (u.um2/s2)", "k (um2/s)"],
                        np.column_stack((t, k_b_t_ab, energie, e_diss, k_t)), params)
    print(f"Énergie enregistrée : {chemin}")
    comptages_theorie = np.column_stack((n_a_theorie, n_a_theorie + ecart_ab, N_A - n_a_theorie))
    chemin = plot_populations(t, comptages, comptages_theorie, params=params, nom="tmp_populations_gaz")
    print(f"Figure enregistrée : {chemin}")


def check_gaz_separe():
    """
    Modèle gaz, réactifs séparés (A à gauche, B à droite) comparés à réactifs mélangés, dans la
    même boîte L_SEPARE et avec les mêmes nombres N_A_SEPARE, N_B_SEPARE (comme la couche 2).
    Seule la position initiale change : on isole ainsi l'effet de la condition initiale sur C(t).

    Écrit resultats/populations_gaz_separe.csv, resultats/populations_gaz_melange_rect.csv,
    figures/tmp_comparaison_C_gaz.png et figures/tmp_profils_gaz_separe.png.
    """
    lx, ly = L_SEPARE
    aire = lx * ly  # µm²
    t = np.arange(N_STEPS_GAZ_SEPARE + 1) * DT_GAZ
    params = {"modèle": "gaz", "N_A": N_A_SEPARE, "N_B": N_B_SEPARE, "L": f"{lx:g} x {ly:g} µm",
              "k_B·T": f"{K_B_T:g} u·µm²/s²", "a": f"{RAYON_PARTICULE:g} µm", "R_action": f"{R_C:g} µm",
              "p": P_GAZ, "dt": f"{DT_GAZ:g} s", "SEED": SEED}
    resultats = {}
    for mode, nom_csv in (("uniforme", "populations_gaz_melange_rect"), ("separe", "populations_gaz_separe")):
        rng = np.random.default_rng(SEED)  # même graine : seules les positions initiales diffèrent
        positions, vitesses, masses, labels = init_gaz(N_A_SEPARE, N_B_SEPARE, L_SEPARE, K_B_T, rng, mode=mode)
        debut = time.perf_counter()
        (pos, _, _, _), comptages, _, energie, e_diss, historique = run_simulation_gaz(
            N_STEPS_GAZ_SEPARE, positions, vitesses, masses, labels, DT_GAZ, L_SEPARE, RAYON_PARTICULE, R_C,
            P_GAZ, rng, save_every=PAS_PROFIL)
        n_a, n_b, n_c = comptages[:, A], comptages[:, B], comptages[:, C]
        print(f"Gaz, réactifs {mode} : {N_STEPS_GAZ_SEPARE} pas ({t[-1]:g} s simulées) en "
              f"{time.perf_counter() - debut:.1f} s")
        for n in (0, 1, 100, 1000, N_STEPS_GAZ_SEPARE):
            print(f"  t = {t[n]:5.2f} s : A = {n_a[n]}, B = {n_b[n]}, C = {n_c[n]}")

        # Contrôles : confinement, conservation de la matière, bilan d'énergie
        n_hors = np.sum((pos < 0) | (pos > np.array(L_SEPARE)))
        ecart_matiere = max(np.max(np.abs(n_a + n_c - N_A_SEPARE)), np.max(np.abs(n_b + n_c - N_B_SEPARE)))
        bilan = np.max(np.abs(energie + e_diss - energie[0])) / energie[0]
        print(f"  contrôles : {n_hors} coordonnée(s) hors de la boîte, écart de matière {ecart_matiere}, "
              f"bilan d'énergie {bilan:.1e}")
        assert n_hors == 0 and ecart_matiere == 0 and bilan < 1e-10

        # save_populations divise par L² pour les concentrations : L = sqrt(Lx·Ly) donne N / (Lx·Ly)
        chemin = save_populations(nom_csv, t, comptages, np.sqrt(aire), params | {"init": mode})
        print(f"  Populations enregistrées : {chemin}")
        resultats[mode] = (comptages, historique)

    # Réactifs séparés : au départ, aucune paire A-B n'est à distance < R_action, sauf de part et
    # d'autre de la ligne x = Lx/2 : le 1er pas ne fait presque aucune réaction (contrairement au mélange)
    n_c_melange, n_c_separe = resultats["uniforme"][0][:, C], resultats["separe"][0][:, C]
    print(f"Réactions au 1er pas : {n_c_melange[1]} (mélangés), {n_c_separe[1]} (séparés)")
    for t_cible in (1.0, 10.0, t[-1]):
        n = int(round(t_cible / DT_GAZ))
        print(f"  t = {t_cible:4g} s : N_C mélangés = {n_c_melange[n]}, séparés = {n_c_separe[n]} "
              f"(rapport {n_c_separe[n] / n_c_melange[n]:.2f})")
    chemin = plot_c_comparison(t, {"réactifs mélangés": n_c_melange, "réactifs séparés": n_c_separe},
                               params=params, nom="tmp_comparaison_C_gaz")
    print(f"Figure enregistrée : {chemin}")

    # Profils de concentration le long de x (réactifs séparés) : C se forme à l'interface x = Lx/2
    historique = resultats["separe"][1]
    profils = [compute_density_profile(pos, lab, N_BINS, L_SEPARE) for _, pos, lab in historique]
    centres = profils[0][0]
    aire_tranche = lx / N_BINS * ly  # µm²
    ecart = max(np.max(np.abs(np.rint(p.sum(axis=0) * aire_tranche) - resultats["separe"][0][n]))
                for (_, p), (n, _, _) in zip(profils, historique))
    print(f"Profils : {len(profils)} instants, écart maximal entre profil intégré et effectifs = {ecart:g}")
    assert ecart == 0
    for (n, _, _), (_, p) in zip(historique, profils):
        if n in (PAS_PROFIL, 2000, N_STEPS_GAZ_SEPARE):
            j = np.argmax(p[:, C])
            print(f"  t = {n * DT_GAZ:4g} s : [C] maximal = {p[j, C]:.4f} µm⁻² en x = {centres[j]:g} µm")
    instants = [n * DT_GAZ for n, _, _ in historique]
    choisis = [instants.index(ti) for ti in (0.0, 5.0, 20.0, t[-1])]
    chemin = plot_density_profiles(centres, [profils[k][1] for k in choisis], [instants[k] for k in choisis],
                                   params=params | {"init": "séparée"}, nom="tmp_profils_gaz_separe")
    print(f"Figure enregistrée : {chemin}")


def measure_diffusion_gaz(densite, rng):
    """
    Mesure le coefficient de diffusion effectif D_eff du gaz (sans réaction) à une densité donnée.

    Aux temps courts (moins qu'un temps entre deux chocs), une particule va en ligne droite :
    déplacement quadratique moyen <r²> ∝ t². Aux temps longs, les chocs rendent son mouvement
    aléatoire et <r²> ≈ 4·D_eff·t + constante, comme pour le mouvement brownien en 2D.
    On mesure <r²>(t) sur DUREE_MSD et on prend la pente sur la 2e moitié : D_eff = pente / 4.

    Pour que les parois ne faussent pas la mesure : N_MSD particules dans une grande boîte de
    même densité, et seules les particules parties à plus de 30 % du côté des parois sont suivies.
    Les 2 premières secondes ne sont pas mesurées : elles servent à résorber les recouvrements
    du placement initial.

    Paramètres
    ----------
    densite : float
        Densité totale de particules (µm⁻²).
    rng : numpy.random.Generator
        Générateur aléatoire.

    Retour
    ------
    d_eff : float
        Coefficient de diffusion effectif (µm²/s).
    t : ndarray (n,)
        Instants de mesure (s).
    msd : ndarray (n,)
        Déplacement quadratique moyen (µm²).
    """
    L_m = np.sqrt(N_MSD / densite)  # côté de la boîte (µm)
    positions, vitesses, masses, _ = init_gaz(N_MSD // 2, N_MSD - N_MSD // 2, L_m, K_B_T, rng)
    for _ in range(int(2.0 / DT_GAZ)):
        positions, vitesses, _ = step_gaz_chocs(positions, vitesses, masses, DT_GAZ, L_m, RAYON_PARTICULE)
    depart = positions.copy()
    suivies = np.all((depart > 0.3 * L_m) & (depart < 0.7 * L_m), axis=1)
    n_pas = int(round(DUREE_MSD / DT_GAZ))
    msd = np.zeros(n_pas + 1)
    for n in range(1, n_pas + 1):
        positions, vitesses, _ = step_gaz_chocs(positions, vitesses, masses, DT_GAZ, L_m, RAYON_PARTICULE)
        msd[n] = np.mean(np.sum((positions[suivies] - depart[suivies]) ** 2, axis=1))
    t = np.arange(n_pas + 1) * DT_GAZ
    pente = np.polyfit(t[n_pas // 2:], msd[n_pas // 2:], 1)[0]
    return pente / 4, t, msd


def run_both_models(n_a, n_b, boite, mode, d_eff, p, n_steps, n_runs, rng):
    """
    Lance n_runs simulations brownienne et n_runs simulations gaz dans les mêmes conditions
    (boîte, nombres, condition initiale, R_C, p, dt), le brownien avec D = d_eff.

    Retour
    ------
    dict {"brownien": comptages, "gaz": comptages}
        comptages : ndarray (n_runs, n_steps + 1, 3), nombres [N_A, N_B, N_C] à chaque pas.
    """
    resultats = {"brownien": np.zeros((n_runs, n_steps + 1, 3), dtype=int),
                 "gaz": np.zeros((n_runs, n_steps + 1, 3), dtype=int)}
    for r in range(n_runs):
        positions, labels = init_particles(n_a, n_b, boite, rng, mode=mode)
        _, _, resultats["brownien"][r], _ = run_simulation(n_steps, positions, labels, d_eff, DT, boite, R_C, p, rng)
        positions, vitesses, masses, labels = init_gaz(n_a, n_b, boite, K_B_T, rng, mode=mode)
        _, resultats["gaz"][r], _, _, _, _ = run_simulation_gaz(n_steps, positions, vitesses, masses, labels,
                                                                DT_GAZ, boite, RAYON_PARTICULE, R_C, p, rng)
    return resultats


def compare_models():
    """
    Comparaison du modèle brownien et du modèle gaz (point 5 du cahier des charges).

    Correspondance des paramètres : mêmes N_A, N_B, boîte, rayon d'action R_C, p et dt. Le
    coefficient de diffusion du brownien est le coefficient effectif D_eff MESURÉ dans le gaz
    à la même densité : aux grandes échelles, les deux modèles transportent alors la matière
    à la même vitesse. Ce qui reste différent : le mouvement aux petites échelles (balistique
    entre les chocs dans le gaz), le volume exclu (rayon a dans le gaz, particules ponctuelles
    dans le brownien) et le refroidissement du gaz par la réaction.

    1. Réactifs mélangés, pour chaque (p, n_steps) de P_COMPARAISON : k ajusté sur chaque
       simulation (fit_rate_constant, à partir de t = dt pour écarter les paires placées
       à distance < R_C dès t = 0), comparé à la théorie de chaque modèle.
    2. Réactifs séparés (boîte L_SEPARE, p = P_GAZ) : N_C(t) des deux modèles. Pour des réactifs
       séparés qui diffusent, la production totale de C croît comme sqrt(t) (Gálfi & Rácz, 1988) :
       on ajuste l'exposant α de N_C ∝ t^α par une droite en échelle log-log.
    3. Réactifs séparés aux temps longs (boîte allongée L_LONG, 150 s) : α ajusté sur des fenêtres
       successives (FENETRES_ALPHA), pour voir si celui du gaz tend vers 1/2.

    Écrit resultats/diffusion_gaz.csv, resultats/comparaison_modeles.csv, resultats/exposant_separes.csv
    et les figures figures/tmp_msd_gaz.png, figures/tmp_comparaison_modeles_*.png,
    figures/tmp_exposant_separes.png.
    """
    rng = np.random.default_rng(SEED)
    debut = time.perf_counter()

    # 0. Coefficient de diffusion effectif du gaz aux deux densités utilisées
    lx, ly = L_SEPARE
    densites = {"mélangés": (N_A + N_B) / L ** 2, "séparés": (N_A_SEPARE + N_B_SEPARE) / (lx * ly)}
    d_eff, courbes_msd, lignes_msd = {}, [], []
    for cas, densite in densites.items():
        d_eff[cas], t_msd, msd = measure_diffusion_gaz(densite, rng)
        print(f"D_eff du gaz à {densite:.4f} µm⁻² (cas {cas}) : {d_eff[cas]:.1f} µm²/s")
        courbes_msd.append((f"densité {densite:.3g} µm⁻²", t_msd, msd, d_eff[cas]))
        lignes_msd.append([densite, d_eff[cas]])
    params_msd = {"N": N_MSD, "k_B·T": f"{K_B_T:g} u·µm²/s²", "a": f"{RAYON_PARTICULE:g} µm",
                  "dt": f"{DT_GAZ:g} s", "SEED": SEED}
    save_table("diffusion_gaz", ["densite (um-2)", "D_eff (um2/s)"], lignes_msd, params_msd)
    chemin = plot_msd(courbes_msd, params_msd, nom="tmp_msd_gaz")
    print(f"  Figure enregistrée : {chemin}")

    # 1. Réactifs mélangés : constante de vitesse ajustée
    lignes = []
    aire = L ** 2
    for p, n_steps in P_COMPARAISON:
        t = np.arange(n_steps + 1) * DT
        resultats = run_both_models(N_A, N_B, L, "uniforme", d_eff["mélangés"], p, n_steps,
                                    N_RUNS_COMPARAISON, rng)
        # Théorie de chaque modèle. p = 1 : pour le brownien, rate_constant (valable pour p petit) ne
        # s'applique plus, la réaction est limitée par la diffusion et k n'a pas de valeur constante
        # en 2D : pas de théorie (nan). Pour le gaz, théorie des collisions à la température initiale.
        theorie = {"brownien": (np.nan if p == 1 else rate_constant(p, R_C, DT) * border_factor(R_C, L)),
                   "gaz": (collision_rate_constant(R_C, K_B_T, M_A, M_B) if p == 1
                           else rate_constant_gaz(p, R_C, RAYON_PARTICULE, DT) * border_factor(R_C, L))}
        print(f"Réactifs mélangés, p = {p:g} ({n_steps} pas, {N_RUNS_COMPARAISON} simulations par modèle, "
              f"D_brownien = D_eff = {d_eff['mélangés']:.1f} µm²/s) :")
        for modele, comptages in resultats.items():
            k_fits = []
            for c in comptages:
                masque = (t >= DT) & (c[:, A] > 0.1 * N_A)  # sans le 1er pas, tant qu'il reste 10 % des A
                k_fits.append(fit_rate_constant(t, c[:, A], c[:, B], aire, masque))
            k_moy, k_err = np.mean(k_fits), np.std(k_fits, ddof=1) / np.sqrt(len(k_fits))
            n_c_final = comptages[:, -1, C].mean()
            texte_theorie = ("pas de formule (limité par la diffusion)" if np.isnan(theorie[modele]) else
                             f"théorie = {theorie[modele]:.3g} µm²/s (rapport {k_moy / theorie[modele]:.2f})")
            print(f"  {modele:8s} : k ajusté = {k_moy:.3g} ± {k_err:.2g} µm²/s, {texte_theorie} ; "
                  f"N_C(t = {t[-1]:g} s) = {n_c_final:.0f}")
            lignes.append(["melanges", p, modele, k_moy, k_err, theorie[modele], n_c_final])
        params = {"N_A": N_A, "N_B": N_B, "L": f"{L:g} µm", "R_c": f"{R_C:g} µm", "p": p, "dt": f"{DT:g} s",
                  "D_brownien": f"{d_eff['mélangés']:.1f} µm²/s", "simulations": N_RUNS_COMPARAISON, "SEED": SEED}
        chemin = plot_c_comparison(t, {f"brownien (moyenne)": resultats["brownien"][:, :, C].mean(axis=0),
                                       f"gaz (moyenne)": resultats["gaz"][:, :, C].mean(axis=0)},
                                   params=params, nom=f"tmp_comparaison_modeles_melanges_p={p:g}",
                                   titre="Production de C : modèle brownien vs modèle gaz, réactifs mélangés")
        print(f"  Figure enregistrée : {chemin}")

    # 2. Réactifs séparés : N_C(t) et exposant de croissance
    t = np.arange(N_STEPS_GAZ_SEPARE + 1) * DT
    resultats = run_both_models(N_A_SEPARE, N_B_SEPARE, L_SEPARE, "separe", d_eff["séparés"], P_GAZ,
                                N_STEPS_GAZ_SEPARE, N_RUNS_COMPARAISON, rng)
    print(f"Réactifs séparés, p = {P_GAZ:g} ({t[-1]:g} s, D_brownien = D_eff = {d_eff['séparés']:.1f} µm²/s) :")
    fenetre = (t >= 2.0) & (t <= 20.0)  # après le régime initial, avant l'épuisement de B
    for modele, comptages in resultats.items():
        n_c = comptages[:, :, C].mean(axis=0)
        alpha = np.polyfit(np.log(t[fenetre]), np.log(n_c[fenetre]), 1)[0]
        print(f"  {modele:8s} : N_C(1 s) = {n_c[100]:.0f}, N_C(10 s) = {n_c[1000]:.0f}, "
              f"N_C({t[-1]:g} s) = {n_c[-1]:.0f} ; exposant N_C ∝ t^α sur [2, 20] s : α = {alpha:.2f}")
        lignes.append(["separes", P_GAZ, modele, np.nan, np.nan, np.nan, n_c[-1]])
    params = {"N_A": N_A_SEPARE, "N_B": N_B_SEPARE, "L": f"{lx:g} x {ly:g} µm", "R_c": f"{R_C:g} µm",
              "p": P_GAZ, "dt": f"{DT:g} s", "D_brownien": f"{d_eff['séparés']:.1f} µm²/s",
              "simulations": N_RUNS_COMPARAISON, "SEED": SEED}
    chemin = plot_c_comparison(t, {m: c[:, :, C].mean(axis=0) for m, c in resultats.items()},
                               params=params, nom="tmp_comparaison_modeles_separes",
                               titre="Production de C : modèle brownien vs modèle gaz, réactifs séparés")
    print(f"  Figure enregistrée : {chemin}")

    # 3. Exposant aux temps longs : boîte allongée L_LONG (mêmes concentrations que la couche 2), pour que
    # l'épuisement de B et les parois n'interviennent pas. α est ajusté sur chaque fenêtre de FENETRES_ALPHA
    # (fenêtres doublant de durée) : on suit ainsi son évolution au cours du temps. Le brownien sert de
    # témoin : il doit rester près de 1/2. Même densité qu'en 2, donc même D_eff.
    lx_l, ly_l = L_LONG
    t = np.arange(N_STEPS_LONG + 1) * DT
    resultats = run_both_models(N_A_LONG, N_B_LONG, L_LONG, "separe", d_eff["séparés"], P_GAZ,
                                N_STEPS_LONG, N_RUNS_LONG, rng)
    print(f"Réactifs séparés, boîte allongée {lx_l:g} x {ly_l:g} µm, N_A = {N_A_LONG}, N_B = {N_B_LONG}, "
          f"{t[-1]:g} s, {N_RUNS_LONG} simulations par modèle : exposant local α sur chaque fenêtre")
    alphas, lignes_alpha = {}, []
    for modele, comptages in resultats.items():
        n_c = comptages[:, :, C].mean(axis=0)
        alphas[modele] = []
        for t1, t2 in FENETRES_ALPHA:
            m = (t >= t1) & (t <= t2)
            alphas[modele].append(np.polyfit(np.log(t[m]), np.log(n_c[m]), 1)[0])
        consommes = 1 - comptages[:, -1, B].mean() / N_B_LONG
        print(f"  {modele:8s} : " + "  ".join(f"[{t1:g}, {t2:g}] s : {a:.2f}"
                                              for (t1, t2), a in zip(FENETRES_ALPHA, alphas[modele])))
        print(f"             N_C(10 / 50 / {t[-1]:g} s) = {n_c[1000]:.0f} / {n_c[5000]:.0f} / {n_c[-1]:.0f}, "
              f"B consommés à la fin : {consommes:.0%}")
    for (t1, t2), a_b, a_g in zip(FENETRES_ALPHA, alphas["brownien"], alphas["gaz"]):
        lignes_alpha.append([t1, t2, a_b, a_g])
    params_long = {"N_A": N_A_LONG, "N_B": N_B_LONG, "L": f"{lx_l:g} x {ly_l:g} µm", "R_c": f"{R_C:g} µm",
                   "p": P_GAZ, "dt": f"{DT:g} s", "D_brownien": f"{d_eff['séparés']:.1f} µm²/s",
                   "simulations": N_RUNS_LONG, "SEED": SEED}
    chemin = save_table("exposant_separes", ["t1 (s)", "t2 (s)", "alpha brownien", "alpha gaz"],
                        lignes_alpha, params_long)
    print(f"  Tableau enregistré : {chemin}")
    chemin = plot_growth_exponent(FENETRES_ALPHA, alphas, params_long, nom="tmp_exposant_separes")
    print(f"  Figure enregistrée : {chemin}")

    chemin = save_table("comparaison_modeles", ["init", "p", "modele", "k ajuste (um2/s)", "incertitude k",
                                                "k theorique (um2/s)", "N_C final moyen"], lignes,
                        {"k_B.T": K_B_T, "a": RAYON_PARTICULE, "R_c": R_C, "dt": DT, "SEED": SEED},
                        fmt=["%s", "%s", "%s", "%s", "%s", "%s", "%s"])
    print(f"Tableau enregistré : {chemin} — durée totale {time.perf_counter() - debut:.0f} s")


def animate(mode, n_steps, video=None, modele="brownien", p=None, d=None):
    """
    Anime la simulation en temps réel : la simulation avance pendant l'affichage, PAS_PAR_IMAGE
    pas par image. Avec modele = "les-deux", le modèle brownien et le modèle gaz sont affichés
    côte à côte, à partir des MÊMES positions initiales, avec les mêmes R_C, p et dt.

    Paramètres
    ----------
    mode : str
        Initialisation (voir init_particles) : "uniforme" (boîte carrée L, couche 1)
        ou "separe" (boîte L_SEPARE, N_A_SEPARE A à gauche et N_B_SEPARE B à droite, couche 2).
    n_steps : int
        Nombre total de pas de temps simulés (durée simulée n_steps·dt, en s).
    video : str ou None
        None : animation en direct dans une fenêtre. Sinon, chemin du fichier vidéo
        enregistré (.mp4 : nécessite ffmpeg ; .gif : fonctionne partout, fichier plus gros).
    modele : str
        "brownien" (modèle 1), "gaz" (modèle 2, chocs élastiques) ou "les-deux".
    p : float ou None
        Probabilité de réaction par pas. Par défaut : P pour le brownien seul, P_GAZ sinon
        (avec "les-deux", la même valeur pour les deux modèles).
    d : float ou None
        Coefficient de diffusion du modèle brownien (µm²/s). Par défaut : D pour le brownien
        seul ; avec "les-deux", le D_eff du gaz mesuré à la même densité (quelques secondes
        de calcul avant l'ouverture de la fenêtre), pour que les deux modèles transportent
        la matière à la même vitesse aux grandes échelles.
    """
    if video is None:
        plt.switch_backend("TkAgg")  # analysis.py impose « Agg » (sans fenêtre) ; Tk est fourni avec Python
    rng = np.random.default_rng(SEED)
    boite, n_a, n_b = (L, N_A, N_B) if mode == "uniforme" else (L_SEPARE, N_A_SEPARE, N_B_SEPARE)
    lx, ly = np.broadcast_to(boite, 2)
    modeles = ["brownien", "gaz"] if modele == "les-deux" else [modele]
    if p is None:
        p = P if modele == "brownien" else P_GAZ
    if d is None and "brownien" in modeles:
        if "gaz" in modeles:
            print("Mesure du coefficient de diffusion effectif du gaz (quelques secondes)...")
            d, _, _ = measure_diffusion_gaz((n_a + n_b) / (lx * ly), rng)
            print(f"  D_eff = {d:.1f} µm²/s, utilisé pour le modèle brownien")
        else:
            d = D

    # Même état initial pour les deux modèles ; le gaz reçoit en plus masses et vitesses
    positions, labels = init_particles(n_a, n_b, boite, rng, mode=mode)
    etats = {}
    for m in modeles:
        etats[m] = {"positions": positions.copy(), "labels": labels.copy()}
        if m == "gaz":
            etats[m]["masses"] = init_masses(labels)
            etats[m]["vitesses"] = init_velocities(etats[m]["masses"], K_B_T, rng)
    parametres = {"gaz": f"modèle gaz : k_B·T = {K_B_T:g} u·µm²/s², a = {RAYON_PARTICULE:g} µm, "
                         f"dt = {DT_GAZ:g} s, R_action = {R_C:g} µm, p = {p:g}"}
    if "brownien" in modeles:  # d n'est défini que si le modèle brownien est affiché
        parametres["brownien"] = f"modèle brownien : D = {d:.1f} µm²/s, dt = {DT:g} s, r_c = {R_C:g} µm, p = {p:g}"
    pas_de_temps = {"brownien": DT, "gaz": DT_GAZ}

    # Boîte carrée : modèles côte à côte ; boîte allongée : l'un au-dessus de l'autre
    cote_a_cote = lx / ly < 1.5
    n_lignes, n_colonnes = (1, len(modeles)) if cote_a_cote else (len(modeles), 1)
    largeur = 6.5 * max(1, lx / ly) ** 0.5
    fig, axes = plt.subplots(n_lignes, n_colonnes, squeeze=False,
                             figsize=(largeur * n_colonnes, 5.5 * n_lignes))
    axes = dict(zip(modeles, axes.ravel()))
    nuages = {}
    for m, ax in axes.items():
        nuages[m] = {espece: ax.scatter([], [], s=8, color=COULEURS_ESPECES[espece], label=NOMS_ESPECES[espece])
                     for espece in (A, B, C)}
        ax.set_xlim(0, lx)
        ax.set_ylim(0, ly)
        ax.set_aspect("equal")
        ax.set_xlabel("x (µm)")
        ax.set_ylabel("y (µm)")
    list(axes.values())[-1].legend(title="Espèce", loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.suptitle(f"A + B → C, init {mode}, N_A = {n_a}, N_B = {n_b}, SEED = {SEED}", fontsize=11)

    def mise_a_jour(image):
        """Avance chaque modèle de PAS_PAR_IMAGE pas (sauf à la 1re image : état initial) et redessine."""
        for m, e in etats.items():
            if image > 0:
                for _ in range(PAS_PAR_IMAGE):
                    if m == "brownien":
                        e["positions"] = step(e["positions"], d, DT, boite, rng)
                        e["positions"], e["labels"], _ = reaction_step(e["positions"], e["labels"], R_C, p, rng)
                    else:
                        (e["positions"], e["vitesses"], e["masses"], e["labels"], _, _) = step_gaz_reaction(
                            e["positions"], e["vitesses"], e["masses"], e["labels"], DT_GAZ, boite,
                            RAYON_PARTICULE, R_C, p, rng)
            n_a_m, n_b_m, n_c_m = count_species(e["labels"])
            for espece, nuage in nuages[m].items():
                nuage.set_offsets(e["positions"][e["labels"] == espece])
            t_image = image * PAS_PAR_IMAGE * pas_de_temps[m]
            axes[m].set_title(f"t = {t_image:.1f} s — A = {n_a_m}, B = {n_b_m}, C = {n_c_m}\n{parametres[m]}",
                              fontsize=9)

    n_images = n_steps // PAS_PAR_IMAGE + 1
    animation = FuncAnimation(fig, mise_a_jour, frames=n_images, interval=30, repeat=False)
    if video is None:
        plt.show()
    else:
        animation.save(video, fps=30, dpi=100)
        print(f"Vidéo enregistrée : {video} ({n_images} images, {n_steps * DT:g} s simulées)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulation SPARC de la réaction A + B → C.")
    parser.add_argument("--convergence", action="store_true",
                        help="lance l'étude de convergence en dt et en N (issue #9, une quinzaine de minutes)")
    parser.add_argument("--diffusion", action="store_true",
                        help="lance l'étude de l'écart à l'action de masse en fonction de D puis de p "
                             "(une vingtaine de minutes)")
    parser.add_argument("--couche2", action="store_true",
                        help="simulation de référence de la couche 2 (réactifs séparés) et profils de concentration")
    parser.add_argument("--gaz", nargs="?", const="uniforme", choices=("uniforme", "separe"),
                        help="modèle 2 (gaz avec chocs élastiques) : « uniforme » (défaut) = réactifs mélangés, "
                             "comparaison à la théorie des collisions ; « separe » = réactifs séparés comparés "
                             "aux réactifs mélangés dans la même boîte, profils de concentration")
    parser.add_argument("--comparaison", action="store_true",
                        help="compare le modèle brownien et le modèle gaz (D_eff du gaz, k ajusté, réactifs "
                             "mélangés et séparés ; quelques minutes)")
    parser.add_argument("--animation", choices=("uniforme", "separe"),
                        help="anime la simulation en direct, avec A et B mélangés ou séparés")
    parser.add_argument("--modele", choices=("brownien", "gaz", "les-deux"), default="brownien",
                        help="avec --animation : modèle affiché ; « les-deux » = brownien et gaz côte à côte, "
                             "mêmes positions initiales (défaut : brownien)")
    parser.add_argument("--p", type=float,
                        help=f"avec --animation : probabilité de réaction par pas (défaut : {P} pour le brownien "
                             f"seul, {P_GAZ} pour le gaz et les deux modèles)")
    parser.add_argument("--D", type=float,
                        help="avec --animation : coefficient de diffusion du brownien en µm²/s (défaut : "
                             f"{D} seul, D_eff mesuré du gaz avec --modele les-deux)")
    parser.add_argument("--pas", type=int, default=N_STEPS,
                        help=f"nombre de pas de temps de l'animation (défaut : {N_STEPS})")
    parser.add_argument("--video", metavar="FICHIER",
                        help="avec --animation : enregistre la vidéo (.mp4 ou .gif) au lieu d'ouvrir une fenêtre")
    arguments = parser.parse_args()
    if arguments.animation:
        animate(arguments.animation, arguments.pas, arguments.video, arguments.modele, arguments.p, arguments.D)
    elif arguments.couche2:
        check_layer2()
    elif arguments.gaz == "uniforme":
        check_gaz()
    elif arguments.gaz == "separe":
        check_gaz_separe()
    elif arguments.comparaison:
        compare_models()
    elif arguments.convergence:
        convergence_study()
    elif arguments.diffusion:
        diffusion_study()
    else:
        check_layer1()
