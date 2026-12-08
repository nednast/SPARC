"""
Paramètres globaux de la simulation SPARC.

Unités utilisées dans tout le projet (cohérence dimensionnelle) :
- longueur : micromètre (µm)
- temps    : seconde (s)
- coefficient de diffusion D : µm²/s

Toute nouvelle constante doit être ajoutée ici, avec son unité en commentaire.
"""

# Graine du générateur aléatoire : tous les tirages passent par
# numpy.random.default_rng(SEED) pour que les résultats soient reproductibles.
SEED = 42

# Codes des espèces, stockés dans le tableau `labels`
A = 0
B = 1
C = 2
NOMS_ESPECES = {A: "A", B: "B", C: "C"}
COULEURS_ESPECES = {A: "tab:blue", B: "tab:red", C: "tab:green"}  # identiques sur toutes les figures

# Boîte de simulation
L = 100.0  # côté de la boîte carrée (µm)
L_SEPARE = (300.0, 100.0)  # boîte rectangulaire (Lx, Ly) de la couche 2, réactifs séparés (µm) :
                           # A dans la moitié gauche, B dans la moitié droite (150 x 100 µm chacune)
N_A_SEPARE = 750  # [A]₀ = 750 / (150·100) = 0.05 µm⁻², comme la couche 1
N_B_SEPARE = 375  # [B]₀ = 0.025 µm⁻². Il faut [A]₀ ≠ [B]₀ : avec des concentrations égales (et le même D),
                  # le front reste immobile au centre (Gálfi & Rácz, 1988, voir theory.front_position)
N_STEPS_SEPARE = 25000  # pas de temps de la couche 2 (sans unité) : 250 s simulées, le temps que
                        # sqrt(4·D·t) = 100 µm reste inférieur à la distance du centre aux parois (150 µm)
PAS_PROFIL = 500        # profils de concentration calculés tous les 500 pas (5 s)
N_BINS = 60             # tranches en x pour les profils (sans unité) : largeur 300 / 60 = 5 µm, ≈ 25 A
                        # par tranche au départ. Nombre pair : le bord x = Lx/2 tombe entre deux tranches

# Populations initiales (nombre de particules, sans unité)
N_A = 500
N_B = 500

# Diffusion et discrétisation en temps
D = 10.0      # coefficient de diffusion (µm²/s), ordre de grandeur d'une protéine en solution
DT = 0.01     # pas de temps (s) ; déplacement typique par axe et par pas : sqrt(2*D*DT) ≈ 0.45 µm
N_STEPS = 5000  # nombre de pas de temps (sans unité) ; durée simulée = N_STEPS * DT = 50 s

# Réaction
R_C = 2.0  # rayon de réaction (µm) : une paire A-B à distance < R_C peut réagir.
           # Doit rester nettement supérieur au déplacement relatif d'une paire par pas,
           # sqrt(2 * 2*D*DT) ≈ 0.9 µm, sinon des particules « se croisent » sans être détectées.
           # Valeur provisoire, à ajuster avec p (issues #6 et #8).
P = 0.001  # probabilité de réaction d'une paire A-B en collision, par pas de temps (sans unité).
           # Attention : p est défini « par pas », donc le taux de réaction réel dépend de DT.
           # Pour comparer plusieurs DT (issue #9), il faudra garder p / DT constant.

# Animation : python src/run_simulation.py --animation uniforme|separe
PAS_PAR_IMAGE = 10  # pas de temps simulés entre deux images (sans unité) : une image = 10·DT = 0.1 s simulée

# Étude de convergence (issue #9) : python src/run_simulation.py --convergence
FACTEURS_DT = (1, 2, 4)             # pas testés : dt = DT / facteur, avec p / dt constant (même k)
N_RUNS_DT = 10                      # simulations indépendantes par valeur de dt
N_TOTAUX = (200, 500, 1000, 2000)   # N = N_A + N_B testés (N_A = N_B), à concentration initiale
                                    # constante : la boîte est agrandie avec N
N_RUNS_N = (40, 20, 10, 10)         # simulations indépendantes pour chaque N : plus pour les
                                    # petits N, plus bruités et moins coûteux

# Étude de la limitation par la diffusion : python src/run_simulation.py --diffusion
VALEURS_D = (2.5, 5.0, 10.0, 20.0, 40.0)  # coefficients de diffusion testés (µm²/s), p, dt et k fixés.
                                          # Pour D = 40, déplacement relatif d'une paire par pas
                                          # sqrt(4·D·DT) ≈ 1.3 µm : encore inférieur à R_C
N_TOTAL_D = 10000   # N = N_A + N_B (N_A = N_B) à la concentration de référence (0.05 µm⁻²) :
                    # boîte de 316 µm, effet de bord faible (≈ 0.5 %)
N_RUNS_D = 10       # simulations indépendantes par valeur de D (et par couple (D, p) ci-dessous)
FACTEURS_P = (0.5, 1, 2, 4)  # 2e partie : p = P·facteur pendant N_STEPS / facteur pas, donc k·t_final
                             # constant (même avancement prédit). N_STEPS / facteur doit être entier
VALEURS_D_P = (10.0, 40.0)   # coefficients de diffusion (µm²/s) pour lesquels on fait varier p

# Modèle 2 : gaz avec chocs élastiques (src/gaz.py)
# Unités réduites pour la masse : 1 u = masse d'une particule A (unité arbitraire, sans valeur en kg).
# L'énergie s'exprime alors en u·µm²/s², et k_B·T aussi (on ne manipule que le produit k_B·T).
M_A = 1.0     # masse d'une particule A (u)
M_B = 1.0     # masse d'une particule B (u) ; m_C = m_A + m_B est calculée lors de la réaction
K_B_T = 100.0  # énergie thermique k_B·T (u·µm²/s²). Écart-type de chaque composante de vitesse :
               # sqrt(k_B·T / m) = 10 µm/s pour m = 1 u ; vitesse moyenne en 2D sqrt(π·k_B·T / (2m)) ≈ 12.5 µm/s
DT_GAZ = 0.01  # pas de temps du modèle gaz (s) : déplacement typique par pas ≈ 12.5 · 0.01 ≈ 0.13 µm,
               # à garder petit devant le rayon des particules (chocs, étape suivante)
RAYON_PARTICULE = 0.5  # rayon d'une particule du gaz (µm) : deux particules se touchent à distance 2a = 1 µm.
                       # Le déplacement relatif d'une paire par pas (≈ 0.18 µm en moyenne) reste petit
                       # devant 2a : une paire ne peut pas se traverser sans être détectée.
                       # Fraction de surface occupée avec 1000 particules dans 100 x 100 µm : ≈ 8 %
# Réaction dans le modèle gaz : rayon d'action R_C (le même que pour le modèle brownien), qui doit
# être >= 2·RAYON_PARTICULE, sinon A et B rebondiraient l'un sur l'autre avant de pouvoir réagir.
P_GAZ = 1.0     # probabilité de réaction par pas d'une paire A-B à distance < R_C (sans unité).
                # 1 : règle du cahier des charges, toute paire qui entre dans le rayon d'action réagit
N_STEPS_GAZ = 300  # pas de la simulation de référence du gaz (3 s simulées) : avec p = 1, le temps
                   # de demi-réaction 1 / (k·[A]₀) vaut environ 0.3 s (k ≈ 71 µm²/s, voir theory.py)
N_STEPS_GAZ_SEPARE = 5000  # pas de la simulation du gaz à réactifs séparés (50 s simulées), dans la boîte
                           # L_SEPARE avec N_A_SEPARE et N_B_SEPARE (comme la couche 2) : la réaction n'a
                           # lieu qu'à l'interface, elle est limitée par le transport et beaucoup plus lente

# Comparaison brownien / gaz : python src/run_simulation.py --comparaison
N_MSD = 10000      # particules (sans unité) pour mesurer le coefficient de diffusion effectif du gaz
DUREE_MSD = 30.0   # durée de la mesure (s) : grande devant le temps entre deux chocs (≈ 0.5 à 1 s). À 0.0375 µm⁻²,
                   # 10 s ne suffisaient pas tout à fait : <r²> était encore un peu courbé
P_COMPARAISON = ((0.001, 5000), (1.0, 300))  # couples (p, nombre de pas) en réactifs mélangés :
                                             # p = 0.001 limité par la réaction, p = 1 limité par le transport
N_RUNS_COMPARAISON = 5  # simulations indépendantes par modèle et par cas
# Exposant de croissance N_C ∝ t^α aux temps longs, réactifs séparés : boîte allongée pour que, pendant
# toute la simulation, ni l'épuisement de B ni les parois n'interviennent (sqrt(4·D_eff·t) ≈ 220 µm
# à 150 s, contre 600 µm du centre aux parois)
L_LONG = (1200.0, 100.0)   # boîte (Lx, Ly) en µm
N_A_LONG = 3000            # [A]₀ = 3000 / (600·100) = 0.05 µm⁻², comme la couche 2
N_B_LONG = 1500            # [B]₀ = 0.025 µm⁻²
N_STEPS_LONG = 15000       # 150 s simulées
N_RUNS_LONG = 2            # simulations par modèle (≈ 30 s de calcul chacune)
FENETRES_ALPHA = ((1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (75, 150))  # fenêtres (s)
