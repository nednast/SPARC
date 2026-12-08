# SPARC — Simulation stochastique d'une réaction A + B → C par particules

Projet de **Modélisation mathématique** — BUT 3 Informatique, année universitaire 2026-2027.

> **État du projet :** en cours de développement. Les sections marquées *(à compléter)* seront renseignées au fur et à mesure de l'avancement (voir les issues GitHub).

---

## Sommaire

1. [Présentation](#1-présentation)
2. [Modèle](#2-modèle)
3. [Structure du dépôt](#3-structure-du-dépôt)
4. [Installation](#4-installation)
5. [Lancement](#5-lancement)
6. [Reproductibilité](#6-reproductibilité)
7. [Unités et paramètres](#7-unités-et-paramètres)
8. [Figures du rapport](#8-figures-du-rapport)
9. [Validation](#9-validation)
10. [Usage de l'IA générative](#10-usage-de-lia-générative)
11. [Équipe](#11-équipe)
12. [Références](#12-références)

---

## 1. Présentation

Ce projet modélise une **réaction chimique bimoléculaire** à l'échelle des particules individuelles. Deux espèces, A et B, se déplacent par marche aléatoire (diffusion brownienne) dans une boîte bidimensionnelle. Lorsqu'une particule A et une particule B se rencontrent, elles peuvent réagir pour former une particule C.

**Question étudiée :** dans quelles conditions une description microscopique et stochastique (particules individuelles) retrouve-t-elle les lois macroscopiques déterministes (loi d'action de masse, équations de réaction-diffusion), et que se passe-t-il quand ces conditions ne sont plus réunies (faible nombre de particules, réactifs initialement séparés, réactions non linéaires) ?

En complément du modèle brownien, un **second modèle microscopique** a été ajouté à la demande de l'enseignant : un **gaz de particules avec chocs élastiques** (mouvement balistique entre les chocs, réaction par fusion qui conserve la quantité de mouvement). Les deux modèles sont comparés dans les mêmes conditions (voir [Modèle 2](#modèle-2--gaz-avec-chocs-élastiques)).

---

## 2. Modèle

Le projet est construit en quatre couches successives, chacune s'appuyant sur la précédente.

### Couche 1 — Réaction en milieu homogène

- N_A particules A et N_B particules B sont réparties uniformément dans une boîte carrée de côté L.
- À chaque pas de temps dt, chaque particule effectue un déplacement gaussien :

  Δx = √(2·D·dt) · ξ,  ξ ~ 𝒩(0, 1) (indépendamment selon x et y)

- Les parois sont **réfléchissantes** : une particule qui sortirait du domaine est renvoyée symétriquement à l'intérieur.
- Une paire (A, B) dont la distance est inférieure au rayon de réaction r_c réagit avec une probabilité p : les deux particules sont retirées et une particule C est créée à leur position moyenne. Chaque particule ne peut réagir qu'une seule fois par pas de temps.
- Les populations obtenues sont comparées à la **loi d'action de masse** en champ moyen :

  d[A]/dt = d[B]/dt = −k·[A]·[B],  d[C]/dt = +k·[A]·[B]

  résolue numériquement avec `scipy.integrate.solve_ivp`. La constante k est reliée aux paramètres microscopiques (p, r_c, D, dt).

### Couche 2 — Réactifs initialement séparés

- A est placé dans la partie gauche d'une boîte rectangulaire, B dans la partie droite.
- Une zone de réaction se forme à l'interface. On mesure les profils de concentration le long de x et la position du front au cours du temps.
- Les résultats sont confrontés aux lois d'échelle du front de Gálfi et Rácz (1988). Avec le même D pour A et B, le front (là où [A] = [B]) se déplace en **√t** et non à vitesse constante : x_f − x₀ = √(4Dt) · erfinv(([A]₀ − [B]₀)/([A]₀ + [B]₀)) (`theory.front_position`). Il reste **immobile si [A]₀ = [B]₀** : c'est pourquoi la couche 2 utilise [A]₀ = 0.05 µm⁻² et [B]₀ = 0.025 µm⁻² (`N_A_SEPARE`, `N_B_SEPARE`), A et B étant en contact au milieu de la boîte dès t = 0.
- Vérification préliminaire (4 simulations, 300 × 100 µm, hors dépôt) : à t = 250 s, x_f − x₀ = +32 ± 3 µm mesuré pour +30.5 µm prédit ; avec [A]₀ = [B]₀, le front reste au centre à ±3 µm près.

### Couche 3 — Réactions autocatalytique et réversible

- Autocatalyse : C + A → 2A (constante k₂).
- Réaction inverse : C → A + B (probabilité de dissociation par pas de temps, constante k_rev).
- Exploration systématique de l'espace des paramètres (k₂, k_rev) : stabilisation, extinction, oscillations éventuelles.
- Invariant : les trois réactions (A + B → C, C + A → 2A, C → A + B) laissent toutes **N_A + N_C constant**. A ne peut donc jamais dépasser N_A + N_C initial : l'autocatalyse ne « fait » pas de A, elle convertit C en A. Cet invariant sert de test de conservation pour la couche 3.
- Front de Fisher-KPP : c'est **l'autocatalyse** qui produit un front à vitesse constante. Des A placés au bord d'une région remplie de C la convertissent : front de vitesse v = 2√(k₂·D·[C]₀) (Fisher, 1937 ; Kolmogorov, Petrovsky, Piskunov, 1937). Il faudra pour cela une initialisation contenant des C.

### Couche 4 — Stochastique vs déterministe

- Comparaison du comportement à petit N (20 à 50 particules : fluctuations importantes, extinction possible d'une espèce) et à grand N (plusieurs milliers : convergence vers la solution déterministe).

### Modèle 2 — Gaz avec chocs élastiques

Version supplémentaire demandée par l'enseignant (le modèle brownien ci-dessus reste la référence). Code : `src/gaz.py`.

- **État :** en plus des positions et des espèces, chaque particule a une **masse** (unités réduites : 1 u = masse de A ; m_A = m_B = 1 u, m_C = m_A + m_B) et une **vitesse** (µm/s). Les particules sont des disques de rayon a.
- **Température :** les vitesses initiales suivent la loi de **Maxwell-Boltzmann** : chaque composante est tirée selon 𝒩(0, √(k_B·T/m)). On ne manipule que le produit k_B·T (u·µm²/s²). En 2D, l'énergie cinétique moyenne par particule vaut k_B·T.
- **Mouvement :** balistique entre les chocs, x(t + dt) = x(t) + v·dt.
- **Parois :** réflexion spéculaire, la composante normale de la vitesse change de signe. L'énergie cinétique est conservée, la quantité de mouvement ne l'est pas. Les parois agissent sur le centre des particules.
- **Chocs élastiques** entre deux particules dont les centres sont à moins de 2a (toutes les paires, sauf A-B qui réagit) : seules les composantes des vitesses selon l'axe n des centres changent,

  v_i' = v_i − 2·m_j/(m_i + m_j)·u·n,  v_j' = v_j + 2·m_i/(m_i + m_j)·u·n,  u = (v_i − v_j)·n,

  ce qui conserve la quantité de mouvement et l'énergie cinétique. Le choc n'est appliqué que si les particules se rapprochent (u > 0). Avec un pas de temps fixe, une paire est détectée avec un léger recouvrement : les deux disques sont écartés le long de n jusqu'à 2a, sans déplacer le centre de masse de la paire.
- **Réaction A + B → C** pour une paire à distance < R_action (le même rayon r_c que le modèle brownien, avec r_c ≥ 2a), avec la probabilité p par pas (p = 1 : règle du cahier des charges). Choc totalement inélastique : m_C = m_A + m_B, v_C = (m_A·v_A + m_B·v_B)/m_C (quantité de mouvement conservée), C placé au barycentre. L'énergie cinétique perdue, ½·μ·|v_A − v_B|² avec μ = m_A·m_B/m_C, est comptabilisée : le gaz **se refroidit** au cours de la réaction.
- **Détection des paires** (chocs et réaction) : la grille de cellules de `detect_collisions`, coût à peu près proportionnel à N. Un pas avec 10 000 particules prend environ 6 ms.
- **Théorie :**
  - p = 1, théorie des collisions en 2D : k = 2·R_action·√(π·k_B·T/(2μ)) (`theory.collision_rate_constant`) ;
  - p petit, régime limité par la réaction : k = p·π·(R_action² − 4a²)/dt (`theory.rate_constant_gaz`). Deux particules ne peuvent pas être à moins de 2a l'une de l'autre : seule la couronne 2a < d < R_action peut réagir, contre tout le disque πR² dans le modèle brownien.
- **Correspondance avec le modèle brownien :** on mesure le coefficient de diffusion effectif D_eff du gaz sans réaction (pente de ⟨r²⟩ = 4·D_eff·t aux temps longs) et on l'utilise comme D du modèle brownien. Aux grandes échelles, les deux modèles transportent alors la matière à la même vitesse.

---

## 3. Structure du dépôt

```
SPARC/
├── README.md              # ce fichier
├── requirements.txt       # dépendances Python
├── .gitignore
├── src/
│   ├── config.py          # paramètres globaux et graine aléatoire (SEED)
│   ├── particles.py       # initialisation des particules, déplacement brownien, conditions aux limites
│   ├── reactions.py       # détection des collisions et règles de réaction
│   ├── gaz.py             # modèle 2 : vitesses, masses, chocs élastiques, réaction par fusion
│   ├── theory.py          # équations différentielles de champ moyen (solve_ivp), formules théoriques
│   ├── analysis.py        # comptage des espèces, profils de densité, suivi du front, tracés
│   └── run_simulation.py  # point d'entrée : boucle temporelle et sauvegarde des résultats
├── figures/               # figures générées (PNG/PDF) destinées au rapport
├── resultats/             # sorties numériques (CSV) — régénérées par les scripts, non versionnées
└── report/                # sources LaTeX du rapport
```

---

## 4. Installation

### Prérequis

- Python ≥ 3.10
- Git

### Dépendances

| Bibliothèque | Usage |
|---|---|
| `numpy` | tableaux, tirages aléatoires, calcul vectorisé des distances |
| `scipy` | résolution des équations différentielles (`solve_ivp`) |
| `matplotlib` | figures et animations |

Conformément aux consignes, aucune bibliothèque spécialisée (moteur physique, code de dynamique moléculaire, etc.) n'est utilisée : le modèle (déplacement, conditions aux limites, réactions, schéma en temps) est entièrement écrit par le groupe.

### Mise en place de l'environnement

```bash
git clone https://github.com/nednast/SPARC.git
cd SPARC
python -m venv venv
```

Activation de l'environnement virtuel :

```bash
# Windows (PowerShell)
venv\Scripts\Activate.ps1

# Windows (cmd)
venv\Scripts\activate.bat

# Linux / macOS
source venv/bin/activate
```

Installation des dépendances :

```bash
pip install -r requirements.txt
```

Vérification :

```bash
python -c "import numpy, scipy, matplotlib; print('OK')"
```

---

## 5. Lancement

Toutes les commandes sont exécutées depuis la racine du dépôt, environnement activé.

```bash
python src/run_simulation.py
```

Pour l'instant (issue #8), ce script lance la simulation avec réaction A + B → C sur 5000 pas (50 s simulées), puis :

- vérifie le confinement des particules dans la boîte et la conservation de la matière (N_A + N_C et N_B + N_C constants) ;
- affiche les populations à t = 0, 3 et 50 s ;
- enregistre l'historique des populations dans `resultats/populations_couche1.csv` ;
- compare les populations à la loi d'action de masse (k = p·π·r_c²/dt, résolue par `solve_ivp`) et enregistre `figures/fig_populations_couche1.png` ;
- sauvegarde trois instantanés dans `figures/` ;
- compare le déplacement quadratique moyen sans réaction à la valeur théorique 4·D·t.

Durée : environ 8 s.

Les fonctions de `src/theory.py` se testent seules (comparaison de `solve_ivp` à la solution exacte, conservation, correction de bord de k vérifiée par tirage aléatoire) :

```bash
python src/theory.py
```

Étude de convergence (issue #9) :

```bash
python src/run_simulation.py --convergence
```

- **en dt** : dt = 0.01, 0.005 et 0.0025 s, avec p/dt constant pour garder le même k, 10 simulations indépendantes par valeur ;
- **en N** : N = N_A + N_B = 200, 500, 1000 et 2000 (N_A = N_B), à concentration initiale constante (0.05 µm⁻²), la boîte étant agrandie avec N ; 40, 20, 10 et 10 simulations respectivement ;
- écrit `resultats/convergence_dt.csv`, `resultats/convergence_N.csv`, `figures/fig_convergence_dt.png` et `figures/fig_convergence_N.png`. Les paramètres de l'étude sont dans `src/config.py` (`FACTEURS_DT`, `N_RUNS_DT`, `N_TOTAUX`, `N_RUNS_N`).

Étude de la limitation par la diffusion :

```bash
python src/run_simulation.py --diffusion
```

- D = 2.5, 5, 10, 20 et 40 µm²/s, à p, dt et donc k fixés : la loi d'action de masse prédit la même évolution pour tous les D ;
- N = N_A + N_B = 10 000 à la concentration de référence (L = 316 µm, effet de bord ≈ 0.5 %), 10 simulations par D ;
- N_A est comparé à la loi d'action de masse **corrigée du bord** (k × `border_factor`), pour isoler l'effet de la diffusion ;
- puis, pour D = 10 et 40 µm²/s, variation de p (× 0.5, 1, 2, 4) à k·t_final constant : la simulation dure N_STEPS / facteur pas, si bien que la loi d'action de masse prédit le même N_A final pour tous les p ;
- écrit `resultats/diffusion.csv`, `figures/fig_diffusion.png` et `resultats/diffusion_p.csv`. Paramètres dans `src/config.py` (`VALEURS_D`, `N_TOTAL_D`, `N_RUNS_D`, `FACTEURS_P`, `VALEURS_D_P`).

Couche 2, réactifs séparés (issue #11) :

```bash
python src/run_simulation.py --couche2
```

- N_A_SEPARE = 750 A dans la moitié gauche, N_B_SEPARE = 375 B dans la moitié droite d'une boîte de 300 × 100 µm, 25 000 pas (250 s simulées) ;
- tous les 500 pas (5 s), `compute_density_profile` découpe la boîte en N_BINS = 60 tranches de 5 µm et donne les concentrations [A], [B], [C] (µm⁻²) dans chaque tranche ;
- vérifie que le profil initial est une marche d'escalier ([A] = 0.05 µm⁻² à gauche et 0 à droite, [B] = 0.025 µm⁻² à droite et 0 à gauche) et que chaque profil intégré redonne exactement les effectifs ;
- enregistre les profils à t = 0, 50, 100 et 250 s dans `figures/tmp_profils_couche2.png`.

Animation de la simulation (en direct, ou enregistrée en vidéo pour la soutenance) :

```bash
python src/run_simulation.py --animation uniforme                 # couche 1 : A et B mélangés, boîte 100 x 100 µm
python src/run_simulation.py --animation separe --pas 25000       # couche 2 : A à gauche, B à droite, boîte 300 x 100 µm
python src/run_simulation.py --animation separe --pas 25000 --video figures/tmp_animation_separe.mp4
```

- sans `--video`, une fenêtre s'ouvre et la simulation avance pendant l'affichage, `PAS_PAR_IMAGE` = 10 pas (0.1 s simulée) par image. On ferme la fenêtre pour arrêter ;
- `--pas` donne le nombre de pas simulés, par défaut `N_STEPS` = 5000 (50 s). En mode `separe`, le front ne se déplace que d'environ 30 µm en 250 s (25 000 pas) ;
- `--video` enregistre l'animation au lieu de l'afficher : un `.mp4` nécessite [ffmpeg](https://ffmpeg.org/) installé, un `.gif` fonctionne partout. Un nom en `figures/tmp_*` reste hors de git ;
- les autres paramètres (D, dt, r_c, p, N_A, N_B, SEED) sont ceux de `src/config.py`. La fenêtre utilise le backend Tk de matplotlib, fourni avec Python (sous Linux : paquet `python3-tk` si besoin).

#### Modèle 2 : gaz avec chocs élastiques

Tests unitaires du module (Maxwell-Boltzmann, parois, chocs calculés à la main, thermalisation, fréquence des chocs, réaction calculée à la main) :

```bash
python src/gaz.py
```

Simulation de référence, réactifs mélangés :

```bash
python src/run_simulation.py --gaz
```

- N_A = N_B = 500, boîte 100 × 100 µm, k_B·T = 100 u·µm²/s², a = 0.5 µm, R_action = r_c = 2 µm, p = 1, 300 pas (3 s simulées) ;
- vérifie le confinement, la conservation de la matière et de la masse, et le **bilan d'énergie** (énergie cinétique + énergie dissipée par les réactions = énergie initiale) ;
- compare N_A(t) à la théorie des collisions, avec k(t) calculé à partir de la température mesurée des réactifs ;
- écrit `resultats/populations_gaz.csv`, `resultats/energie_gaz.csv` (k_B·T, énergie, énergie dissipée, k au cours du temps) et `figures/tmp_populations_gaz.png`.

Réactifs séparés, comparés aux réactifs mélangés dans la même boîte :

```bash
python src/run_simulation.py --gaz separe
```

- boîte 300 × 100 µm, N_A = 750 (moitié gauche) et N_B = 375 (moitié droite), comme la couche 2 ; mêmes nombres et même graine en version mélangée ; 5000 pas (50 s) ;
- écrit `resultats/populations_gaz_separe.csv`, `resultats/populations_gaz_melange_rect.csv`, `figures/tmp_comparaison_C_gaz.png` (N_C(t) des deux conditions initiales) et `figures/tmp_profils_gaz_separe.png` (profils de concentration à t = 0, 5, 20 et 50 s).

Comparaison du modèle brownien et du modèle gaz :

```bash
python src/run_simulation.py --comparaison
```

- mesure D_eff du gaz à 0.1 µm⁻² (réactifs mélangés) et à 0.0375 µm⁻² (réactifs séparés) : 10 000 particules, 30 s, pente de ⟨r²⟩ sur la 2e moitié ; figure `figures/tmp_msd_gaz.png` ;
- réactifs mélangés, p = 0.001 (5000 pas) et p = 1 (300 pas) : 5 simulations par modèle ; k ajusté sur chaque simulation par une droite 1/N_A = 1/N_A(0) + (k/L²)·t (`analysis.fit_rate_constant`), comparé à la théorie de chaque modèle ;
- réactifs séparés, p = 1, 50 s : N_C(t) des deux modèles et exposant α de N_C ∝ t^α, ajusté entre 2 et 20 s ;
- réactifs séparés aux temps longs : boîte allongée 1200 × 100 µm (N_A = 3000, N_B = 1500, mêmes concentrations que la couche 2, pour que ni l'épuisement de B ni les parois n'interviennent), 150 s, 2 simulations par modèle ; exposant local α ajusté sur des fenêtres qui doublent de durée (1–2 s, 2–4 s, …, 64–128 s, 75–150 s) ;
- écrit `resultats/diffusion_gaz.csv`, `resultats/comparaison_modeles.csv`, `resultats/exposant_separes.csv`, `figures/tmp_comparaison_modeles_*.png` et `figures/tmp_exposant_separes.png`. Paramètres dans `src/config.py` (`N_MSD`, `DUREE_MSD`, `P_COMPARAISON`, `N_RUNS_COMPARAISON`, `L_LONG`, `N_A_LONG`, `N_B_LONG`, `N_STEPS_LONG`, `N_RUNS_LONG`, `FENETRES_ALPHA`).

Animation en temps réel du modèle gaz, ou des deux modèles côte à côte :

```bash
python src/run_simulation.py --animation uniforme --modele gaz
python src/run_simulation.py --animation separe --modele les-deux
python src/run_simulation.py --animation uniforme --modele les-deux --p 0.001
python src/run_simulation.py --animation separe --modele les-deux --pas 5000 --video figures/tmp_animation_comparaison.gif
```

- `--modele` : `brownien` (défaut, comportement d'origine), `gaz` ou `les-deux`. Avec `les-deux`, les deux modèles partent des **mêmes positions initiales**, avec les mêmes r_c, p et dt : côte à côte pour la boîte carrée, l'un au-dessus de l'autre pour la boîte 300 × 100 µm ;
- `--p` : probabilité de réaction par pas. Défaut : 0.001 pour le brownien seul, 1 pour le gaz et pour les deux modèles ;
- `--D` : coefficient de diffusion du modèle brownien (µm²/s). Avec `les-deux`, il vaut par défaut le D_eff du gaz, mesuré à la même densité avant l'ouverture de la fenêtre (environ 5 s d'attente) ; `--D 30` (boîte carrée) ou `--D 83` (boîte 300 × 100 µm) évite cette mesure.

*(à compléter : options de ligne de commande, choix de la couche à simuler, scripts de génération de chaque figure)*

### Temps d'exécution typique

*(à compléter après mesure, en précisant la machine utilisée)*

| Simulation | Paramètres | Durée |
|---|---|---|
| Couche 1, configuration de référence (`python src/run_simulation.py`) | N_A = N_B = 500, 5000 pas | ≈ 8 s |
| Études de convergence (`--convergence`) | voir ci-dessus | ≈ 13 min |
| — une simulation, N = 200 / 500 / 1000 / 2000 (dt = 0.01 s) | 5000 pas | 0.3 / 1.2 / 5.8 / 27.8 s |
| — une simulation, N = 1000, dt = 0.005 / 0.0025 s | 10 000 / 20 000 pas | 11.6 / 23.3 s |
| Étude de la diffusion (`--diffusion`), avec la grille de cellules | N = 10 000 ; 5 valeurs de D × 10 simulations (5000 pas), puis 8 couples (D, p) × 10 simulations (1250 à 10 000 pas) | ≈ 18 min 20 s (≈ 8.8 s par simulation de 5000 pas), mesuré sous Linux, Python 3.14, AMD Ryzen 7 5700U |
| Vidéo de l'animation (`--animation separe --video ….mp4`) | N_A = N_B = 500 (ancienne initialisation par tiers), 3000 pas (301 images) | ≈ 35 s, mesuré sous Linux, Python 3.14, AMD Ryzen 7 5700U |
| Couche 2, profils de concentration (`--couche2`) | N_A = 750, N_B = 375, 25 000 pas, profils tous les 500 pas | ≈ 17 s, mesuré sous Linux, Python 3.14, AMD Ryzen 7 5700U |
| Couche 2, front de réaction | *à définir* | *à mesurer* |
| Tests du modèle gaz (`python src/gaz.py`) | dont 5000 pas avec chocs, N = 1000 | ≈ 5 s, mesuré sous Windows 11, Python 3.13, Intel Core Ultra 5 235 |
| Modèle gaz, réactifs mélangés (`--gaz`) | N_A = N_B = 500, 300 pas | ≈ 0.2 s, même machine |
| Modèle gaz, réactifs séparés et mélangés (`--gaz separe`) | N_A = 750, N_B = 375, 2 × 5000 pas | ≈ 6 s, même machine |
| Comparaison brownien / gaz (`--comparaison`) | 2 mesures de D_eff (N = 10 000, 30 s), 3 cas × 2 modèles × 5 simulations, puis boîte allongée (N = 4500, 15 000 pas) × 2 modèles × 2 simulations | ≈ 4 min (242 s), même machine |

Temps mesurés sous Windows 11, Python 3.14 *(à compléter : processeur de la machine)*, avec l'ancienne détection naïve des collisions, dont le coût par pas croît comme N_A × N_B. Depuis, `detect_collisions` utilise une grille de cellules de côté r_c (coût à peu près proportionnel à N) et donne exactement les mêmes paires : les résultats sont inchangés, les durées sont plus courtes *(à re-mesurer)*.

---

## 6. Reproductibilité

- Tous les tirages aléatoires passent par un unique générateur `numpy.random.default_rng(SEED)`, avec `SEED = 42` défini dans `src/config.py`. Aucun appel à l'aléatoire global de NumPy (`np.random.rand`, etc.) n'est utilisé.
- Les historiques de populations sont sauvegardés dans `resultats/` au format CSV (colonnes `t (s), N_A, N_B, N_C, c_A, c_B, c_C`, concentrations en µm⁻², paramètres de la simulation en en-tête) afin de pouvoir refaire les analyses sans relancer les simulations. Lecture : `load_populations(nom)` dans `src/analysis.py`. Ces fichiers ne sont pas versionnés : ils sont régénérés par `python src/run_simulation.py`.
- Les paramètres exacts de chaque figure du rapport sont listés à la [section 8](#8-figures-du-rapport).

---

## 7. Unités et paramètres

Unités retenues dans tout le code (définies dans `src/config.py`) : **longueur en micromètres (µm), temps en secondes (s)**. Le coefficient de diffusion D s'exprime donc en µm²/s.

| Symbole | Signification | Unité | Valeur actuelle |
|---|---|---|---|
| L | côté de la boîte | µm | 100 |
| N_A, N_B | nombres initiaux de particules A et B | — | 500, 500 |
| D | coefficient de diffusion | µm²/s | 10 |
| dt | pas de temps | s | 0.01 |
| n_steps | nombre de pas de temps (durée simulée = n_steps · dt) | — | 5000 (50 s) |
| r_c | rayon de réaction | µm | 2 (provisoire) |
| p | probabilité de réaction d'une paire en collision, par pas de temps | — | 0.001 |
| k | constante de vitesse macroscopique (2D), k = p·π·r_c²/dt | µm²/s | 1.257 |
| k₂ | constante de la réaction autocatalytique | µm²/s | *(issue #14)* |
| k_rev | constante de la réaction inverse | 1/s | *(issue #15)* |
| SEED | graine du générateur aléatoire | — | 42 |

Paramètres du modèle 2 (gaz). La masse est en unités réduites u (1 u = masse d'une particule A), l'énergie en u·µm²/s².

| Symbole | Signification | Unité | Valeur actuelle |
|---|---|---|---|
| m_A, m_B | masses des particules A et B (m_C = m_A + m_B) | u | 1, 1 |
| k_B·T | énergie thermique (écart-type de chaque composante de vitesse : √(k_B·T/m) = 10 µm/s) | u·µm²/s² | 100 |
| a | rayon des particules (contact à 2a) | µm | 0.5 |
| R_action | rayon d'action de la réaction (= r_c du modèle brownien) | µm | 2 |
| p | probabilité de réaction par pas d'une paire à distance < R_action | — | 1 |
| dt | pas de temps (déplacement moyen par pas ≈ 0.13 µm, petit devant 2a) | s | 0.01 |
| n_steps | pas de la simulation de référence (mélangés / séparés) | — | 300 (3 s) / 5000 (50 s) |
| k | p = 1 : 2·R·√(π·k_B·T/(2μ)) ; p petit : p·π·(R² − 4a²)/dt | µm²/s | 70.9 ; 0.942 pour p = 0.001 |
| D_eff | coefficient de diffusion effectif mesuré, à 0.1 / 0.0375 µm⁻² (± 5 % d'une mesure à l'autre, voir section 9) | µm²/s | 30.0 / 82.7 |

---

## 8. Figures du rapport

*(à compléter au fur et à mesure)* — pour chaque figure : commande exacte et paramètres utilisés.

| Figure | Description | Commande | Paramètres |
|---|---|---|---|
| 1 | Configuration initiale (couche 1) | | |
| 2 | Populations A, B, C : simulation vs loi d'action de masse (`fig_populations_couche1.png`) | `python src/run_simulation.py` | N_A = N_B = 500, L = 100 µm, D = 10 µm²/s, dt = 0.01 s, 5000 pas, r_c = 2 µm, p = 0.001, k = 1.257 µm²/s, SEED = 42 |
| 3 | Convergence en dt (`fig_convergence_dt.png`) | `python src/run_simulation.py --convergence` | N_A = N_B = 500, L = 100 µm, D = 10 µm²/s, r_c = 2 µm, dt = 0.01 / 0.005 / 0.0025 s avec p = 0.001 / 0.0005 / 0.00025 (k = 1.257 µm²/s), 50 s simulées, 10 simulations par dt, SEED = 42 |
| 4 | Convergence en N (`fig_convergence_N.png`) | `python src/run_simulation.py --convergence` | N = N_A + N_B = 200 / 500 / 1000 / 2000, [A]₀ = [B]₀ = 0.05 µm⁻² (L = 44.7 / 70.7 / 100 / 141.4 µm), D = 10 µm²/s, dt = 0.01 s, r_c = 2 µm, p = 0.001, 50 s simulées, 40 / 20 / 10 / 10 simulations, SEED = 42 |
| 5 | Limitation par la diffusion (`fig_diffusion.png`) | `python src/run_simulation.py --diffusion` | D = 2.5 / 5 / 10 / 20 / 40 µm²/s, N_A = N_B = 5000, L = 316 µm, dt = 0.01 s, r_c = 2 µm, p = 0.001, k = 1.257 µm²/s, 50 s simulées, 10 simulations par D, SEED = 42 |
| *(à numéroter)* | Modèle gaz : populations vs théorie des collisions (brouillon `tmp_populations_gaz.png`) | `python src/run_simulation.py --gaz` | N_A = N_B = 500, L = 100 µm, k_B·T = 100 u·µm²/s², m_A = m_B = 1 u, a = 0.5 µm, R_action = 2 µm, p = 1, dt = 0.01 s, 300 pas, SEED = 42 |
| *(à numéroter)* | Modèle gaz : N_C(t), réactifs mélangés vs séparés (brouillon `tmp_comparaison_C_gaz.png`) | `python src/run_simulation.py --gaz separe` | N_A = 750, N_B = 375, 300 × 100 µm, k_B·T = 100 u·µm²/s², a = 0.5 µm, R_action = 2 µm, p = 1, dt = 0.01 s, 5000 pas, SEED = 42 |
| *(à numéroter)* | Modèle gaz : profils de concentration, réactifs séparés (brouillon `tmp_profils_gaz_separe.png`) | `python src/run_simulation.py --gaz separe` | mêmes paramètres, tranches de 5 µm, t = 0 / 5 / 20 / 50 s |
| *(à numéroter)* | Déplacement quadratique moyen du gaz, mesure de D_eff (brouillon `tmp_msd_gaz.png`) | `python src/run_simulation.py --comparaison` | N = 10 000, densités 0.1 et 0.0375 µm⁻², k_B·T = 100 u·µm²/s², a = 0.5 µm, dt = 0.01 s, 10 s après 2 s de mise en équilibre, SEED = 42 |
| *(à numéroter)* | Brownien vs gaz, réactifs mélangés (brouillons `tmp_comparaison_modeles_melanges_p=0.001.png`, `…_p=1.png`) | `python src/run_simulation.py --comparaison` | N_A = N_B = 500, L = 100 µm, r_c = 2 µm, dt = 0.01 s, D_brownien = D_eff = 30.0 µm²/s, p = 0.001 (50 s) et p = 1 (3 s), moyenne de 5 simulations par modèle, SEED = 42 |
| *(à numéroter)* | Brownien vs gaz, réactifs séparés (brouillon `tmp_comparaison_modeles_separes.png`) | `python src/run_simulation.py --comparaison` | N_A = 750, N_B = 375, 300 × 100 µm, r_c = 2 µm, p = 1, dt = 0.01 s, D_brownien = D_eff = 82.7 µm²/s, 50 s, moyenne de 5 simulations par modèle, SEED = 42 |
| *(à numéroter)* | Exposant local α de N_C ∝ t^α, réactifs séparés (brouillon `tmp_exposant_separes.png`) | `python src/run_simulation.py --comparaison` | N_A = 3000, N_B = 1500, 1200 × 100 µm, r_c = 2 µm, p = 1, dt = 0.01 s, D_brownien = D_eff = 82.7 µm²/s, 150 s, moyenne de 2 simulations par modèle, fenêtres de 1–2 s à 75–150 s, SEED = 42 |
| … | | | |

Les figures du modèle gaz sont encore des brouillons (`tmp_*`, ignorés par git) : à renommer en `fig_*` dans le code une fois choisies pour le rapport.

---

## 9. Validation

Critères quantitatifs retenus (détaillés dans le rapport) :

- **Invariants :** conservation de la matière (N_A + N_C et N_B + N_C constants pour A + B → C), aucune particule hors du domaine — écarts mesurés à chaque pas.
- **Sensibilité à la discrétisation :** stabilité des résultats lorsque dt diminue (dt, dt/2, dt/4) et lorsque N augmente.
- **Comparaison à la théorie :** loi d'action de masse (couche 1), lois de réaction-diffusion pour le front (couche 2), convergence en N vers le champ moyen (couche 4).
- **Cohérence dimensionnelle :** unités de toutes les grandeurs et vérification des ordres de grandeur.

### Résultats de l'étude de convergence (couche 1, issue #9)

Écart relatif de N_A à la loi d'action de masse, (N_A simulé − N_A théorique) / N_A théorique : moyenne sur les simulations ± écart-type de la moyenne. « Écart final » : à t = 50 s. « Écart quadratique » : racine de la moyenne dans le temps des écarts au carré (biais + fluctuations), moyennée sur les simulations. « Bord prédit » : écart attendu si l'on remplace k par k × `border_factor(r_c, L)`.

| Étude | Valeur | Simulations | Écart final | Bord prédit | Écart quadratique |
|---|---|---|---|---|---|
| dt (N = 1000) | 0.01 s | 10 | +0.3 % ± 1.8 % | +1.3 % | 3.7 % |
| | 0.005 s | 10 | +0.5 % ± 1.9 % | +1.3 % | 5.4 % |
| | 0.0025 s | 10 | +2.3 % ± 1.6 % | +1.3 % | 3.3 % |
| N (dt = 0.01 s) | 200 | 40 | +5.1 % ± 2.1 % | +2.9 % | 9.2 % ± 0.7 % |
| | 500 | 20 | +3.9 % ± 1.3 % | +1.8 % | 5.2 % ± 0.7 % |
| | 1000 | 10 | +3.0 % ± 1.9 % | +1.3 % | 4.8 % ± 0.7 % |
| | 2000 | 10 | +5.4 % ± 0.9 % | +0.9 % | 3.7 % ± 0.6 % |

Données brutes : `resultats/convergence_dt.csv` et `resultats/convergence_N.csv`.

La correction de bord n'explique pas tout l'écart : il reste environ +2 à +4 % au-delà du « bord prédit » pour tous les N (pour N = 2000 : +5.4 % ± 0.9 % mesuré contre +0.9 % prédit). Ce reste ne diminue pas avec N : c'est un biais du modèle, pas du bruit. L'étude en D ci-dessous montre qu'il vient en grande partie de la limitation par la diffusion.

### Limitation par la diffusion

Écart relatif de N_A à la loi d'action de masse **corrigée du bord** (k × `border_factor`), mêmes définitions que ci-dessus. N = 10 000 (L = 316 µm, facteur de bord 0.9946), p, dt et k fixés : la loi d'action de masse prédit la même évolution pour tous les D.

| D (µm²/s) | Simulations | Écart final | Écart quadratique |
|---|---|---|---|
| 2.5 | 10 | +8.3 % ± 0.6 % | 5.5 % ± 0.3 % |
| 5 | 10 | +4.8 % ± 0.6 % | 3.1 % ± 0.3 % |
| 10 | 10 | +2.6 % ± 0.3 % | 1.7 % ± 0.2 % |
| 20 | 10 | +1.9 % ± 0.5 % | 1.8 % ± 0.3 % |
| 40 | 10 | +1.7 % ± 0.7 % | 1.5 % ± 0.4 % |

Interprétation : `rate_constant` suppose une répartition uniforme des particules. Quand une paire A-B proche réagit, elle disparaît ; si la diffusion est lente, les voisins ne sont pas remplacés assez vite, il y a moins de paires à distance < r_c que prévu, et la réaction est plus lente que la loi d'action de masse (N_A simulé au-dessus de la théorie). C'est le régime limité par la diffusion décrit par Smoluchowski. De D = 2.5 à 10 µm²/s, l'écart est divisé par environ 2 à chaque doublement de D, comme attendu pour cet effet. Au-delà de D = 10 µm²/s, il diminue moins vite que 1/D (+1.9 % et +1.7 % pour une référence ∝ 1/D à +1.0 % et +0.5 %, soit 1.7 à 1.9 écart-type).

Variation de p à k·t_final constant (même avancement final prédit, N_A théorique final = 1212 dans tous les cas), mêmes N, L et définitions :

| D (µm²/s) | p | Durée simulée | p/D (s/µm²) | Simulations | Écart final |
|---|---|---|---|---|---|
| 10 | 0.0005 | 100 s | 5·10⁻⁵ | 10 | +2.0 % ± 0.5 % |
| 10 | 0.001 | 50 s | 1·10⁻⁴ | 10 | +2.1 % ± 0.4 % |
| 10 | 0.002 | 25 s | 2·10⁻⁴ | 10 | +4.6 % ± 0.5 % |
| 10 | 0.004 | 12.5 s | 4·10⁻⁴ | 10 | +7.8 % ± 0.6 % |
| 40 | 0.0005 | 100 s | 1.25·10⁻⁵ | 10 | +1.5 % ± 0.6 % |
| 40 | 0.001 | 50 s | 2.5·10⁻⁵ | 10 | +0.1 % ± 0.6 % |
| 40 | 0.002 | 25 s | 5·10⁻⁵ | 10 | +1.6 % ± 0.4 % |
| 40 | 0.004 | 12.5 s | 1·10⁻⁴ | 10 | +1.8 % ± 0.6 % |

- À p/D égal, l'écart est le même à D = 10 et à D = 40 µm²/s, à moins d'un écart-type : +2.0 % et +1.6 % pour p/D = 5·10⁻⁵, +2.1 % et +1.8 % pour p/D = 10⁻⁴. L'écart est donc piloté par p/D, c'est-à-dire par le rapport entre la vitesse de réaction k et la diffusion, comme attendu pour la limitation par la diffusion.
- L'écart croît nettement avec p/D au-delà de 10⁻⁴ (+4.6 % puis +7.8 %). En dessous, il reste entre 0 et 2 %, avec une incertitude de ±0.4 à ±0.6 % par point.
- Question ouverte : l'écart s'annule-t-il quand p/D → 0 ? Une droite ajustée sur les 13 points des deux tableaux (pondérée par les incertitudes) donne une ordonnée à l'origine de +0.7 % ± 0.2 %. Cela peut venir d'un petit biais indépendant de p et de D, ou simplement d'une dépendance en p/D qui n'est pas linéaire (D·t varie aussi d'un point à l'autre). Cette précision ne permet pas de trancher *(à vérifier : plus de simulations aux petits p/D)*.

Pour la configuration de référence (D = 10 µm²/s), l'écart dû à la diffusion (+2.6 % ± 0.3 %) est du même ordre que celui dû au bord (+1.3 % pour L = 100 µm).

Données brutes : `resultats/diffusion.csv` et `resultats/diffusion_p.csv`. Figure : `figures/fig_diffusion.png` (étude en D seulement).

### Modèle 2 (gaz) : vérifications

Tests de `python src/gaz.py` et de `--gaz` / `--gaz separe` (SEED = 42) :

| Vérification | Attendu | Mesuré |
|---|---|---|
| Maxwell-Boltzmann, 10 000 particules : k_B·T mesuré | 100 (± 1 % de bruit statistique) | 101.05 (écart 1.05 %) |
| Vitesse moyenne | √(π·k_B·T/(2m)) = 12.53 µm/s | 12.61 µm/s (écart 0.6 %) |
| Parois seules, 5000 pas : énergie cinétique | conservée | écart relatif 0 ; quantité de mouvement non conservée, comme prévu |
| Choc frontal, masses 1 et 2, cible immobile | v' = −10/3 et +20/3 µm/s | identique |
| Choc oblique, masses 1 et 3 | quantité de mouvement, énergie et composantes tangentielles conservées | écarts 9·10⁻¹⁶ et 3·10⁻¹⁴ |
| Thermalisation (masses 1 et 2, départ à vitesse de norme unique) : E_c(A)/E_c(B) | 1 (équipartition), départ 0.50 | 1.006 |
| idem : ⟨v⁴⟩/⟨v²⟩² | 2 (Maxwell en 2D), départ 1.00 | 1.985 |
| idem : énergie totale après 5000 pas | conservée | écart relatif 9·10⁻¹⁵ |
| Fréquence des chocs, N = 1000 | 1772 /s (gaz dilué) | 1922 /s (rapport 1.08 ; un gaz à 8 % de surface occupée choque plus souvent qu'un gaz dilué) |
| Réaction calculée à la main (masses 1 et 2) | C en (1, 0), v_C = (2, 2), 51 u·µm²/s² dissipés | identique |
| Conservation N_A + N_C, N_B + N_C, masse totale (`--gaz`, `--gaz separe`) | écart 0 | 0 |
| Bilan d'énergie : E_c + énergie dissipée = E_c(0) | écart 0 | ≤ 1.4·10⁻¹⁵ |

Observations (`--gaz`, p = 1) :

- **Refroidissement :** 54 % de l'énergie cinétique est dissipée en 3 s ; k_B·T des réactifs passe de 99 à 62 u·µm²/s², donc k(T) de 70.5 à 55.9 µm²/s.
- **Écart au champ moyen :** même avec k(T) calculé à partir de la température mesurée, la simulation réagit 10 à 25 % moins vite que la théorie des collisions (écart quadratique de 20 % sur N_A). Ce n'est dû ni à dt (même écart à dt/4), ni à la loi des vitesses (même écart avec ⟨|v_rel|⟩ mesuré sur les réactifs restants), ni aux chocs élastiques (l'écart existe aussi sans chocs). Autour d'un A, la densité de B qui se dirigent vers lui à une distance de R à 1.5R n'est que 0.75 à 0.95 fois la densité moyenne : A et B voisins sont anti-corrélés, alors que la loi d'action de masse suppose des positions indépendantes *(référence bibliographique à trouver)*.
- **Premier pas :** les paires placées à distance < R_action dès t = 0 réagissent toutes au premier pas (174 réactions sur 500 A). La comparaison à la théorie commence donc à t = dt.
- **Réactifs séparés :** aucune réaction au premier pas ; N_C = 11 / 120 / 291 à t = 1 / 10 / 50 s, contre 284 / 374 / 375 en mélangés (réaction terminée vers 5 s).

### Comparaison brownien / gaz

`python src/run_simulation.py --comparaison`, 5 simulations par modèle et par cas. D du brownien = D_eff mesuré du gaz (30 s de mesure) : 30.0 µm²/s à 0.1 µm⁻², 82.7 µm²/s à 0.0375 µm⁻².

| Cas | Modèle | k ajusté (µm²/s) | Théorie (µm²/s) | Rapport |
|---|---|---|---|---|
| Mélangés, p = 0.001 | brownien | 1.27 ± 0.05 | 1.24 (p·π·r_c²/dt × bord) | 1.03 |
| | gaz | 0.961 ± 0.034 | 0.927 (p·π·(R² − 4a²)/dt × bord) | 1.04 |
| Mélangés, p = 1 | brownien | 82 ± 12 | pas de formule (limité par la diffusion) | — |
| | gaz | 42.5 ± 2.1 | 70.9 (théorie des collisions à T initiale) | 0.60 |

| Réactifs séparés (300 × 100 µm), p = 1 | N_C(1 s) | N_C(10 s) | N_C(50 s) | Exposant α (N_C ∝ t^α, 2 à 20 s) |
|---|---|---|---|---|
| brownien | 35 | 106 | 243 | 0.50 |
| gaz | 12 | 114 | 294 | 0.78 |

Exposant local α aux temps longs : boîte allongée 1200 × 100 µm, N_A = 3000, N_B = 1500, 150 s, moyenne de 2 simulations par modèle. À la fin, 29 % (brownien) et 40 % (gaz) des B sont consommés, et √(4·D_eff·t) ≈ 220 µm reste loin des parois (600 µm du centre).

| Fenêtre (s) | 1–2 | 2–4 | 4–8 | 8–16 | 16–32 | 32–64 | 64–128 | 75–150 |
|---|---|---|---|---|---|---|---|---|
| α brownien | 0.63 | 0.59 | 0.45 | 0.57 | 0.47 | 0.56 | 0.52 | 0.50 |
| α gaz | 1.26 | 0.88 | 0.78 | 0.72 | 0.62 | 0.62 | 0.58 | 0.54 |

- **Régime limité par la réaction (p petit) :** chaque modèle suit sa propre loi d'action de masse à 4 % près. Le gaz réagit 24 % moins vite que le brownien (rapport 0.76), comme prévu : seule la couronne 2a < d < R peut réagir, soit (R² − 4a²)/R² = 3/4 de la surface.
- **Régime limité par le transport (p = 1) :** les deux modèles s'écartent de la loi d'action de masse à k constant (diffusion pour le brownien ; refroidissement et anti-corrélations A-B pour le gaz). Ce k ajusté est une moyenne sur une courbe qui n'est pas une droite.
- **Réactifs séparés :** le brownien suit N_C ∝ √t dès les premières secondes, cohérent avec Gálfi et Rácz. Ses valeurs de α oscillent entre 0.45 et 0.63 d'une fenêtre à l'autre, ce qui donne une idée du bruit statistique (± 0.07 environ). Celui du gaz part de 1.26 (régime balistique au tout début : N_C ∝ t ou plus vite) et **décroît régulièrement vers 1/2** : 0.54 sur la dernière fenêtre, dans la dispersion du brownien. Le gaz rejoint donc la loi diffusive aux temps longs, mais lentement : il faut environ 100 s, alors que le temps moyen entre deux chocs n'est que d'environ 1 s. Cette lenteur n'est pas expliquée par le seul passage du balistique au diffusif *(pistes non vérifiées : refroidissement local à l'interface, accumulation de C plus lourds, densité différente du côté A et du côté B)*.
- **Incertitude sur D_eff :** à 0.0375 µm⁻², une mesure sur 10 s donnait 79.5 µm²/s, deux mesures sur 30 s avec des tirages différents donnent 78.1 et 82.7 µm²/s (pentes locales stables entre 5 et 30 s, 77 à 79 µm²/s dans l'une d'elles) : D_eff est connu à environ ± 5 %.
- **Limites :** D_eff est mesuré sans réaction, alors que la réaction refroidit le gaz et crée des C plus lourds ; 5 simulations seulement (± 15 % sur k du brownien à p = 1), 2 pour l'exposant aux temps longs.

Données brutes : `resultats/comparaison_modeles.csv`, `resultats/diffusion_gaz.csv`, `resultats/exposant_separes.csv`.

---

## 10. Usage de l'IA générative

Des outils d'IA générative sont utilisés comme aide (relecture, explication de notions, suggestions de code). Tout le code et tout le contenu du rapport sont compris, vérifiés et justifiés par les membres du groupe. Le détail des outils et de leurs usages figure dans une section dédiée du rapport.

---

## 11. Équipe

| Membre | Rôle principal |
|---|---|
| Anastasia Nediak | *(à compléter)* |
| *(à compléter)* | *(à compléter)* |
| *(à compléter)* | *(à compléter)* |

Le tableau détaillé de répartition des tâches figure en annexe du rapport.

---

## 12. Références

- M. von Smoluchowski, « Versuch einer mathematischen Theorie der Koagulationskinetik kolloider Lösungen », *Zeitschrift für physikalische Chemie*, 92, 129–168, 1917.
- R. A. Fisher, « The wave of advance of advantageous genes », *Annals of Eugenics*, 7, 355–369, 1937.
- A. Kolmogorov, I. Petrovsky, N. Piskunov, « Étude de l'équation de la diffusion avec croissance de la quantité de matière et son application à un problème biologique », *Bulletin de l'Université d'État de Moscou*, Série internationale, Section A, 1, 1937.
- L. Gálfi, Z. Rácz, « Properties of the reaction front in an A + B → C type reaction-diffusion process », *Physical Review A*, 38, 3151–3154, 1988.
- D. T. Gillespie, « Exact stochastic simulation of coupled chemical reactions », *The Journal of Physical Chemistry*, 81, 2340–2361, 1977.

*(liste à compléter)*
