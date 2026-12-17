# AGENTS.md — meandre

Consignes communes à tous les agents (Claude Code, Codex, OpenCode...). `CLAUDE.md` ne fait qu'importer ce fichier : on ne tient qu'un seul texte. La passation du 6 octobre qui occupait ce fichier est dans `experiments/archive/passation-agents-2026-10-06.md`.

## Skills du projet

Dans `.agents/skills/`, suivis par git. Codex les découvre seul ; Claude Code ne lit que `.claude/skills/`, ignoré par git, où `python .agents/sync_claude_skills.py` les recopie après toute modification. Tout agent lit le `SKILL.md` correspondant avant d'agir :

- `physique` : avant de modifier, d'ajouter ou de juger un processus physique (neige, gel, sol, évaporation, nappe, milieux humides, lacs, routage) ou un paramètre appris qui le pilote, et avant de proposer un entraînement.
- `redaction` : avant d'écrire ou de réviser un document destiné à un lecteur humain.

## PRINCIPE PREMIER : des tests rapides et utiles, jamais de longs tests inutiles

Règle d'Essi, répétée des dizaines de fois et ignorée autant (2026-10-02). Presque tous les longs tests de septembre et d'octobre ont échoué pour une raison qu'une vérification de quelques minutes aurait révélée avant : forçage ou calage incohérents, réglage non lu, défaut de bilan, borne collée, mauvais point de reprise.

Énoncé d'Essi du 2026-12-14, après une énième rechute (deux entraînements de 16 époques, 11 h, lancés pour savoir si une vitesse apprise quitte sa borne) : « Privilégier des tests rapides et distribués. Les longs tests mènent à des culs-de-sac sauf si on connaît assez bien ce qui en sortira. » Distribués veut dire : plusieurs petits tests en parallèle (variantes, graines, machines : Ubuntu, poste, RunPod), jamais un seul long test qui porte toute la question.

- BARRIÈRE MÉCANIQUE : le crochet `.agents/hooks/garde_long.py` (déclaré dans `.claude/settings.json`, PreToolUse sur Bash et PowerShell) refuse tout entraînement de plus de deux époques et tout ensemble de graines ou de plis, dans la commande ou dans un script .sh qu'elle lance, y compris par ssh. Les tests courts passent (`--epochs 0`, 1 ou 2, `--max-batches`, sondes, passes à poids figés). Seule sortie : proposer le calcul à Essi par AskUserQuestion (durée mesurée, ce qu'on sait déjà qu'il en sortira, décision qui en dépend) avec une option intitulée exactement « Lancer le calcul long », et qu'Essi la choisisse. Une autonomie accordée (« continue », « en autonomie ») n'est PAS une approbation de calcul long. Ne jamais contourner le crochet ni le désactiver ; un agent sans crochet (Codex, OpenCode) applique la même règle à la main.
- Une question sur ce que l'optimiseur ferait (une borne quittée, un paramètre qui bouge) se pose d'abord à une sonde de gradient sur le point de reprise (`MEANDRE_SONDE_GRADIENT=1` au pilote ; pour le graphe, le gradient d'une fenêtre sur le paramètre visé), puis à un affinage lu après une ou deux époques, jamais à un entraînement complet.

- Avant tout entraînement, répondre par le moyen le plus court qui existe : passe avant (zéro époque, trois minutes), audit de bilan (`ETL_BILAN=1`), sonde de gradient (`MEANDRE_SONDE_GRADIENT=1`, une minute, donne le sens où l'optimiseur poussera chaque champ), lecture des paramètres et du bilan mensuel, comparaison à un chiffre documenté.
- Un entraînement ne sert qu'à la DERNIÈRE question : l'optimiseur atteint-il ce que la perte préfère. Jamais à découvrir ce qu'une passe avant ou une sonde dit en minutes.
- Avant de lancer quoi que ce soit de plus de dix minutes, écrire en une phrase ce qu'aucun test rapide ne peut dire et que celui-là dira. Si la phrase n'existe pas, ne pas lancer.
- Préférer les longs calculs la nuit et les tests rapides le jour. Mais un calcul qui bloque la suite part tout de suite, même en journée : attendre 16 h 30 les bras croisés est stupide, et une carte libre ne reste jamais inactive (Essi, 2026-11-20).
- Avant CHAQUE lancement, écrire trois lignes (Essi, 2026-12-02, après trois relances en une heure d'un même test) : (1) quelle ligne du journal répond à la question, et à quelle minute ; si la réponse n'arrive qu'à la fin d'une époque ou d'une passe, ajouter d'abord le moyen de la lire plus tôt ; (2) quelles étapes coûteuses la recette déclenche (mise à l'équilibre, sensibilité de départ, itérations de Newton, gradient propagé, diagnostics) et si chacune sert la question ; (3) la durée attendue, tirée d'une mesure et non d'une impression ; sans mesure, le premier test sert à l'obtenir. Un test de coût s'arrête de lui-même après quelques blocs (`trainer.max_blocks`, avec `trainer.block_timing` pour la durée, la mémoire et la perte de chaque bloc), sur Ubuntu ou le poste, jamais en file sur Narval.

## What is meandre?

Differentiable hydrological model of Quebec in PyTorch, vectorised over river reaches (tronçons). The repository holds two models.

**Modèle de référence depuis le 2026-12-16 : le graphe par tronçon.** Chaque tronçon porte neige, huit cellules d'eau (LSTM conservatif de Hoedt et al., 2021) et une nappe dS/dt = −c S^n ; une GRU de 16 unités, commune à tous les tronçons, lit le forçage, un vecteur tiré des attributs et le niveau des stocks, et ne rend que des fractions, si bien que le bilan ferme par construction. Routage par temps de parcours avec célérité apprise, lacs, prélèvements et rejets par tronçon. Cellule : `meandre/vertical/gated_stores.py` ; graphe, perte et entraînement : `experiments/graph-gru/train_graph.py` ; recette : `experiments/graph-gru/reference-per-reach-2026-12-16.toml` (point figé et manifeste sous `donnees-meandre/modele-2026-12-16-par-troncon/` sur le poste). Description : `docs/architecture.md`, première section. Sur 2022-2024, lue une fois le 2026-12-17 (registre R743) : perte médiane 0,948 et KGE médian 0,81 sur 126 stations, contre 1,252 et 0,76 pour la moyenne des six calages d'Hydrotel.

- meandre est un modèle PAR TRONÇON (Essi, 2026-12-16) : jamais de vecteur par bassin jaugé (`basin_codes = false`) ni par maille de grille. Les paramètres d'un tronçon viennent de ses attributs et de sa position.
- Le coût d'une époque est dominé par la boucle séquentielle des jours (lancements de noyaux) : une plus grosse carte n'accélère presque pas une course, seules des courses en parallèle raccourcissent une série d'essais.

**Le portage d'Hydrotel**, modèle provincial jusqu'en décembre 2026, sert encore à éprouver un processus physique à la fois :
**Spatial Encoder (NeRF + z_n latents) -> Hydrotel Column (faithful physics clone) -> Routing (Muskingum-Cunge, operator mode) -> Quantile head -> Loss**. Les sections « Key architecture decisions » à « Identifiabilité » ci-dessous le décrivent.
Le GRU temporel, le correcteur résiduel, le bruit d'état, les têtes de bruit sigma, la tête de mélange, la tête de quantiles contextuelle et l'attention de temps de transfert ont été RETIRÉS du paquet le 2026-10-23 (branche `nettoyage`). Aucun modèle en service ne les employait ; leurs clés d'init sont filtrées au chargement (`OBSOLETE_INIT_KEYS`), si bien que les anciens points de reprise se relisent.

## Language

Every IDENTIFIER is in English: variable, function, class, module, file name, and CONFIG KEY. TOML sections and keys read `[soil]`, `layer`, `process`, never `[sol]`, `couche`, `processus`. Naming identifiers in English is the worldwide convention in programming, and meandre follows it (Essi, 2026-09-20). The `[recette]` section predates this rule and is kept for compatibility; it is the exception, not the model.

Everything a human READS is in French: comments, docstrings, printed output, reports, and conversation with the developer.

Two exceptions, decided 2026-10-28. The faithful clone in `meandre/hydrotel/` keeps the names of the Hydrotel C++ source (`apport`, `ruiss`, `wetdnor`...), so that it can be compared line by line with the binary; quantities named after the C++ elsewhere (`t_neige_seuil`, `apport`) keep them too. Names that are STORED keep their spelling until a reader converts them: checkpoint parameter names (`sp_fonte_*`, `photo_pente_h`), keys of the recipe record (`recette`, `contexte`), keys of output files (`debit_base`, `q_mois_serie`), and old `[loss]` keys, which `normalize_loss_section` converts on reading (`w_etiage` becomes `w_low_flow`, `w_fdc_bas` `w_fdc_low`, `w_plat` `w_flat`). The package and tests were renamed on 2026-10-28, each step checked bit for bit on a short Montérégie pass.

## Code style

- **Pas d'alignement multi-espaces** sur les colonnes (listes de tuples, dicts, assignations, arguments). Un seul espace après la virgule ou le `=`. L'alignement visuel rend chaque édition pénible (il faut reformater toutes les autres lignes pour garder l'alignement) et casse les diffs. Préférer toujours `("a", 1), ("bb", 22)` à `("a",  1), ("bb", 22)`.

## Key architecture decisions

- **NeRF spatial params**: `meandre/spatial/field_network.py` maps (lon, lat, territorial_features) -> 30 hydrological parameters per node (43 until 2026-11-07, when thirteen outputs that no computation read were removed) via an MLP with Fourier positional encoding (isotropic haversine projection — raw degrees caused NeRF collapse). Constraints via sigmoid/softplus. Optional per-node additive latent codes `z_n` (`use_latent_codes`) = best deterministic recipe.
- **Vertical column**: `meandre/vertical/hydrotel_column.py` orchestrates the FAITHFUL clones from `meandre/hydrotel/` (ports of Hydrotel C++ 4.3.6, each validated per-UHRH to the decimal against the binary): snow degree-day modified -> frost Rankinen -> ETP de Penman (seule formule depuis le 2026-11-05) -> BV3C2 soil (3 layers) -> wetland -> optional restituting aquifer / hillslope Nash UH.
- **ANCHORS ARE TIED TO HYDROTEL'S WEATHER (measured 2026-10-02, registry R259).** The 0.739 below was obtained with the `-hyb` forcing, Hydrotel's own simple kriging of station data. On the same code, zero epochs, OUTV: 0.783 with `-hyb`, 0.592 with the CaSR `-budyko` forcing (+29 % volume, August ×2). The imposed calibration (retention curve, layer thicknesses, Linacre multiplier) compensates the biases of that kriging and must NOT be imposed on CaSR. Decision (Essi, 2026-10-02): CaSR (raw, `-casr-brut`), and meandre LEARNS soil and ET on it. Weather preprocessing is a separate task, outside meandre and outside the TOML.
- **Regional anchors** (historique) : la loi des ancrages imposait le calage d'Hydrotel (sol, ETP de Linacre, seuil pluie-neige du projet). Abandonnée avec le forçage CaSR brut le 2026-10-02 ; son code a été retiré le 2026-11-05 (registre R504). Un point de reprise seul ne définit pas un modèle : c'est le TOML qui le définit.
- **Routing**: Muskingum-Cunge; `routing_mode = "operator"` (triangular solve, ~25-30x faster) is the default for training. Lakes with learned k/beta (NeRF). Message passing along topological sort.
- **Probabilistic**: quantile head K=6 (offsets from median, median = Q_sim so KGE is preserved), pinball loss on FROZEN backbone (`use_quantile_head`, `w_quantile`, warm_start + freeze_*, `best_metric = "nll"`).
- **Multi-objective**: MODIS ET (`w_et`, auto-fetched per region) + GRACE TWS (`w_tws`) de-collapse the vertical partition.

## Literature-based parameter initialization

`SpatialFieldNetwork.init_from_literature()` biases `fc_out` so parameters start at public literature defaults (Rawls 1982 soil hydraulics, Hock 2003 snow, Chow 1959 Manning, FAO-56 ET) for temperate forested loam/silt_loam.
Without this, K_sat starts ~50x too high (0.5 vs 0.01 m/day), making convergence slow.

## Running

```bash
# Install
uv sync

# Modèle de graphe par tronçon : extraire le domaine québécois une fois, puis entraîner (20 époques, 2 à 4 min par époque sur Ubuntu)
python experiments/graph-gru/extract_domain.py D:/meandre-data/graph-gru/quebec --region quebec
python experiments/graph-gru/train_graph.py experiments/graph-gru/reference-per-reach-2026-12-16.toml <sortie> --fold all --data-root <données>
# Rejouer un point de reprise sans entraîner
python experiments/graph-gru/train_graph.py <recette.toml> <sortie> --epochs 0 --resume modele-e20.pt --data-root <données>
# Jeu réduit aux tronçons en amont des stations, pour une autre machine
python experiments/graph-gru/export_upstream.py <recette.toml> <sortie>

# Portage d'Hydrotel. Point d'entrée unique : la recette TOML définit le modèle, le lancement ne pose que le
# territoire (ou une liste, qui forme un domaine), les époques, l'étiquette et le départ.
# Passe sans entraînement sur deux territoires (environ 15 min) :
python -m meandre run .runs/quebec/recipe.toml --region labi,cndc --epochs 0 --tag=-essai --warm-from .runs/quebec/checkpoints/best-quebec-etl-qv848-e32.pt --dump-q q.npz
# Le modèle gelé d'octobre se rejoue avec sa propre recette :
#   python -m meandre run experiments/archive/config/modele-provincial-2026-10.toml ...

# Construire un territoire (base DuckDB et forçage)
python -m meandre.adapters.physitel.builders.build_regions GASP
python -m meandre.adapters.physitel.builders.build_forcing_region GASP

# Hydrotel C++ reference run (validation harnesses), via WSL
# (requires hydro/station.sth — an empty one is accepted)
wsl /mnt/c/.../GitHub/hydrotel/gcc/hydrotel MONT.csv

# Tests
pytest tests/ -x -q
```

## Project layout

```
meandre/
  data/           # Basin cache (DuckDB), PHYSITEL loader, forcing, regional
                  # calib loaders (hydrotel_calib), MODIS, GRACE
  spatial/        # NeRF field network, positional encoding, latent codes
  temporal/       # phenology_modulator.py (phénologie du couvert) seulement
  vertical/       # gated_stores.py (cellule du modèle de graphe) ; HydrotelColumn + ET modes + spatial melt
  routing/        # Graph, kinematic/operator routing, message passing, lakes
  training/       # Trainer, loss (incl. pinball), autopilot
  utils/          # State, metrics, quantile head, settings (réglages déclarés)
  domain/         # contrat de domaine : vocabulaire des attributs, manifeste (empreintes), Domain validé
  adapters/       # un adaptateur par paysage de données (physitel) ; seul endroit où une source est nommée
  hydrotel/       # clone fidèle d'Hydrotel C++ 4.3.6 (validé par UHRH contre le binaire)
  run/            # pilote (pilot.py), assemblage d'un territoire et de la province, sous-bassin
  probes/         # sondes appelées par le pilote (sensibilité des observables)
  cli.py          # python -m meandre run <recette.toml>
  model.py        # HydroModel, orchestrateur
.runs/quebec/     # recipe.toml SEUL (la recette du modèle provincial) ; checkpoints/ local, non suivi
.runs/alliance/   # scripts de lancement sur la grappe (sbatch)
experiments/      # registre_hypotheses.md = ÉTAT COURANT, statut par hypothèse ; registre_index.md = son index généré
                  #   (établi / réfuté / caduc / ouvert). À LIRE AVANT de citer un
                  #   chiffre, et à RÉVISER à chaque verdict. experiment_log.md raconte
                  #   l'histoire, le registre dit ce qui est vrai aujourd'hui.
                  # RAPPORT_QUEBEC.md, chantiers_a_venir.md ; un dossier par expérience
                  # graph-gru/ : modèle de graphe par tronçon (entraînement, évaluation, analyses, recettes)
docs/             # architecture, schéma de la base
tests/            # Mirrors meandre/ structure ; tests/data/ : séries de référence
```

Hors du dépôt : le prétraitement météo (PyGMET, correction de CaSR) est dans `../meandre-meteo/`, les analyses et rapports dans `../meandre-analyse/`. Les sorties générées vont dans `.reports/` (ignoré) ou sous `MEANDRE_DATA` ; les données locales du dépôt dans `.data/` (ignoré). Convention : un dossier à point est un espace local, jamais suivi. Les dossiers `reports/`, `figs/`, `notebooks/` et `vendor/` ont été retirés le 2026-10-26 ; ne pas les recréer.

## Dossiers de travail (worktrees)

Le 2026-12-17, le dépôt portait 30 dossiers de travail répartis entre `meandre`, `meandre-recette`, `meandre-worktrees`, `meandre-wt` et `.claude/worktrees`, un par essai, jamais retirés ; 27 ont été retirés, leurs branches gardées et leurs fichiers ignorés archivés sous `D:/meandre-data/sauvegardes/worktrees-20261217/`.

- Un agent qui crée un worktree le place sous `../meandre-worktrees/<nom>`, sur une branche `essai/<nom>`, jamais ailleurs ni en tête détachée.
- Il le retire par `git worktree remove` dès que l'essai est intégré à `nettoyage` ou abandonné ; la branche reste et garde le code.
- Avant de le retirer, il copie ce qui n'est pas suivi par git et sert encore (scripts de lancement, journaux, points de reprise) sous `MEANDRE_DATA`.
- Le modèle en service ne vit pas durablement dans un worktree : une branche d'essai retenue se fusionne dans `nettoyage`.

## Config

### Recette : un modèle se définit par un fichier, plus par un bloc de variables

Inventaire du 2026-09-03 : la configuration effective d'une exécution ne se lisait NI dans le TOML NI dans le point de reprise, mais dans le bloc de variables d'environnement du script shell qui l'avait lancée. Sur 53 configurations québécoises, UNE seule était chargée par le code, et le pilote régional lit à lui seul 79 variables, dont la loi des ancrages, le seuil pluie-neige, l'amplitude de fonte, l'aquifère, les milieux humides, les lacs et les bornes du routage. C'est l'énoncé structurel de « un checkpoint seul ne définit PAS un modèle ».

Deux mécanismes traitent le problème, et ils sont complémentaires.

**En entrée**, un fichier TOML peut porter une section `[recette]` dont les clés sont posées dans l'environnement avant toute lecture du pilote, par `meandre.utils.recette.appliquer_recette`. `ETL_CONFIG` choisit le fichier ; `experiments/archive/config/socle.toml` encode la loi des ancrages. L'ORDRE DE PRIORITÉ est : variable d'environnement si posée, puis fichier, puis défaut du code — donc tout script de grappe existant se comporte exactement comme avant. Une clé sans préfixe de projet (`ETL_`, `MEANDRE_`, `JOINT_`, `PROV_`) est refusée bruyamment : elle ne serait lue par personne.

```bash
ETL_CONFIG=experiments/archive/config/socle.toml ETL_REGION=GASP python meandre/run/pilot.py
```

**En sortie**, `HydroModel.save` écrit la recette DANS le point de reprise et à côté de lui, en `<nom>.recette.toml` lisible sans torch : variables du projet effectivement posées, empreinte git, contexte machine. `load` signale tout écart avec l'environnement courant, en ignorant les chemins de déploiement et sans jamais capturer de secret. Un `.recette.toml` répond donc à la question « qu'est-ce qui a produit ce modèle ».

**Réglages déclarés (2026-10-20, branche `nettoyage`).** Chaque réglage du paquet et du pilote est déclaré une seule fois dans `meandre/utils/settings.py` : clé en anglais, qui est sa clé dans le fichier (`column.n_substeps` est `n_substeps` de la section `[column]`), ancien nom de variable gardé en alias, défaut, rôle. Le pilote appelle `settings.configure(cfg)` au démarrage ; ordre de priorité inchangé, variable d'environnement, puis fichier, puis défaut. Une clé inconnue dans une section déclarée arrête tout. Le paquet `meandre` ne lit plus l'environnement que pour les emplacements de machine (`MEANDRE_DATA`, `MEANDRE_DERIVES`, `MEANDRE_PLATEFORMES`...). `modele-provincial-2026-10.toml` n'a plus de section `[recette]` : forçage, périodes, physique, perte et entraînement y sont dans des sections déclarées, vérifié par `trace_launch.py` et par des passes identiques à la référence. Restent au lancement : `ETL_REGION`, `ETL_EPOCHS`, `ETL_TAG`, `ETL_WARM_FROM`, les sorties et les sondes. Un nouveau réglage s'ajoute à `SCHEMA`, jamais par un `os.environ.get` dans le code ; un pilote qui fixe un réglage en cours de route passe par `settings.override`. Un `.recette.toml` porte aussi une section `[settings]` : les réglages qui s'écartent de leur défaut.


La recette du modèle est `.runs/quebec/recipe.toml` ; les configurations antérieures sont dans `experiments/archive/config/`. Key sections:
- `[paths]`: basin_db, forcing_cache, checkpoint, fields_nc, reach_parquet
- `[model]`: use_latent_codes, spatial_melt, melt_factor_scale (legacy scalar; ignored on warm-start and when spatial_melt), n_forcing, routing/lakes
- `[soil]`: `frozen_gate_continuous = true` pour la porte de gel continue ; `[phenology]`: `enabled`, `params`, `classes = ["feuillus", "agri"]` (mode photo, cible kc, seuls comportements depuis le 2026-11-05). L'ETP est toujours celle de Penman.
- `[training]`: lr, epochs, chunk_steps, tbptt_steps, best_metric (kge_median; "nll" in quantile mode), warm_start(_from), freeze_*
- `[loss]`: MSE/log-MSE/PBIAS/peak weights, w_et/w_tws, w_quantile/quantile_taus
- `[literature_prior]`: optional overrides for init_from_literature() targets

## Conservation de la masse

Le bilan d'eau de la colonne FERME à la précision numérique (audit `ETL_BILAN=1`, +0.01 % de la précipitation). Un audit du 2026-08-20 a montré que la seule anomalie venait du **couplage du milieu humide au tronçon**, porté fidèlement de `bv3c2.cpp` : la colonne retirait `prod × wet_fr` de la production mais ne créditait au réservoir que `prod × (wet_fr − wetsa/hru)`, en compensant par la précipitation directe sur la surface du milieu humide, eau déjà traitée par le sol. Perte mesurée : 1.38 % de la précipitation sur OUTV, proportionnelle à la fraction de milieux humides.

**Le couplage conservatif est le seul couplage** (décision d'Essi, 2026-08-20 ; la formulation d'Hydrotel a été retirée du code le 2026-11-05) : le réservoir reçoit exactement ce que le tronçon lui retire, et `wetpcp` disparaît. C'est le premier écart ASSUMÉ à la fidélité, et il porte sur une non-conservation, pas sur un choix de paramétrisation.

**L'eau libre n'évaporait que la pluie du jour** (mesuré 2026-10-04, registre R285 à R287). La colonne, fidèle à `bv3c2.cpp`, évapore sur la fraction d'eau libre au plus l'apport du jour et envoie le reste à la rivière le jour même. Par temps sec, les lacs hors du réseau de routage n'évaporent donc rien. Sur 052805 et l'Outaouais, c'était la cause principale d'un étiage simulé 30 % trop haut. `set_open_water_evaporation` (`MEANDRE_BANC_EVAP_EAU_LIBRE`, `ETL_EVAP_EAU_LIBRE`) retire du débit latéral le déficit (ETP − apport)+ sur la fraction d'eau libre hors lacs routés. Réentraîné, le Q7min moyen passe de 1,35 à 1,03 sur 052805 et de 1,30 à 1,08 sur l'Outaouais, à KGE inchangé. Prendre cette évaporation dans un réservoir alimenté par la seule pluie sur les lacs défait le gain : par temps sec ce stock est vide.

Deux termes de la physique du milieu humide n'étaient exposés nulle part et rendaient le bilan infermable : `etr_mh` (évaporation) et `wet_vol` (stock). Ils sont maintenant dans `SimDiagnostics`. Attention, `SimDiagnostics.snowmelt` est MAL NOMMÉ : il contient l'apport total au sol, pas la fonte.

## Eau souterraine : nappe libre et drainage de la couche profonde (2026-09-19)

Trois pièces opt-in, ajoutées après avoir mesuré que l'aquifère restituant ne pouvait pas reproduire les niveaux du réseau de suivi. Toutes sont neutres quand l'option n'est pas posée : le clone reste fidèle.

Le drainage de la couche 3 (processus déclaré dans `[soil]`, `tau_days` ; jadis `ETL_L3_TAU`, retiré du pilote le 2026-10-22) draine l'eau de la couche 3 au-dessus de sa CAPACITÉ AU CHAMP, et rien en dessous. Sans elle la couche retient 289 à 465 mm d'eau gravitaire en permanence selon le territoire, cinq à six fois la recharge annuelle, parce que son seul exutoire a une constante de temps héritée des récessions de débit. Conséquences mesurées : aucune capacité disponible à la fonte, teneur en eau qui ne varie pas de plus de trois pour cent, donc recharge plate culminant en août, et sol saturé neuf jours sur dix qui resserre la condition de Courant. Avec la loi, la recharge devient une impulsion d'avril d'amplitude saisonnière seize contre deux, et la troncature de la boucle de sous-pas s'annule d'elle-même. ATTENTION à la convergence : à 2 et 5 jours la loi est convergée dès 32 sous-pas, à 15 jours elle ne l'est pas même à 128.

Le plafond de percolation (`ceiling_mm_per_day` du processus, ou `[soil.ceiling_from_drainage]` ; jadis `ETL_L3_KSUB`) plafonne cette percolation par la conductivité du SUBSTRATUM. Sans plafond toute l'eau descend et la recharge atteint 537 mm/an sur l'Outaouais, la quasi-totalité de l'écoulement du bassin. Dans un sol réel l'excès repart latéralement au-dessus de l'interface sol-dépôt, ce qui EST l'écoulement hypodermique. Le plafond est une propriété du dépôt et du socle, donc prédictible par la géologie, et sa plage utile de 0,5 à 2 mm/jour correspond à un till silteux.

`ETL_NAPPE_LIBRE` remplace le réservoir restituant par une nappe dont la PROFONDEUR est l'état (`meandre/vertical/water_table.py`). Elle apporte ce que le réservoir n'a pas : une profondeur commensurable aux puits par la porosité de drainage, une loi stock-débit en carré de la charge (Dupuit-Boussinesq) qui découple l'amplitude du retard, et une extraction depuis la zone saturée, seul moyen de creuser l'étiage estival de la nappe. Elle ne coûte rien au débit (KGE 0,681 contre 0,665 en Outaouais) ni en calcul (convergée à un seul sous-pas). La profondeur se déduit du stock par une application affine, donc aucun champ d'état nouveau et les points de reprise restent lisibles.

Le terme de perte sur les niveaux mesurés a été retiré le 2026-11-05 (le gain mesuré venait de la graine, R504). Le chargeur `meandre/adapters/physitel/rsesq_loader.py` reste pour l'évaluation : il écarte les puits captifs, qui mesurent une charge et non un stock, et les puits influencés par un pompage.

LIGNE ROUGE : les cartes de recharge régionales (PACES, HydroBudget, HELP) sont CIRCULAIRES, étant calées sur le débit de base. Comparaison en discussion seulement, jamais cible. Les niveaux du réseau de suivi et la gravimétrie sont les seules observations non circulaires de l'eau souterraine.

## Sol : processus déclarés par couche (2026-09-20)

Les sorties de la colonne étaient codées en dur, une branche par hypothèse, et dix-sept variables d'environnement s'étaient accumulées pour les activer. Une section `[soil]` du TOML les remplace par une déclaration, à la manière de Raven : un profil porte des couches, chaque couche porte des processus, chaque processus a une forme du catalogue `BASE_LINEAR`, `BASE_THRESH_POWER`, `PERC_LINEAR`, `PERC_THRESH_POWER`, `PERC_POWER_LAW`. Les noms sont ceux de Raven 3.8 pour que les plages de paramètres publiées s'appliquent sans traduction.

La déclaration est COMPLÈTE : une couche sans processus déclaré n'a pas de flux, elle ne complète pas les branches historiques. Sans section `[soil]`, le chemin d'origine est intact et le clone reproduit le binaire C++ ; un test vérifie que la déclaration qui décrit Hydrotel donne la même sortie au bit près. Le nombre de couches est un champ du profil, jamais une constante, pour qu'en changer soit une extension. Bibliothèque de profils prêts à coller : `docs/soil-profiles.toml`.

Un plafond ou un paramètre peut nommer une sortie du champ spatial au lieu de donner un nombre, par exemple `ceiling_mm_per_day = "k_sub"`, et devient alors une valeur par tronçon. Seul le PLAFOND de percolation mérite ce traitement, et c'est mesuré : sur 95 stations et cinq territoires, chacun prédit par un modèle ajusté sur les autres, la texture du sol explique la part souterraine du débit à +27 % contre le témoin, la géologie du socle à +3 %, le relief LiDAR à +11 %. Mais aucune covariable ne prédit la DYNAMIQUE, l'exposant de récession sortant à −8 % et les temps de vidange à +3 % et −19 %. Les attributs de terrain disent combien d'eau passe par le souterrain, pas à quelle vitesse elle revient.

## Fonction de perte : redondance mesurée et KGE décomposé (2026-09-20)

Les termes de débit portent plusieurs fois la même information. Mesure sur 32 stations et 9 déformations (`experiments/loss-design/loss-redundancy.py`) : huit termes, mais trois directions indépendantes portent 90 % de leur variation. Le KGE est expliqué à 96,9 % par les autres, l'écart quadratique à 99,1 %, les pics à 98,5 % ; écart quadratique et pics corrèlent à 0,99, ce sont pratiquement le même terme. Seuls le biais de volume et le soutien d'étiage sont distincts, et le second est à poids NUL dans la recette alors que c'est le plus grand angle mort, 48,2 %.

`w_r`, `w_beta` et `w_gamma` portent séparément les trois facteurs du KGE, à poids nuls par défaut. À nombre de termes égal, cinq contre cinq, la recette en vigueur laisse 14,2 % de manque moyen et la version décomposée 2,8 %.

LE TERME DE PICS PAIE L'APLATISSEMENT. Devant le choix réel du modèle, rester net et en retard d'un jour ou lisser, la recette en vigueur préfère le lissage sur 64 % des stations. Le terme de pics y contribue pour −0,0951, dix-huit fois le deuxième, parce que c'est un écart quadratique restreint aux hauts débits, donc à l'endroit où un décalage coûte le plus cher. Le KGE entier est le SEUL terme qui l'en empêche. `w_peak_ratio` le remplace par un rapport des magnitudes au-dessus du seuil observé, qui ne préfère JAMAIS le lissage : 77 stations, trois seuils, trois durées.

FORME DES TERMES : ÉCART ABSOLU, JAMAIS LE CARRÉ. Un rapport de statistiques pénalisé au carré répond au SECOND ordre, donc quasiment pas à une petite erreur. Quatre termes portaient ce défaut, écrits à des dates différentes : les deux facteurs du KGE, le soutien d'étiage, les variations journalières, plus `w_peak_ratio` à sa première écriture. Pour un prélèvement estival de 5 % du débit moyen, la forme absolue répond 56 à 63 fois plus fort. `experiments/loss-design/response-order.py` mesure l'ordre de tous les termes ; y rester à 1,0 est la règle, sauf pour les écarts quadratiques et `1 − r`, du second ordre par nature.

POIDS PAR ÉQUILIBRAGE (`experiments/loss-design/balance-weights.py`). Recette retenue : `w_r` 0,15, `w_beta` 1,0, `w_gamma` 0,15, `w_peak_ratio` 0,15, `w_fdc_bas` 1,0, `w_dq` 0,15. Un prélèvement de 5 % y coûte un peu PLUS qu'un retard d'un jour, contre 23 fois moins pour la recette en vigueur, et le coût d'un décalage croît normalement jusqu'à trente jours. Un plancher sur les poids est indispensable : sans lui l'optimisation annule les termes redondants pour la DÉTECTION, dont celui qui interdit d'aplatir.

## Eau souterraine : exposant de vidange mesuré, non appris (2026-09-21)

Pour un réservoir Q = c·S^n sans recharge, l'exposant de Brutsaert-Nieber vaut exactement b = 2 − 1/n. Un réservoir linéaire donne 1, la loi en carré de Dupuit-Boussinesq donne 1,5. Mesuré sur 76 stations : b = 1,60 en médiane, soit n = 2,27, donc le carré codé dans `ETL_NAPPE_EXP` est une valeur centrale défendable et le réservoir LINÉAIRE est condamné, ne convenant qu'à 17 % des stations.

Aucune covariable de terrain ne prédit cet exposant, texture à −8 % contre le témoin, socle à −22 %, relief à −26 % : il ne sort PAS du champ spatial. Mais il se mesure sur les débits observés sans circularité, et entre par la loi des ancrages. `ETL_NAPPE_EXP=mesure` le déclenche (`meandre/data/recession_anchor.py`). Valeurs : MONT 1,36, SLSO 2,06, SLNO 2,30, SAGU 2,44, GASP 2,70, OUTV 4,65 ; sous cinq stations, le défaut de Boussinesq est conservé.

## Neige : NEISIM, et ce que le réseau au sol ne dit pas (2026-09-21)

NEISIM est un produit du gouvernement du Québec, équivalent en eau de la neige sur grille d'environ 2,5 km, journalier, 1980-2025, à `D:/meandre-data/neisim`. C'est un MODÈLE. La condition préalable a été mesurée avant tout usage : sur 246 sites du réseau CanSWE et 111 532 couples journaliers, rapport médian par site 0,98, corrélation médiane 0,87, erreur absolue moyenne 33 mm pour une moyenne observée de 112 mm.

Le chargeur est `meandre/adapters/physitel/neisim_loader.py` et le constructeur de cibles `meandre/adapters/physitel/builders/build_neisim_targets.py`, qui traverse le fichier UNE fois pour tous les territoires demandés : le découpage interne est une carte complète par pas de temps, si bien que lire la série d'un point décompresse tout le fichier. `ETL_SWE_SOURCE` vaut `canswe`, `neisim` ou `les-deux` et entre par la MÊME cible que le réseau, sans poids nouveau.

CE QU'IL APPREND. Sur les 3412 nœuds de l'Outaouais, notre manteau et le sien s'accordent à 1,04 avec une corrélation saisonnière de 1,00 et interannuelle de 0,96. Aux nœuds portant un site du réseau, en mars, le rapport au réseau vaut 0,77 pour le modèle et 0,81 pour NEISIM en Outaouais, 0,80 et 0,88 au Saguenay, 0,91 et 0,81 au Saint-Laurent nord-ouest, 1,62 et 1,17 en Gaspésie. Deux modèles indépendants sous le réseau dans des proportions voisines désignent la représentativité des SITES. La Gaspésie est le seul territoire où la neige simulée est en cause. Au Saint-Laurent sud-ouest et en Montérégie, aucun site ne passe les filtres et NEISIM est la seule contrainte disponible.

Le chiffre « 121 mm simulé contre 238 mesurés sur OUTV » est un ARTEFACT D'AGRÉGATION réfuté au registre le 2026-08-22 ; il a été retiré de treize configurations et de quatre autres fichiers le 2026-09-21. Ne pas le réintroduire.

## GRACE : comparer la FORME, jamais le niveau

`ETL_TWS_FORME=1` (`tws_shape_only`) divise chaque côté par son propre écart-type et ne retient que la phase et la forme ; le terme de biais saisonnier s'éteint alors de lui-même. Le mode en niveau compare des millimètres à une incertitude de 25 mm par estimation mensuelle, alors que rien ne garantit que la colonne, qui respire sur trois mètres de sol plus la neige et la nappe, ait la même amplitude qu'une empreinte satellitaire de plusieurs centaines de kilomètres. Mesuré le 2026-08-26 : en niveau, même borné, le modèle tombait de 0,52 à 0,34. Le mode forme a pourtant attendu le 2026-09-21 pour être branché : il existait depuis un mois sans qu'aucune configuration ni aucun pilote ne le pose.

## Identifiabilité : ce que les observations contraignent vraiment (2026-09-22)

Deux mesures, deux espaces, et elles ne disent pas la même chose.

DANS L'ESPACE DES SÉRIES, `experiments/identifiability/data-information.py` compte les directions indépendantes qu'une source apporte AUX AUTRES. Sur l'Outaouais : réseau de neige au sol +7, nappes du réseau de suivi +4, débit +2, gravimétrie 0, évapotranspiration MODIS 0, neige NEISIM 0. Les trois produits sur grille totalisent des dizaines de millions de valeurs et n'ajoutent rien. L'altimétrie SWOT, mesurée sur la même fenêtre, porte à elle seule 19 directions contre 8 pour l'ensemble des six sources employées.

DANS L'ESPACE DES PARAMÈTRES, `meandre/probes/sensitivity.py` dérive chaque observable par rapport à un facteur multiplicatif par champ. C'est la seule mesure qui réponde vraiment, puisqu'une source prédictible à partir du débit peut contraindre une combinaison de paramètres que le débit ne contraint pas. Le pilote APPELLE le banc, jamais l'inverse : il lit 79 variables d'environnement et c'est lui qui définit le modèle.

DIX DES QUARANTE-TROIS CHAMPS ONT UNE SENSIBILITÉ RIGOUREUSEMENT NULLE : `theta_fc_2`, `theta_wp_2`, `theta_wp_3`, `f_root_1/2/3`, `f_vert_1/3`, `k_gw`, `T_gw`. Rien ne les lit, donc rien ne les identifie, et le champ dépense de la capacité à les calculer. `k_gw` et `T_gw` sont morts parce que la nappe libre remplace le réservoir restituant ; les autres parce que le clone ne consomme de capacité au champ qu'aux couches 1 et 3.

QUAND LA DONNÉE NE PEUT PAS IDENTIFIER, CE QUI RESTE EST UN AJUSTEMENT (Essi, 2026-09-22). Un paramètre sensible mais non rattaché à une observation indépendante prend la valeur qui arrange l'hydrogramme, quitte à contredire la physique. Le remède est une contrainte physique, pas un poids de perte. La capacité au champ déduite de la courbe de rétention imposée a été essayée et a échoué (−0,39 de KGE en Gaspésie) : la courbe imposée n'est pas une propriété de texture ; l'option a été retirée le 2026-11-05.

## Training safeguards

- **Divergence guard**: rollback to best checkpoint if loss > 3x EMA (max 3 rollbacks)
- **Autopilot**: LR plateau cuts + smart restart gated on regression AND beta/gamma drift
- **Gradient clipping**: clip_grad_norm = 1.0
- **Truncated BPTT**: detach every `tbptt_steps` (default 365)
- **Chunked gradient accumulation**: `chunk_steps` (default 180) fits 8GB VRAM
- **Warm spinup**: after epoch 0, only re-run last 90 days from cached state

## Important numerical details

- Soil psi clamp: -100 m (prevents d(psi)/d(Se) explosion as Se->0)
- Muskingum x bounded [0.01, 0.49], K bounded [4, 48] hours
- Scaling factors (sf1, sf2, sf3) cap extraction so theta stays in [0, porosity]
- spatial_melt scale = clamp(C_f/4.5, 0.15, 1.8) applied to class melt factors

## Avant de lancer une simulation longue

Règle posée par Essi le 2026-09-13, après une journée où la plupart des heures de calcul ont servi à répondre à des questions mortes. Un entraînement long ne se lance qu'une fois les quatre points suivants faits. Ils coûtent des minutes ; les sauter coûte des heures.

**0. Chercher le sujet dans le registre AVANT de proposer ou de lancer une épreuve.** `experiments/registre_hypotheses.md` porte plus de cinq cents verdicts et dépasse le mégaoctet : lire d'abord son index, `experiments/registre_index.md` (une ligne par entrée : numéro, date, statut, composante, titre), puis les entrées qu'il désigne. Après toute entrée nouvelle, régénérer l'index par `python experiments/registre_index.py`, qui signale aussi les numéros en double. Le 2026-09-28, trois épreuves en une journée ont rejoué des questions déjà tranchées : la troncature de la boucle du sol (établie début septembre), le mode « bassin » de l'évapotranspiration, le routage de Muskingum déduit de la géométrie (réfuté en août et en septembre). Avant chaque épreuve : une recherche dans le registre sur le mécanisme en cause, et une phrase qui dit ce qui est déjà établi ou réfuté et ce que l'épreuve ajoute. Refaire une épreuve est légitime quand le code a changé depuis le verdict : en particulier, tout ce qui a été jugé par entraînement avant le schéma semi-implicite du sol (2026-09-28) l'a été sur un apprentissage qui marchait au hasard. La phrase dit alors ce qui a changé. Si l'épreuve n'ajoute rien et que rien n'a changé, on ne la lance pas.

**1. Vérifier la configuration réellement en vigueur, pas celle qu'on croit.** Le même jour, trois réglages différaient de ce qui était supposé : le banc de sous-bassin ne posait pas de graine dans sa fonction de simulation, si bien que deux passes identiques s'écartaient de 0,029 de KGE et qu'un effet mesuré à 0,015 n'était que du bruit ; son forçage par défaut est `-hyb` alors que la recette emploie `-budyko`, ce qui déplace le KGE de 0,14 ; et il ne normalisait pas l'écart quadratique par la variance de chaque station, alors que le pilote régional le fait, si bien qu'il minimisait une perte à 95 % d'écart quadratique quand celle de la région en compte 3 %. Graine, forçage, ancrages et composition de la perte se lisent AVANT, et se comparent à ceux du pilote.

**2. Demander si la question se répond sans simuler.** Une question sur la fonction objectif se répond sur la fonction objectif : `loss-bench.py` déforme un hydrogramme observé comme le modèle se trompe et demande à chaque terme s'il préfère l'original, sur 32 stations en une minute. Une question sur une métrique se répond en la calculant sur des séries fabriquées. Un effet de paramètre physique se répond en passe avant seule, sans entraîner. L'entraînement n'est nécessaire que pour la dernière question : l'optimiseur atteint-il la solution que la perte préfère.

**3. Chiffrer le coût et chercher le mode rapide.** Le coût est dominé par le nombre de pas séquentiels, pas par la taille du domaine : une région de milliers de tronçons coûte 31 min par époque, un sous-bassin de 69 tronçons en coûte 10, parce que le travail est limité par le lancement des noyaux. Le banc de sous-bassin a un mode rapide annoncé à 30 s par époque, et son en-tête promet par ailleurs un centième du coût d'une région, ce qui est faux : la mesure inscrite plus bas dans le même fichier dit 13 min. Lire la mesure, pas la promesse. Mesuré le 2026-09-23 : le mode rapide coûte 64 s par époque sur un sous-bassin de 343 tronçons, précédé d'une dizaine de minutes de construction et d'évaluation à zéro époque qui ressemblent à un blocage dans le journal.

**4. Vérifier que le témoin porte le défaut qu'on veut corriger.** Deux épreuves du 2026-09-13 et du 2026-09-14 ont échoué pour cette seule raison : un terme de forme jugé contre un témoin dont la plus longue suite plate valait 8 jours, là où le défaut à corriger en fait 38 ; puis un mécanisme de ruissellement jugé sur un sous-bassin dont le rapport des pointes valait déjà 1,11, là où le défaut régional le met à 0,39. Un remède éprouvé sur un témoin sain ne conclut rien, et coûte le même temps qu'une épreuve valide.

**5. Énoncer d'avance ce que chaque issue changerait.** Si aucun résultat possible ne modifie une décision, le calcul est inutile. Une flotte lancée pour une hypothèse déjà réfutée entre-temps doit être arrêtée, pas laissée finir.

## Common pitfalls

- LES DONNÉES NE SUIVENT PAS GIT (R519, 2026-11-09). Pendant deux mois, Ubuntu a entraîné tous les modèles avec une distance à l'exutoire périmée (attribut normalisé de 20 à 140 écarts-types) parce que `territorial-raw-QC.parquet` avait été corrigé sur le poste seulement ; le manifeste l'avait signalé dans le journal, sans que personne le lise. Le poste fait référence. Avant de lancer sur une autre machine : `python -m meandre.run.data_fingerprint empreintes.json` des deux côtés, puis `--compare` (bases DuckDB comparées sur le contenu des tables lues, fichiers texte sans les fins de ligne). Au chargement d'un point de reprise, un fichier d'entrée d'empreinte différente arrête désormais l'exécution (`[data] on_fingerprint_mismatch = "error"` ; `"warn"` pour une évaluation croisée voulue).
- Don't use chunk_steps > 0 with NSE/KGE loss (they need full-sequence stats). Use MSE + log-MSE + PBIAS for chunk-safe training.
- La montée du taux (`[training] warmup_epochs`, 5 par défaut) s'applique aussi à un départ à chaud, sauf en phase de quantiles : un affinage de 8 époques en passe cinq à monter depuis un millième du taux (mesuré 2026-09-20). Le modèle gelé pose 0.
- `ETL_LR` defaults to 5e-4 on the Quebec pilot, and 34 of 36 shell scripts of the 2026-09-19 weekend left it unset. At that rate an 8-epoch fine-tune is BISTABLE: six identical passes gave exactly two held-out values, 0.7056 and 0.5975, and the better validation gave the worse held-out. Dispersion falls to 0.0075 at 3e-5 and to 0.0000 at 1e-5. Comparisons of variants by short fine-tuning run at 1e-5; forward passes at frozen weights (`ETL_EPOCHS=0`) are unaffected.
- `melt_factor_scale` is automatically IGNORED on warm-start (double-application bug, fixed 2026-07-13).
- reach_parquet `reach_id` is 1-indexed: compare with node_idx + 1.
- Dev metrics are selection metrics; only held-out 2022-2024 counts, against the FULL 6-member Hydrotel ensemble (posttraitement_{LN24HA,MG24Hx}.zarr) on common stations/days.
- Kill background fleets by killing the PARENT loop, then verify; a surviving bash loop silently relaunches trainings.
- The `physical_prior_loss` targets should be consistent with `init_from_literature()` defaults.
- Un poids de perte peut être lu, imprimé par le pilote, et JAMAIS posé sur l'objet de perte. `w_r`, `w_beta`, `w_gamma`, `w_peak_ratio` et `w_recession` étaient dans ce cas : la recette équilibrée a tourné avec deux de ses six termes. Le défaut est invisible, le bilan écartant les termes de valeur nulle, donc un terme oublié se lit comme un terme éteint volontairement. Une garde dans `load_region` compare désormais terme à terme, et `tests/test_weights_set.py` balaie toutes les configurations. Corrigé 2026-09-21.
- Le bilan des composantes mélangeait des SOMMES et des MOYENNES. Les termes de la fonction de perte sont accumulés avec la part du bloc dans l'époque ; les treize termes ajoutés dans la boucle du pilote, dont GRACE, la neige, les nappes et l'ancrage sur la littérature, ne l'étaient pas, donc s'additionnaient sur les quelque deux cents blocs d'une époque. Le bilan portait un facteur deux cents entre deux familles, et m'a fait écrire que GRACE dominait l'entraînement alors qu'il en pèse un dixième à huit dixièmes. Corrigé 2026-09-21. Avant de conclure d'un bilan de perte, vérifier l'unité d'agrégation des deux côtés.
- A loss term can display a VALUE and contribute NO gradient. `MEANDRE_DIAG_CPU=1` detached the diagnostics, and MODIS ET, CanSWE snow, well levels and GRACE TWS all derive from diagnostics: for two days they were printed in the loss breakdown while training on nothing. Fixed 2026-09-20 (`HydroModel.DIAGNOSTICS_WITH_GRADIENT`), with tests. The symptom to watch for: two runs that differ only by a constraint give the SAME held-out value to four decimals at every epoch.
- Les bases DuckDB construites avant le 2026-08-10 n'ont PAS les fractions brutes d'occupation (`f_forest_deciduous_raw`, `f_forest_conifer_raw`, `f_agriculture_raw`...) dans leur table territoriale. Ce n'est PAS un défaut de la physique : le banc de sous-bassin et le pilote régional les posent dans la colonne par `set_land_cover` depuis le projet PHYSITEL. Seul un pilote sans projet PHYSITEL retombe sur « toute la forêt en feuillus ». `meandre/adapters/physitel/builders/inject_land_cover.py <reg>` les ajoute à la table pour les analyses hors modèle (croisements MODIS par tronçon), sans changer la dimension d'entrée du champ ni les résultats ; vérifié le 2026-09-29 sur l'Outaouais et la Montérégie.
- Le banc de sous-bassin a tourné SANS prélèvements jusqu'au 2026-09-30, contre des débits observés qui les contiennent (2 à 6 % du débit d'été sur les deux sous-bassins d'épreuve). Depuis, il charge les prélèvements réels d'io-eau par défaut ; `MEANDRE_BANC_PRELEVEMENTS=0` restitue l'ancien banc, celui de tous les résultats des registres R185 à R233. `MEANDRE_BANC_PRELEVEMENT_TEST=surface:0.05` ou `gw:0.05` ajoute un prélèvement de test pour la sensibilité, et le bilan mensuel imprime les grandeurs d'étiage sur les jours mesurés.
- MOD16 se compare CENTRÉ (`et_mode = "anomaly"`, le défaut du banc : moyenne de longue durée retirée par nœud, sans division par l'écart-type, donc pas un z-score ; GRACE en forme divise en plus par l'écart-type), jamais en mode absolu (`"level"`). Mesuré le 2026-09-30 sur la Châteauguay, années 2020-2024 jamais vues : le bilan d'eau du bassin demande 1,37 mm/j d'évapotranspiration, MOD16 en donne 1,79 ; avec le terme en mode absolu, une physique plus juste (nappe de Boussinesq, sortie latérale en puissance, phénologie par classe) PERD 0,06 de KGE parce qu'elle paie en volume l'évaporation imposée ; en forme (`MEANDRE_BANC_ET_MODE=anomaly` sur le banc), la même physique GAGNE 0,21, de 0,59 à 0,80. Le banc de sous-bassin a tourné toute la journée du 29 septembre en niveau : les chiffres de la Châteauguay de R217 à R231 portent cette réserve.
- Sous un profil de sol déclaré (`[soil]`), les branches historiques de `bv3c2` ne s'exécutaient pas, dont le drainage agricole : toute épreuve de drainage avec profil déclaré avant le 2026-10-05 l'avait éteint sans le savoir. Ces branches et le drainage de Hooghoudt ont été retirés le 2026-11-05 (R504). Une option ajoutée à la colonne doit être vérifiée sous profil déclaré.
- Un terme physique qui lit les diagnostics de la colonne s'éteint dans toute simulation lancée sans `return_diagnostics`. L'évaporation des lacs routés et celle de l'eau libre lisaient `etp` et `apport` dans `vc_out.diag`, qui valait `None` sans diagnostics : la passe d'évaluation du pilote jugeait un modèle sans évaporation des lacs. La colonne rend désormais toujours `etp`, `apport` et `ruiss_eau_mm` (2026-10-04, R288). Tout nouveau terme du modèle qui lit la colonne doit se vérifier avec et sans diagnostics.
- Au banc de sous-bassin, une variante se juge sur la DERNIÈRE époque, sur au moins trois graines et sur le KGE de toute la période d'évaluation 2020-2024, jamais sur l'époque retenue par la perte de validation ni sur le KGE de la seule année 2024. Mesuré du 2 au 4 octobre : à deux époques, l'ET de 052805 valait 1,02 ou 1,28 mm/j selon la graine ; la validation, deux années d'une station, retient les époques à ET haute au prix de 0,06 à 0,10 de KGE ; le KGE de 2024 seul a renversé un verdict. Réglages du banc : `MEANDRE_LR_MULT_TETES=1`, `MEANDRE_BANC_INIT_LITTERATURE=1`, `MEANDRE_SAUVER_EPOQUES=1` pour évaluer toute la trajectoire.
- Le terme MOD16 CENTRÉ contraignait le NIVEAU, dans le mauvais sens, jusqu'au 2026-10-02. `Trainer._center_et` retirait à la simulation une moyenne mobile partie du premier bloc de 45 jours (janvier, ET ~0,05 mm/j) avec un poids de 0,02 par bloc, quand l'observation perdait sa vraie moyenne : le terme poussait toute l'ET vers le bas. Sur 052805, deux époques, l'ET passait à 1,05 mm/j contre 1,44 pour MOD16 et le Q7min à 2,04 fois l'observé ; corrigé, 1,28 et 1,47. La référence est désormais la moyenne exacte de l'époque précédente (de la mise en régime à la première). Tout verdict tiré d'un entraînement avec `et_mode = "anomaly"` avant cette date, au banc comme au pilote, porte ce biais.
- LE GRADIENT NE VOIT PAS PLUS LOIN QU'UN BLOC (mesuré 2026-10-10, registre R365). L'état de la colonne est détaché à chaque bloc d'entraînement (`ETL_CHUNK`, 30 jours dans le socle du 4 octobre) : l'optimiseur ne voit jamais l'effet différé d'un réservoir lent, par exemple la recharge de printemps sur l'étiage d'été, et pousse les paramètres lents dans le sens de leur seul effet immédiat. Des blocs de 90 jours gagnent partout à configuration égale (Montérégie 1,532 à 1,458, Abitibi 0,766 à 0,727 de perte 2019-2024) et tiennent dans 8 Go jusqu'à environ 3 000 tronçons ; 60 jours au-delà. Le volume (pbias) et GRACE en forme étaient en outre calculés sur le bloc seul ; corrigés (série continue, écarts-types de longue durée).
- Activating the four auxiliary constraints costs 0.032 of held-out KGE on the OUTV témoin and DIVIDES the seed-to-seed dispersion by four, from 0.0141 to 0.0036. Judge auxiliary data on identifiability and reproducibility, never on KGE.
- LE MODÈLE D'UN TRONÇON DÉPEND DU DOMAINE CHARGÉ (mesuré 2026-10-23). La colonne dimensionne le maillage du gel par la moyenne de Z2 et Z3 sur TOUS les tronçons simulés : 0,470 et 0,740 m pour la province, 0,507 et 0,773 pour LABI et la Côte-Nord C, 0,364 à 0,750 pour un territoire seul, 0,673 et 1,002 pour le sous-bassin 089907. Un territoire ou un sous-bassin simulé seul n'a donc pas exactement le modèle provincial : sur 089907, à entrées identiques tronçon par tronçon, le débit diffère de 0,3 % en moyenne et la perte 2022-2024 passe de 1,204 à 1,192. Un écart de cet ordre entre un sous-domaine et la province n'est pas un effet physique. Correction à décider par Essi (maillage par tronçon, ou profondeur de référence déclarée).
- MODE SOUS-BASSIN DU PILOTE (2026-10-23) : `ETL_SUBBASIN=<territoire>:<station>` avec `ETL_DOMAINE=1` restreint le territoire aux tronçons en amont de la station, avec le TOML du modèle gelé, au lieu du constructeur propre du banc, qui garde l'ancienne loi des ancrages (ETP de Linacre, sol d'Hydrotel). Le coût reste dominé par les 25 ans de pas journaliers (plus de 20 min pour 12 tronçons) ; la première passe d'une nouvelle taille recompile le sol.

## Le banc ne vaut pas le territoire (2026-10-06)

Une semaine de banc sur la Châteauguay avait établi le remède de la Montérégie (drainage agricole de Hooghoudt plus temps de transfert appris, KGE 0,52 vers 0,73 sur deux graines). Il n'a jamais été porté dans la recette du territoire, et la Montérégie entière n'a pas été relancée avant de passer à l'Outaouais : le 6 octobre elle sort à 0,55, avec des étés à moitié vides, dans la flotte qui devait produire la carte provinciale.

- Un mécanisme établi au banc est une hypothèse pour le territoire, pas un acquis : le banc entraîne une station et quelques dizaines de tronçons, le territoire des dizaines de stations et un champ partagé.
- Le jour où le banc établit un mécanisme, le porter dans la recette TOML du territoire, ou dans la liste explicite des réglages à éprouver, et relancer le territoire entier avant de changer de territoire.
- Avant toute carte ou flotte, un tableau KGE / volume / étiage par territoire au pilote, et aucun territoire en-dessous de ce qu'il valait avant.

## Autonomie : une consigne de durée se respecte jusqu'au bout

Les prompts d'Essi méritent d'être pris au mot. Le 2026-09-26, la consigne était d'itérer des tests pendant deux jours ; le tour s'est terminé sur un compte rendu annonçant les prochaines vérifications au lieu de les lancer, et deux jours et trois nuits ont été perdus, machines à l'arrêt.

- Quand Essi demande de travailler pendant une durée (« les deux prochains jours », « la fin de semaine », « en autonomie »), ne JAMAIS terminer le tour sur un plan ou une liste de vérifications à venir. Enchaîner : lancer le test suivant, attendre son résultat, le consigner, choisir le suivant, jusqu'à la fin de la durée ou jusqu'à ce qu'Essi reprenne la main.
- Un message d'étape se donne en passant, dans le même tour, sans s'arrêter.
- Si le travail doit attendre un calcul, garder le tour vivant par une attente sur la condition de fin, ou programmer un réveil ; ne jamais laisser la machine inactive faute de relance.
- Si un outil bloque (autorisations, réseau), réessayer plus tard dans le même tour et faire en attendant ce qui ne dépend pas de lui.

## Communication

- Écris pour un hydrologue qui n'a pas suivi la session. Français simple, phrases complètes.
- N'invente aucune étiquette, aucun code d'essai (R53, V2b...), aucun terme maison.
  Si un essai doit être nommé, décris-le : « essai avec covariables SIGEOM, routage Muskingum ».
- Utilise seulement les termes du domaine : KGE, NSE, biais, débit de pointe, nœud, station, bassin.
  Tout autre terme doit être défini la première fois.
- Chaque nombre vient avec ce qu'il mesure, son unité, et sa valeur de référence.
  Pas « recule de 7.1 », mais « le KGE médian passe de 0,71 à 0,64 (baisse) ».
- Comparaisons avant/après : un petit tableau (métrique, avant, après, stations concernées).
- Termine par une phrase : ce que ça veut dire et ce que tu proposes ensuite.
- Plans : 5 étapes maximum, chacune en une phrase, sans détails d'implémentation.
- Si tu n'es pas sûr de ce qu'un résultat signifie, dis-le au lieu de l'habiller.