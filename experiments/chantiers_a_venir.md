# Chantiers à venir de méandre

Ouvert le 2026-09-08, remis en ordre le 2026-09-16. Ce document liste les chantiers identifiés mais non entrepris, avec leur raison d'être, leur coût et le test qui dira s'ils tiennent. Le registre des hypothèses dit ce qui est vrai aujourd'hui ; le journal des expériences raconte ce qui a été fait. Un chantier n'entre ici qu'avec un critère de réussite mesurable.

## Ordre de priorité au 2026-11-05

L'ordre du 6 octobre est remplacé. Depuis, les lacs hors réseau ont découplé la crue de l'étiage en passe avant (perte 2019-2024 de 1,111 à 0,987 à poids figés, les trois termes de débit en baisse, R496 à R505), et le code a été nettoyé de ses options réfutées ou mortes (R504). Plusieurs chantiers anciens ci-dessous portent sur des options retirées, dont le drainage agricole de Hooghoudt (chantiers 1 et 14) : ils sont caducs dans leur forme d'alors.

| rang | chantier | raison du rang |
|---|---|---|
| 1 | Lacs hors réseau : gain établi en affinage sur l'ancien code (0,858 → 0,832 et 0,869 → 0,854, témoin sans lacs 0,860, R507, R508, R512), absent de zéro (R510, R511) et en affinage sur le code actuel (R513) ; trancher entre dispersion de graine, compensation du modèle de départ et effet du code actuel (mise en régime, prior) avant d'adopter les lacs. Modèle le meilleur mesuré : `best-quebec-etl-lacsvol-s7.pt` (0,832 sur 2022-2024), sur Ubuntu dans `~/meandre-91d964a` |
| 2 | FAIT le 2026-11-06 : mise en régime absente de l'entraînement (`[period] train_start = "2001-01-01"`, l'année 2000 simulée sans perte) | La période d'entraînement commence le 2000-01-01, donc la mise en régime vaut zéro (`spinup_end = min(730, train_slice.start)`) : le modèle part d'un état vide et la perte compte dès le 91e jour, nappe encore en remplissage ; le commentaire « l'année 2000 sert de mise en régime » est faux. Corriger après l'entraînement en cours, pour ne pas mélanger deux changements dans une comparaison : simuler 2000 sans perte et entraîner à partir de 2001, durée déclarée dans `[training]`. Critère : la perte de 2001-2002 n'est plus au-dessus de celle des années suivantes |
| 3 | Constantes en dur passées au TOML | Paramètres physiques et choix numériques (groupes A et B de l'inventaire du 2026-11-05) rendus réglables avec leur valeur actuelle, sur la branche `recette-complete` ; fusion après l'entraînement en cours. Les constantes du clone fidèle d'Hydrotel restent en dur |
| 4 | Sorties mortes du champ spatial | Une vingtaine des 43 sorties n'agissent pas sur le débit (interception, Manning, k_gw, durée d'orage...) et ne comptent que dans le rappel vers la littérature ; les retirer change la taille du réseau, donc au prochain entraînement de zéro |
| 5 | Dépendance de la crue au stock lent | Les lacs seuls inversent la pente des épisodes sur le stock lent (−0,12 contre +0,47 observé), la porte commandée par la nappe la rend (+0,23) mais coûte 0,06 de perte ; départager les deux structures après apprentissage |
| 6 | FAIT le 2026-11-09 : écart entre machines expliqué (R519). Ubuntu gardait un `territorial-raw-QC.parquet` du 11 septembre dont la distance à l'exutoire, normalisée, valait 20 à 140 écarts-types ; corrigé par la copie du fichier du poste. Tout modèle à livrer est à réentraîner avec la bonne distance. |
| 6 bis | Base de la recette de novembre | Entraînée de zéro avec lacs, elle coûte 0,06 de perte contre la recette corrigée (0,938 contre 0,876, R509, R510) ; suspect principal : `stations.exclude_reconstructed` retire 19 à 39 % des débits d'hiver de l'entraînement, et l'hiver monte à 1,36 fois l'observé. Ne pas livrer la recette de novembre avant de l'avoir éprouvée sans ce retrait. |
| 7 | FAIT le 2026-11-07 : lisibilité de la déclaration des lacs (clés nommées de `[lakes]`) | `distributed = "c,T,beta,h_ref"` en chaîne de quatre nombres, à remplacer par des clés nommées |
| 8 | FAIT le 2026-11-07 : démarrage du domaine provincial ramené de 9 min à 1 min 14 s sur le poste. La cause n'était pas le forçage (1,6 s par territoire) mais le chargement de MOD16 et de la couverture nivale, rangés ligne par ligne par une boucle pandas (73 s et 64 s pour la Gaspésie) ; vectorisé, tableaux identiques au bit près. Mesure ci-dessous conservée pour mémoire | Chaque lancement passe 16 min (poste) à 30 min (Ubuntu) avant le premier calcul, compilation du sol comprise. Le forçage provincial est déjà en cache (`quebec/cache/forcage-*.npy`, lu en mémoire projetée) ; le reste est relu territoire par territoire : bases DuckDB, débits, MOD16, GRACE, attributs, occupation du sol, puis fusion. D'abord mesurer la part de chaque étape (horodatage du journal), puis mettre en cache le domaine fusionné entier, avec une empreinte des sources pour qu'un changement de donnée l'invalide. Critère : une passe avant provinciale démarre en moins de 5 min. |
| 9 | FAIT le 2026-11-07 : séries temporelles hors de la carte (`check_host_series`, `tests/test_host_series.py`) | PyTorch ne pagine pas la mémoire de la carte : une série envoyée entière y reste. MOD16 et la neige y immobilisaient environ 1 Go et ont fait manquer la mémoire le 2026-11-06 (corrigé, `HostSeries`). Règle à vérifier par un test : toute série (jours x tronçons) de `TrainingData` est une `HostSeries` découpée bloc par bloc, sauf les séries par station ou par bassin, petites. |
| 10 | Blocs d'un an sur Narval | La recette demande des blocs de 365 jours (le gradient voit le printemps agir sur l'été, R415, R417), mais sur la province entière la carte d'Ubuntu (7,66 Go) manque de mémoire au gradient ; l'entraînement de la recette tourne en blocs de 180 jours (ou 90). Étendre la fenêtre à 365 jours sur une carte de Narval de plus grande mémoire, et mesurer ce que la fenêtre longue apporte à l'étiage. Mesuré le 2026-11-07 sur Ubuntu : 365 jours manquent de mémoire dès le premier bloc, 180 jours passent trois époques puis manquent de mémoire à la quatrième (les frontières des blocs sont décalées au hasard et un reliquat jusqu'à 60 jours est fusionné, donc un bloc peut dépasser la taille nominale) ; dimensionner la mémoire sur le plus long bloc possible. |
| 10 bis | Plafond de percolation appris (ouvert le 2026-11-13) | Le plafond est imposé par la classe de drainage (R370, R371) parce que les essais d'apprentissage ont échoué : appris par le champ, il dessinait un motif de position et non de sol (R158) ; appris comme scalaire, il montait de 2 à 2,28 mm/j quand la perte à poids figés préfère 0,5 en Montérégie. Cause probable : le gradient était coupé tous les 30 jours et ne voyait pas la recharge de printemps soutenir l'étiage ; les blocs sont maintenant d'un an. Test : sonde de gradient sur un facteur par tronçon posé sur le plafond (la sonde ne mesure aujourd'hui que les sorties du champ, environ 30 min de code), une époque sur la Montérégie. Critère : le gradient pousse le plafond vers le bas en Montérégie ; alors, plafond appris rappelé vers la règle de drainage par un prior, comme la porosité. |
| 10 ter | SIIGSOL dans les quatorze territoires (ouvert le 2026-11-13) | La table `territorial_siigsol` n'a été chargée (`inject_siigsol.py`) que dans six bases : gasp, mont, outv, sagu, slno, slso. La table dérivée `siigsol-troncons.parquet` couvre pourtant 85 % de l'Abitibi, 95 à 100 % de la Côte-Nord, 80 % de l'Outaouais-Montréal et 50 % du bassin du lac Abitibi (LABI) : 9 145 tronçons prennent la classe PHYSITEL (Côte-Nord « sable » à 92 %) alors que SIIGSOL existe. Les bornes de conductivité et le prior de porosité y viennent de PHYSITEL ; c'est la cause des sauts aux frontières de R549. Correction : charger SIIGSOL dans les huit bases, puis passe avant du modèle figé (les bornes changent, donc les valeurs apprises collées au plancher aussi) ; l'empreinte des données arrêtera toute exécution tant que le modèle n'est pas réentraîné. |
| 10 quater | Reconstruire les données d'entrée avant le prochain entraînement (ouvert le 2026-11-13) | Un seul lot, un seul réentraînement : (1) parquet brut provincial, statistiques de normalisation et tables `territorial` refaits avec la texture corrigée de R367 (R554) ; (2) SIIGSOL dans les huit bases, copies prêtes (R555) ; (3) milieux humides isolés de MONT et SLNO (R556) ; (4) parquet brut d'Outaouais-Montréal aligné sur la base, `depth_to_bedrock_m` rempli ou retiré, bâti PHYSITEL du Saguenay et de la Côte-Nord (R557) ; (5) carte de drainage hiérarchique sur les huit territoires sans elle (feuillets écoforestiers à vérifier, D: plein) ; (6) forçages `-casr-brut-vent` sur le poste, copiés d'Ubuntu sur C: faute de place sur D:. Puis inventaire (`experiments/input-inventory/inventory.py`) et passe avant du modèle figé sur les données refaites, avant tout entraînement. |
| 10 quinquies | Terme de perte sur le Q2-7 (demande d'Essi, ouvert le 2026-11-13). Le 2026-11-16 : banc fait et terme `w_summer_min` écrit, poids nul (R561) ; reste le banc de redondance avec la recette équilibrée (10 sexies) | Aucun terme ne vise le Q2-7 : le terme des bas débits (`w_etiage`) porte sur tous les jours sous le 30e centile observé, toutes saisons confondues, seuil choisi le 2026-09-30 sans mesure. Définition, celle du rapport de meandre-analyse : débit moyen sur 7 jours, minimum de chaque saison du 1er juin au 31 octobre, médiane des minimums saisonniers ; terme = écart absolu des logarithmes du Q2-7 simulé et observé, par station, sur la série vue (historique compris, sinon un bloc ne porte qu'un été). Avant tout entraînement : valeur du terme sur le modèle figé en passe avant, et banc de redondance (`experiments/loss-design/loss-redundancy.py`) pour savoir ce qu'il ajoute au terme des bas débits. Critère : rapport Q2-7 simulé sur observé plus proche de 1 sur 2022-2024, sans perte de KGE médian au-delà du bruit des graines. Entre dans le lot du prochain entraînement (10 quater), pas seul. |
| 10 sexies | Recette de perte équilibrée, à refaire sur le code actuel (recommandation reçue à la présentation précédente, ouvert le 2026-11-13) | Étudiée les 20 et 21 septembre (redondance : KGE prédit à 96,9 % par les autres termes, écart quadratique à 99,1 % ; recette décomposée, facteurs du KGE en valeur absolue), puis écartée sur un seul entraînement (R168 : Outaouais, une graine, 8 époques, KGE médian 0,657 contre 0,712). Cet essai précède le sol semi-implicite (2026-09-28), les blocs d'un an, le volume sur la série continue et le terme MOD16 corrigé ; il n'avait pas de point zéro. À refaire avec le terme Q2-7 (10 quinquies) : banc de la perte d'abord (minutes), puis comparaison sur la province, mêmes données, deux graines, dans le lot du prochain entraînement (10 quater). Critère : perte d'évaluation 2022-2024 jugée sur les mêmes termes de débit pour les deux recettes, et rapport Q2-7 simulé sur observé. |
| 10 sexies bis | NSE modifié comme perte unique (signalé par Essi le 2026-11-16) : FAIT AU BANC, R568 | Article : Kratzert et al. 2019, Water Resources Research (10.1029/2019WR026065), perte NSE* définie dans Kratzert et al. 2019, HESS 23, 5089 : écart quadratique divisé par (écart-type du débit du bassin sur la période d'entraînement + 0,1)², moyenné sur les bassins, pour que les grands bassins humides ne dominent pas. C'est notre terme `w_mse` (déjà divisé par la variance de chaque station) pris seul. Au banc des recettes, 79 stations, 2001-2021 : il préfère un lissage de 7 jours à la série nette en retard d'un jour sur 75 % des stations, des pointes rabotées de 30 % sur 30 %, un étiage d'été relevé de 30 % sur 34 % ; un prélèvement d'été de 5 % ne lui coûte rien (+0,2 %). Ne pas l'adopter pour meandre ; leurs bons étiages viennent d'ailleurs que de la perte. |
| 10 septies | Usage des graines en production (question d'Essi, ouvert le 2026-11-14, réflexion seulement) | Aujourd'hui une graine est livrée (la 7), les autres servent à juger. Trois usages à trancher : (1) livrer la moyenne des débits de plusieurs graines plutôt qu'une graine choisie sur la validation (le 2026-11-13, la validation 2019-2021 retenait la graine 7, deuxième sur trois en 2022-2024) ; (2) écart entre graines comme mesure de l'équifinalité, champ par champ et tronçon par tronçon, et comme incertitude des scénarios, que la tête de quantiles ne voit pas hors des conditions d'entraînement ; (3) tête de quantiles apprise sur la moyenne des graines. Graines parties de zéro seulement (des affinages d'un même départ à taux faible ne divergent pas). Première mesure sur les trois graines figées : perte 2022-2024 de leur moyenne contre la graine 7, écart journalier entre graines contre la largeur de l'intervalle à 90 % de la tête. Un lot de 20 graines se ferait sur Narval, une tâche par graine, sur proposition à Essi. |
| 10 octies | Sorties de la couche 3 par Darcy à paramètres appris (décidé avec Essi le 2026-11-16, en cours) | Percolation `q = K_v · Se^c` et latéral `q = K_h · Se^c · sin(pente) · z3`, Se = θ/θs ; K_v, K_h et l'exposant de connectivité c appris par tronçon, en log10, sur des plages très larges, sans carte ni prior. Remplace la vidange à constante de temps (2 et 3 jours), le seuil de capacité au champ, le plafond et la règle de drainage. Motifs : la granulométrie ne prédit pas la conductivité (compaction, structure) ; l'exposant de Campbell 2b+3 tiré de la texture affamait la recharge fin octobre (R424 à R426) ; le plafond « physique » par matériau du 2026-11-16 (R564, passe avant 0,875 contre 0,845) n'était qu'une table de manuel posée sur une loi empirique, code gardé mais inutilisé. |
| 10 nonies | Suites de 10 octies, notées le 2026-11-16 | (1) Étranglement de la recharge par la nappe (`groundwater.water_table_coupling`, éteint) : n'a de sens qu'avec une nappe locale ; aujourd'hui lit de la rivière à 5 m, porosité de drainage 0,05 et charge de référence 2 m sont uniques pour la province. (2) Topographie à l'intérieur du tronçon (forme de TOPMODEL, LiDAR) pour la part du tronçon où la nappe affleure : la meilleure physique à terme pour l'aire contributive. (3) L'exposant de Campbell tiré de la texture gouverne encore les échanges entre les couches 1, 2 et 3 du clone : à revoir après la couche 3. (4) Constantes posées de `SPILL_GW` (capacité 65 mm, référence 80 mm) et porte de gel de la percolation (facteur 0,5). (5) Déficit d'été (juillet-août à 0,77 et 0,85 de l'observé sur la province) et réponse quasi nulle aux orages d'été : le plus gros défaut mesuré, qu'aucun essai sur la couche 3 n'a corrigé. |
| 10 decies | Modèle de référence par apprentissage profond, à côté de meandre (décidé avec Essi le 2026-11-16) | Des collègues obtiennent, avec un LSTM et deux petits CNN (ERA5, température moyenne et précipitation journalières, huit attributs statiques, MNT et accumulation de MERIT-DEM ; entraîné sur 161 bassins, testé sur 5 bassins jamais vus), un KGE moyen de 0,81 sur les quatre bassins que nous partageons (Nicolet 030103, du Nord 040110, Bécancour 024003, L'Assomption 052219), contre 0,79 pour le modèle figé de meandre sur 2022-2024, stations pourtant vues à l'entraînement ; leur Q50 d'août reste à moins de 15 % de l'observé, le nôtre à −32 à −54 % sur trois des quatre. Pas de branche de meandre : les greffes passées (GRU temporel, correcteur résiduel, têtes) n'ont rien apporté et ont été retirées le 2026-10-23, et un modèle à l'exutoire n'a ni réseau, ni tronçon, ni état, ni identifiabilité. À la place, un dépôt séparé (ou meandre-analyse) avec NeuralHydrology (Kratzert et coll.) : CaSR moyenné par bassin jaugé, nos attributs, nos 144 stations, 2022-2024, notre Q2-7, et une validation croisée par bassins. Usages : (1) une barre honnête aux exutoires ; (2) un diagnostic : là où le LSTM bat meandre de façon systématique (une saison, un type de bassin), l'information est dans les données et c'est la physique qui la perd. En face, mesurer meandre en bassin non jaugé (pli spatial `ETL_FOLD`), jamais fait sur le modèle actuel. Plus tard seulement, si l'écart reste grand : même routage, mêmes données, même perte, colonne verticale remplacée par un LSTM, pour chiffrer ce que la colonne physique coûte en précision et rapporte en identifiabilité. Demander aux collègues leur modèle, leur période de test et leur définition du Q7-2. |
| 11 | Entraînement en deux étapes (non prioritaire) | Étape 1 : les paramètres identifiables par une observation indépendante (fonte et seuil pluie-neige par la neige au sol et NEISIM, coefficient cultural par MOD16 centré, vidange de la nappe par les récessions observées, porosités et conductivités par la texture) s'apprennent sur ces observations, pas sur le débit ; étape 2 : figés ou retenus par un rappel serré, les paramètres empiriques difficilement identifiables (part des lacs, exposants, routage) s'apprennent sur la perte de débit. Motif : de zéro, les réglages des lacs dérivent pour absorber d'autres erreurs (R510). D'abord la sonde de sensibilité (`meandre/probes/sensitivity.py`, minutes) pour mesurer quelle observation contraint quel champ ; puis un essai sur un territoire, peu d'époques. Traite l'identifiabilité, pas l'absence de mécanisme de découplage. |
| 11 | Revue de la physique du 2026-11-18 (R576) : défauts à réparer, chacun jugé d'abord en passe avant sur le modèle figé | Ordre par levier ; un banc analytique par pièce avant tout entraînement (11 bancs) ; un seul réentraînement une fois le lot posé |
| 11 a | Routage : temps de parcours tiré de la géométrie | Aujourd'hui un réservoir linéaire par tronçon (C0 et C1 sur le même débit amont), K et x non séparables, retard nul pour K ≤ 7,5 h, mêmes bornes de 100 m à 70 km. Rétablir la translation (débit amont de la veille), K = longueur / célérité, célérité apprise ou tirée de la pente. Banc : impulsion dans une chaîne de tronçons de longueurs connues ; critère : temps d'arrivée du centre de masse = somme des longueurs / célérité, masse conservée |
| 11 b | Routage : état des rivières et file de versant conservés entre les blocs d'entraînement | `Q_out_prev` et la file repartent de zéro à chaque appel de `simulate`. Critère : simulation en deux blocs identique à la simulation continue, au bit près |
| 11 c | Évaporation de l'eau libre, des lacs, des milieux humides et de la nappe séparée du K_c et de la phénologie des feuillus | Critère : sur un nœud tout en eau, évaporation = coefficient d'eau libre × ETP toute l'année ; passe avant sur les bassins à lacs, étiage de septembre à novembre |
| 11 d | ETR totale plafonnée par l'ETP : extraction de la nappe (0,15 × ETP sans regard de la demande satisfaite), milieux humides comptés deux fois (classe « humides » du sol et réservoir) | Critère : ETR ≤ ETP sur chaque nœud et chaque jour du banc ; audit de bilan |
| 11 e | Longueur de versant dans l'écoulement latéral (couche 2, et toute forme en K·sin(pente)·z) | Longueur = aire locale / (2 × longueur de rivière), par tronçon. Critère : K latéral appris dans la plage des conductivités publiées, anisotropie K_h/K_v bornée |
| 11 f | Couche 3 et nappe : constantes uniformes (3 j, 2 j, 1,5 mm/j × (S/100 mm)², seuil de débordement 65 et 80 mm) | À relier à des grandeurs par tronçon (pente, densité de drainage, dépôt) ou à assumer comme conceptuelles ; K_sat_3 n'est lu que par max(k2, k3) ; exposant de récession mesuré non activé. Suite de 10 nonies |
| 11 g | Gel de Rankinen : relaxation exacte (1 − exp(−taux)) et amortissement nival qui ne rappelle pas le sol profond vers 0 °C | Relaxation exacte chiffrée : 0,8439 contre 0,8454 sans réentraînement. Banc : profil contre la solution analytique de la diffusion sous forçage sinusoïdal ; critère : température à 1 m en été dans la plage mesurée (10 à 14 °C). La viscosité et le frein de transpiration lisent ce profil |
| 11 h | Porte de gel : inactive sous la neige (seuil de 10 mm), et amplitude 1 qui ferme tout le profil pour 15 cm de gel | Critère à poser sur la réponse observée aux pluies d'automne et aux redoux |
| 11 i | Sous-pas du sol : mesurer la part du jour non traitée (`temps_non_traite`) par tronçon et par mois sur le modèle figé | Une passe avant. Si la part dépasse quelques pour cent sur les sols perméables : critère de Courant sur le schéma semi-implicite ou plafond d'itérations relevé. Banc : 64 contre 3 000 sous-pas |
| 11 j | Neige : taux global × C_f non séparables, prior de C_f sur un facteur qu'il n'est plus ; seuil pluie-neige de calage | Critère : un seul paramètre de fonte par tronçon, comparé aux plages publiées (1,5 à 8 mm/°C/j) |
| 11 k | Pompage souterrain sans plancher de stock, stock de nappe écrêté à 250 mm, courbe de rétention unique pour tous les tronçons, rayonnement net (émissivité, albédo 0,23 sur conifères), réglages morts (`saturated_area_exponent`, `free_recession`), lacs routés à un jour de retard et stock détaché du gradient | Défauts de second rang, à traiter avec la pièce voisine |
| 11 l | Capacité au champ comme seuil d'écoulement : la retirer au profit de l'écoulement de Richards (demande d'Essi, ouvert le 2026-11-25, non prioritaire avant le 1er décembre) | La capacité au champ est une convention d'agronomie (teneur en eau à une succion choisie, −33 kPa), pas une propriété du sol, et le sol s'écoule selon l'équation de Richards, sans porte à une succion fixée. Elle sert pourtant de seuil codé en dur : `_storage_above` (`soil_processes.py`) coupe à zéro tout ce qui est sous θ_fc, d'où l'épaisseur saturée de `BASE_DUPUIT` aux couches 2 et 3, les vidanges à seuil et la saturation relative « field_capacity ». Le flux est continu, sa dérivée saute au seuil : avec un sous-pas d'une journée, c'est là que la couche 3 du tronçon GASP n°1802 oscillait (R664, R665 ; la raideur est corrigée par `column.implicit_outflows`, le seuil reste). Essai antérieur sans seuil : Darcy en K·(θ/θs)^c (10 octies, R565 à R575), jeu égal, l'exposant poussé vers 100 refabriquait un seuil. Piste : flux vertical et latéral tirés de la courbe de van Genuchten déjà apprise, sans constante ajoutée, par exemple épaisseur saturée déduite de l'équilibre hydrostatique au-dessus d'une nappe perchée, et écoulement non saturé K(θ) partout. Banc : drainage d'une colonne contre une solution de Richards sur maillage fin (vidange libre, puis versant de Dupuit) ; critère : teneur en eau et flux sortant à quelques pour cent sur toute la décrue, sans seuil. Puis passe avant du modèle figé et lot du prochain réentraînement. |
| 11 m | Validation croisée par stations retirées, ÉTAPE DE FIN DE PROJET (décidé avec Essi le 2026-11-25) | Cinq entraînements provinciaux de zéro, chacun sans les stations d'un pli, sur le modèle ARRÊTÉ seulement : sur un modèle en chantier, ils seraient périmés avant d'être lus. Outils prêts : `trainer.held_out_stations` (retire les stations de l'entraînement ET de la validation, qui choisit le point de reprise ; `ETL_FOLD` ne les retirait que de l'entraînement), plis identiques à ceux du GRU témoin (`experiments/lstm-benchmark/plis/`, permutation de graine 0), liste Narval `.runs/alliance/taches-plis-gru.list` (à mettre à jour sur la recette finale). D'ici là, la comparaison au GRU oppose le GRU sur stations jamais vues à meandre sur stations vues, avantage à meandre, à dire comme tel. |

## Ordre de priorité au 2026-10-06

L'ordre du 30 septembre est remplacé. Deux défauts de l'entraîneur ont été corrigés le 6 octobre : les prélèvements n'entraient pas dans l'entraînement, et la référence du terme MOD16 centré n'était jamais posée au pilote régional. La Montérégie entière, jamais relancée après la semaine de banc sur la Châteauguay, sort à 0,55 de KGE. Le détail est au registre, entrées du 5 et du 6 octobre.

| rang | chantier | raison du rang |
|---|---|---|
| 1 | Portage au pilote régional de ce que le banc a établi (14) | Drainage agricole et temps de transfert appris n'étaient dans aucune recette de territoire ; la Montérégie en file sur Ubuntu avec les deux, les épreuves de Narval sur deux graines |
| 2 | Répartition entre écoulement rapide et écoulement de base (11, rouvert) | Le modèle plafonne l'écoulement de base vers 0,60 là où l'observé atteint 0,70 ; K_c compense en évaporant moins et le volume monte ; aucun attribut reçu par le champ ne distingue ces bassins |
| 3 | Excès d'hiver (nouveau) | Deux mécanismes : nappe trop forte en décembre-janvier au nord, fonte trop précoce vers l'hypodermique en février-mars au sud ; porte de gel sur la nappe en épreuve |
| 4 | Dépôts quaternaires comme attributs du champ (nouveau) | Signal partiel sur l'écoulement de base, carte muette au nord ; en épreuve sur Narval |
| 5 | Carte provinciale de la reconstruction des débits (livrable) | Quatorze territoires en chaîne sur Ubuntu, province complète le 8 octobre au soir |
| 6 | Les chantiers du 30 septembre non cités ci-dessus | Inchangés, dans l'ordre d'alors |

## Ordre de priorité au 2026-09-30

L'ordre du 16 septembre est remplacé. La semaine du 25 au 30 septembre a été passée sur le banc d'essai de sous-bassin, sans simulation provinciale. Les deux bassins d'essai font 1 163 km² en Outaouais et 2 492 km² en Montérégie. Elle a déplacé le levier principal vers l'eau souterraine et l'étiage, et ouvert quatre chantiers. Le détail mesuré est au registre des hypothèses, entrées du 25 au 30 septembre.

| rang | chantier | raison du rang |
|---|---|---|
| 1 | Plancher d'étiage et nappe identifiable (11) | L'étiage est entièrement dans la nappe, ses constantes ne sont pas identifiées par le débit, et la sensibilité aux prélèvements en dépend |
| 2 | Configuration unique et portage au pilote régional (14) | Une même configuration vaut pour les deux territoires sur des années jamais vues ; trois crochets manquent au pilote |
| 3 | Plafond de percolation spatial (5 ter, rouvert) | Propriété du dépôt ; 2 mm/j en Outaouais, 4 en Montérégie, à porter par le champ |
| 4 | Lacs (12) | Un bassin riche en lacs est lissé deux fois trop, et l'évaporation des plans d'eau manque les jours secs |
| 5 | Couches pédologiques de l'IRDA (1) | Inchangé ; prépare la ronde |
| 6 | Neige mesurée au sol (2) et NEISIM (2 bis) | Inchangé ; prépare la ronde |
| 7 | Pointes annuelles sur la longue fenêtre (15) | Défaut ancien de la génération, visible dès que la fenêtre dépasse un an |
| 8 | Prochaine ronde de modélisation (5) | Après les chantiers 1 à 4, avec le terme MOD16 centré et les prélèvements dans le banc |
| 9 | Enveloppe probabiliste après 2022 (3), coût de la simulation (4), MRCC6 (6) | Inchangés |
| 10 | Données candidates pour l'identifiabilité (10) | Les puits en corrélation mensuelle ne séparent pas les réglages de nappe ; SWOT et la conductivité restent à mesurer |

Deux acquis de la semaine changent le protocole de tous les chantiers. Le schéma linéairement implicite du sol rend l'apprentissage reproductible : deux graines donnent le même résultat au centième, là où elles s'écartaient de 0,28 de KGE. Et le banc d'essai charge désormais les prélèvements réels par défaut, puisque les débits observés les contiennent.

## 1. Couches pédologiques de l'IRDA et gestion agricole de l'eau

Pourquoi. Le champ spatial ne reçoit que trois pourcentages granulométriques pour décrire le sol, et deux petits bassins voisins reçoivent presque sûrement les mêmes. Le KGE médian vaut 0,526 sous 100 km² contre 0,763 entre mille et trois mille. Sur 69 stations couvertes par l'IRDA, le biais de volume suit le matériau parental, que le modèle ne reçoit pas. Sa corrélation de rang avec la part de till vaut -0,52 à aire contrôlée.

Ce que l'IRDA donne. La couverture pédologique au 1:20 000 porte la classe de drainage naturel, le matériau parental et l'affleurement rocheux. D'autres couches de l'IRDA sont à inventorier et à ingérer par la même voie.

La couverture est partielle et inégale selon la région. En moyenne par tronçon, elle vaut 86 % au Saint-Laurent sud-ouest, 47 % en Montérégie et 32 % en Outaouais aval. Elle tombe à 21 % en Gaspésie, 11 % au Saint-Laurent nord-ouest et 7 % au Saguenay. Elle est nulle ou presque sur la Côte-Nord, en Abitibi et en Outaouais moyen. Chaque couche entre donc comme une composition par tronçon : parts de chaque classe, plus une part non cartographiée. Une variable mise à zéro là où la donnée manque confondrait sol inconnu et classe absente. L'absence n'est pas aléatoire, l'IRDA ayant surtout cartographié les terres agricoles.

Épreuves du 2026-09-16, sans simulation. Le croisement comptait mal l'aire des unités hydrologiques en plusieurs morceaux ; corrigé. Depuis le géopaquet 2026_01, texture en ilr, drainage, perméabilité, contact lithique et sols organiques sont calculés par tronçon. Les attributs actuels ne les prédisent pas, R² hors bloc spatial de 0,09 à 0,37, et 40 % des voisins que les attributs actuels confondent sont distingués. Structure et groupe hydrologique sont dérivés de la texture et de la perméabilité, donc retirés. Ajouter les colonnes avec des poids nuls laisse le modèle intact, et leurs poids reçoivent un gradient.

Gestion agricole de l'eau. La classe de drainage est celle du sol naturel, pas la présence de drains souterrains, posés surtout dans les sols mal drainés. En Montérégie, le drainage artificiel, les bassins de rétention et l'irrigation modifient la réponse des petits bassins. Quatre des six stations les moins bien reproduites y sont, entre 46 et 246 km². Ces pratiques demandent une autre source, par exemple la superficie drainée du Recensement de l'agriculture, à vérifier.

Critère de réussite. La carte des classes se lit dans le champ appris, et le KGE médian des bassins de moins de 100 km² progresse sans dégrader les autres. Contrôle du masque : masquer des zones cartographiées ne change pas la simulation plus que l'écart entre deux graines.

## 2. Neige mesurée au sol

Pourquoi. Le débit d'hiver observé est reconstruit sous glace sur 49 à 95 % des jours et ne peut pas servir de cible. La masse de neige mesurée au sol le peut. La cible CanSWE est construite, rattachée au réseau et vérifiée depuis août 2026, mais son poids vaut zéro.

La cible est la masse, pas le calendrier. Sur quatre sites du Saguenay et six hivers, le champ non entraîné rend 0,75 de la neige observée en janvier, 0,66 en mars et 1,00 en avril. La date de disparition est correcte ; c'est l'accumulation qui manque, d'un tiers au maximum hivernal.

Couverture. Sites avec au moins cinq relevés en période de fonte : Outaouais 76, Saint-Laurent nord-ouest 30, Saguenay 22, Gaspésie 22, Côte-Nord B 21. Les autres régions en ont peu : Abitibi 7, Côte-Nord C 5, Montérégie 1, Saint-Laurent sud-ouest 0. Un indicateur territorial étend la cible aux régions sans station. Un modèle à gradient boosté prédit la masse au maximum avec 0,77 de variance expliquée, validé en retirant des stations entières.

Représentativité. Entre stations voisines à moins de 50 km, la masse au maximum diffère de 21 % en médiane. Le poids ne peut pas être uniforme : la densité de sites varie d'un facteur cent entre régions.

Ce qu'il faut mesurer avant de l'activer. Une paire appariée sur l'Outaouais, avec et sans la contrainte, jugée sur la masse, sur le calendrier de la crue printanière et sur l'évapotranspiration, jamais sur le KGE seul.

Critère de réussite. La masse simulée se rapproche des relevés sans dégradation de l'évapotranspiration satellitaire ni du stockage gravimétrique.

## 3. Enveloppe probabiliste après 2022

Pourquoi. Sur 2022-2024, la tête de quantiles couvre 0,85 de l'intervalle annoncé à 0,90 et 0,42 de celui annoncé à 0,50. Le diagramme de Talagrand est plat sauf sa dernière classe, à 9,7 % contre 5 attendus. Deux régions décrochent des deux côtés. Au Saguenay, 18 % des observations tombent sous le quantile à 5 % et 24 % au-dessus de celui à 95 %. En Abitibi, ces parts valent 18 % et 16 %. Une enveloppe ajustée avant 2022 ne couvrait déjà que 0,61 au Saguenay : le changement de régime est la cause probable, non établie.

Ce que le chantier demande. Séparer l'effet du régime de celui de la tête. Ajuster la tête sur 2019-2021 puis la juger sur 2022-2024, contre un ajustement sur 2001-2018. Si le régime domine, conditionner la tête sur une variable du climat récent plutôt que sur les seuls paramètres du champ.

Critère de réussite. Couverture de l'intervalle à 90 % entre 0,85 et 0,95 dans chaque région, et dernière classe du diagramme de Talagrand sous 7 %.

## 4. Coût de la simulation provinciale

Pourquoi. Sur la RTX 2000 du poste, l'évaluation d'une région prend 18 minutes, dont 54 secondes de mise en place. Chronométré sur LABI le 16 septembre, ce temps est le même avec les données sur le disque Windows ou sur celui de WSL. Les lectures ne sont donc pas en cause. Une mesure du 15 septembre inscrite dans la colonne attribue 8,5 minutes à la compilation du sol et 5,5 minutes à la simulation. La compilation est refaite pour chaque taille de région.

Ce que le chantier demande. Mesurer LABI deux fois de suite avec `MEANDRE_COMPILE_DYNAMIQUE=1` et un même cache de compilation, pour séparer compilation et simulation. Puis mesurer si deux régions tiennent ensemble sur le GPU, dont l'utilisation plafonnait à 33 %.

Critère de réussite. Le Québec entier, scénario géré, en moins de deux heures sur le poste, à KGE identique au millième.

## 5. Prochaine ronde de modélisation

Pas avant le livrable du 2026-09-30 : une simulation globale ne se relance qu'une fois les couches pédologiques et la neige mesurée prêtes, pour n'en payer qu'une.

Protocole d'optimisation.

Pourquoi. Les modèles du 15 septembre ont été entraînés sans `MEANDRE_PAS_PAR_BLOC=1`. Le pilote fait alors un seul pas d'Adam par époque, sur les gradients accumulés de tous les blocs. Trente époques valent trente pas, dont cinq à taux réduit par la montée progressive.

La tête de quantiles entraînée ainsi le 16 septembre n'avait bougé que de 0,004 depuis son initialisation. La couverture de l'intervalle à 90 % valait 0,37. Avec un pas par bloc et un taux de 1e-2, elle vaut 0,85 sur 2022-2024.

Le modèle déterministe a subi le même protocole. Ses paramètres restent donc proches de leur départ : calage d'Hydrotel pour le sol, valeurs de littérature ailleurs. Les verdicts du 15 septembre sur le terme des variations restent des comparaisons appariées valides, mais ils portent sur des modèles presque non entraînés.

Ce que la ronde demande. Refaire les deux versions, avec et sans le terme des variations, avec un pas par bloc sur les quatorze régions, et y intégrer les chantiers 1 et 2. Entraîner ensuite la tête de quantiles sur chacune. Le script `reference_variations.sbatch` ne demande que l'ajout de la variable. Le registre avertit que ce réglage change les paramètres physiques obtenus : l'épreuve doit donc garder les modèles actuels comme témoins.

Coût. Une nuit sur Narval pour le modèle déterministe, une heure pour la tête.

Critère de réussite. Le KGE médian par région ne recule pas, la plus longue suite plate reste sous 35 jours en médiane, et le rapport des pointes reste entre 0,8 et 1,2. Les paramètres appris s'écartent de leur départ, mesuré sur la norme des lignes de sortie du champ.

Poids du terme des variations d'un jour.

Pourquoi. À un poids de 1,0, le terme raccourcit les plateaux d'hiver et relève le KGE dans sept régions sur neuf. Il abaisse toutefois les pointes là où elles étaient correctes : de 1,04 à 0,81 en Outaouais aval et de 0,86 à 0,72 au Saguenay. Un poids plus faible conserverait vraisemblablement le gain sur les plateaux.

Ce que la ronde demande. Ces mesures portent sur des modèles à trente pas : le poids se rejuge dans la ronde, d'abord sur l'Outaouais aval et le Saguenay.

Critère de réussite. Dans ces deux régions, les suites plates ne rallongent pas et les pointes simulées valent au moins 0,8 de l'observé.

## 5 bis. Drainage de la couche profonde, et nappe libre — LE VERROU EST LEVÉ, RESTE LE DÉBIT

Ouvert le 2026-09-18 sous le titre « temps de séjour de l'aquifère ». Ce titre était faux et le chantier a changé de nature le 2026-09-19.

Ce qui est écarté. Le temps de séjour de l'aquifère, son coefficient de récession et la forme de sa loi stock-débit ne sont PAS en cause : en les gardant tels quels et en corrigeant seulement le drainage du sol, le maximum de nappe tombe sur le mois observé, l'amplitude de stock atteint 60 mm dans la plage visée de 13 à 130, et la corrélation des anomalies passe de -0,34 à +0,48 avec un puits sur trois au-dessus de 0,5. Le réservoir fonctionnait ; sa nourriture ne suivait pas.

La cause racine. La couche 3 retenait 289 à 465 mm d'eau gravitaire en permanence selon le territoire, cinq à six fois la recharge annuelle, faute d'un exutoire à la bonne constante de temps. D'où aucune capacité disponible à la fonte, une teneur en eau qui ne variait pas de plus de trois pour cent, donc une recharge plate culminant en août, et un sol saturé neuf jours sur dix qui resserrait la condition de Courant au point de laisser 62 % des journées d'avril non calculées. Trois défauts, une cause.

Ce qui reste à faire, dans l'ordre.

Fixer le plafond de percolation du substratum, qui règle le volume sans toucher à la saison : le maximum reste en avril pour tous les plafonds essayés, seul le volume annuel bouge, de 48 mm par an à 0,25 mm par jour de plafond jusqu'à 371 à 4 mm par jour. La plage utile de 0,5 à 2 mm par jour vise les 100 à 250 mm par an plausibles et correspond à un till silteux. Critère : retrouver le KGE du témoin, 0,654 en Outaouais et 0,677 au Saint-Laurent nord-ouest, sans perdre la phase ni l'amplitude de nappe.

Rendre ce plafond SPATIAL, avec un test d'identifiabilité posé sur une grandeur OBSERVÉE. L'indice d'écoulement de base mesuré sur les hydrogrammes par le filtre de Lyne et Hollick vaut 0,58 en médiane sur les 16 stations de l'Outaouais et 0,54 sur les 25 du Saint-Laurent nord-ouest, contre 0,10 et 0,13 produits par le modèle retenu. Sa dispersion est surtout INTRA-régionale, de 0,39 à 0,76 en Outaouais contre 0,04 d'écart entre les deux médianes régionales. Un plafond uniforme ne peut donc pas la reproduire. Le test : la géologie du socle et les dépôts de surface, ingérés le 2026-09-18, expliquent-ils une part de ce facteur deux entre stations voisines ? Si oui, le plafond se prédit par le champ et l'identifiabilité est démontrée sur une observation et non sur un paramètre ajusté. Si non, ce ne sont pas les bonnes covariables. Préalable technique : l'appariement station-tronçon existe à l'exécution du pilote mais n'est enregistré nulle part, il faut le sortir.

Rendre ce plafond SPATIAL et prédit par le champ, à partir des dépôts de surface et de la géologie du socle ingérés le 2026-09-18. C'est le gain d'identifiabilité du chantier : un paramètre qui a un sens physique, une plage connue, et des covariables non redondantes.

Activer le terme de perte sur les niveaux mesurés, livré et branché, et vérifier qu'il tient la phase pendant que le débit se recale.

Reprendre l'audit de fermeture du bilan avec la pile complète, deux termes nouveaux y entrant : le drainage gravitaire et l'évapotranspiration prélevée sur la zone saturée.

Critères d'acceptation du réglage, en cinq points, le dernier étant éliminatoire. Amplitude et phase de la nappe ensemble : corrélation médiane des anomalies mensuelles au-dessus de 0,5, maximum simulé en avril ou mai, amplitude de stock entre 13 et 130 mm. Partition de la production plausible : écoulement de base entre 0,4 et 0,6 du débit, hypodermique entre 0,3 et 0,4. Réduction de l'écart de volume d'avril, qui vaut -7,0 pour cent du total annuel au témoin et se rend en mai, juin et juillet ; c'est la mesure la plus directe puisqu'elle porte sur les débits observés. Ni le KGE ni les cibles satellitaires ne reculent. Et la PART DE JOURNÉE NON TRAITÉE reste proche de zéro : une configuration qui laisse la couche 3 se resaturer retrouve la troncature du schéma, et son KGE remonte alors en revenant au régime d'artefact plutôt que par une meilleure physique. Le plafond de substratum seul récupère 0,646 de KGE avec une part non traitée de 0,236, contre 0,001 pour le drainage gravitaire seul ; les seules configurations saines à ce jour portent la sortie latérale.

Quatre boutons, quatre grandeurs, chacun avec sa prise. La constante de drainage vide la couche. Le plafond de substratum fixe la part d'écoulement de base. Le multiplicateur latéral fixe la part hypodermique. Et le temps de séjour de l'aquifère fixe l'amplitude de la nappe : il avait été écarté à juste titre le 2026-09-18, puisqu'avec une recharge plate il ne crée aucune saison, mais avec une recharge qui culmine en mai il devient le bouton d'amplitude. Calcul du 2026-09-19 : à 89 mm de recharge annuelle, l'amplitude de stock sature vers 37 mm et cent jours de temps de séjour suffisent à placer le maximum en mai avec vingt jours de retard.

Ronde appariée, à faire sur le SAINT-LAURENT NORD-OUEST et non sur l'Outaouais. Mesure du 2026-09-19 : le réseau de l'Outaouais ne transmet que 23 à 27 pour cent de la nervosité produite par la colonne, contre 46 à 55 au Saint-Laurent nord-ouest, 43 pour cent de ses tronçons ayant leur temps de parcours collé à la borne de 48 heures. Juger une correction de la génération sur ce territoire revient à la juger à travers un filtre qui en absorbe les trois quarts.

Prédiction posée d'avance, vérifiable sans passe supplémentaire puisque le paramètre est déjà enregistré. Si la borne de Muskingum est saturée parce que le routage compensait une génération trop brutale, alors avec la colonne corrigée, qui ramène le ruissellement de surface de 0,86 à 0,11, la part de tronçons collés à la borne doit diminuer nettement dans le bras expérimental. Si elle reste saturée, le besoin de retard vient d'ailleurs, vraisemblablement des pseudo-lacs importés comme réservoirs actifs, et les deux chantiers restent indépendants.

Ce qui reste ouvert. Le couplage par étranglement livré le 2026-09-19 n'a aucun effet tant que le drainage est lent, et n'a de sens qu'une fois le drainage gravitaire actif, où il empêchera la couche de se vider dans une nappe déjà haute. La corrélation des anomalies plafonne à 0,48 sans calage. Et l'identifiabilité spatiale de la porosité de drainage n'est toujours pas démontrée.

## 5 ter. Spatialiser le plafond de percolation — REFERMÉ LE 2026-09-21, pour une raison physique

Ouvert le 2026-09-20 après que la mesure eut coupé le chantier en deux.

Ce qui est décidé par la mesure. Sur 95 stations de cinq territoires, chacun prédit par un modèle ajusté sur les AUTRES, la texture du sol explique la part souterraine du débit à +27 % contre le témoin qui prédit la moyenne, la géologie du socle à +3 % donc rien, le relief LiDAR à +11 %. Les six profondeurs de SIIGSOL sont redondantes : trois coordonnées d'une seule suffisent, et les empiler toutes ramène le gain à +17 %. Mais AUCUNE covariable ne prédit la dynamique : l'exposant de récession sort à −8 %, les temps de vidange à +3 % et −19 %. Les attributs de terrain disent combien d'eau passe par le souterrain, pas à quelle vitesse elle revient.

Ce qui est livré. Le plafond de percolation du substratum est la quarante-troisième sortie du champ spatial, construite pour rendre exactement sa référence de 1 mm/jour à sortie brute nulle, donc sans effet sur un ancien point de reprise. Un profil de sol déclaré peut la nommer au lieu de donner un nombre, et le plafond devient une valeur par tronçon. Profil `pile-spatiale` dans `.runs/quebec/config/soil-profiles.toml`.

Ce qui reste. Vérifier en entraînement que le champ apprend effectivement un plafond structuré par la texture, et non un plafond uniforme déguisé ; l'épreuve est le transfert entre territoires, pas le KGE. Décider ensuite du sort de l'exposant et des constantes de temps, qui restent uniformes faute de covariable : soit les laisser ainsi, soit les rendre libres par nœud et les contraindre par les niveaux de puits, qui identifient la présence et la phase du mécanisme sans en identifier les paramètres.

Borne du gain, à dire d'avance : une prédiction PARFAITE de la part souterraine ferait passer l'erreur de transfert de 0,070 à 0,051, sur une grandeur dont l'écart-type vaut 0,080. Le chantier ne peut donc pas rapporter beaucoup, et c'est une raison de le garder petit.

POURQUOI IL SE REFERME, le jour même. Remarque d'Essi : la granulométrie ne gouverne pas le drainage, deux tills de même texture pouvant différer de plusieurs ordres de grandeur en conductivité selon leur COMPACTION. Trois mesures ont suivi et se recoupent.

Le +27 % de la texture était du transfert ENTRE territoires. Repris en validation croisée interne, il tombe à +5 % en moyenne et à −19 % en Montérégie, alors que la dispersion de l'indice d'écoulement de base est à 63 % intra-territoriale. La texture explique donc ce qui distingue les territoires, pas ce qu'un champ doit reproduire.

Le champ spatial, mis devant ce descripteur, a appris un motif POSITIONNEL : la variation de son plafond est expliquée à 0,67 par les seules coordonnées et à 0,30 par la texture. Il ne s'est pas trompé, on lui offrait un signal faible.

Le rang de drainage de l'IRDA, qui décrit la structure et non la granulométrie, est meilleur là où il existe, +4 % contre −19 % pour la texture en Montérégie. Mais sa couverture s'arrête au sud agricole, deux territoires sur quinze au-dessus de la moitié, médiane provinciale NULLE.

CE QUI REMPLACE CE CHANTIER. Quand le facteur de contrôle n'est pas cartographié, un descripteur faible vaut moins qu'un paramètre LIBRE par nœud contraint par des observations. La machinerie existe déjà, l'effet aléatoire additif par nœud, et deux observations la contraignent : les niveaux du réseau de puits et l'exposant de récession mesuré par territoire. Le code livré reste utile, le plafond étant désormais une sortie du champ que l'on peut laisser libre au lieu de la faire prédire.

---

## 5 quater. Fonction de perte : retirer la redondance — OUVERT, l'outil est livré

Ouvert le 2026-09-20 sur une remarque d'Essi : la perte porte le KGE, l'écart quadratique et le biais, soit plusieurs fois la même information.

Mesuré, sans aucune simulation, sur 32 stations et 9 déformations (`.runs/quebec/loss-redundancy.py`) : huit termes de débit, mais trois directions indépendantes portent 90 % de leur variation. Le KGE est expliqué à 96,9 % par les autres, l'écart quadratique à 99,1 %, les pics à 98,5 %. Écart quadratique et pics corrèlent à 0,99 : ce sont pratiquement le même terme, pesant 0,1 et 0,5. Seuls le biais de volume et le soutien d'étiage sont distincts, et le soutien d'étiage, plus grand angle mort de la recette à 48,2 %, est à poids NUL. C'est la grandeur que le projet vise.

Livré : `w_r`, `w_beta` et `w_gamma` portent séparément les trois facteurs du KGE, à poids nuls par défaut, exposés par le pilote. À nombre de termes égal, cinq contre cinq, la recette en vigueur laisse 14,2 % de manque moyen et la version décomposée 2,8 %.

Reste : choisir la recette et la mesurer en entraînement. Candidat à égalité de termes, calendrier, volume, amplitude, soutien d'étiage, variations journalières. L'issue à énoncer d'avance : si la version décomposée ne change pas le tenu de côté mais réduit la dispersion entre tirages, elle est retenue, la reproductibilité étant le critère qui a servi pour les contraintes auxiliaires.

---

## 2 bis. NEISIM, neige et apport au sol sur grille — OUVERT le 2026-09-21

Fourni à l'interne par le gouvernement du Québec. Quatre fichiers, 8,4 Go, couvrant tout le Québec méridional de 1980 à 2025, soit quarante-cinq ans.

| Produit | Grandeur | Grille | Pas |
| --- | --- | --- | --- |
| EENEIG, deux versions | équivalent en eau de la neige, mm | 245 × 105, un dixième de degré | 3 heures |
| APPVER, deux versions | apport vertical au sol, mm | 733 × 313, environ trois kilomètres | 1 jour |

Ce que cela change par rapport à CanSWE. La couverture du réseau au sol est très inégale, 76 sites en Outaouais, 30 au Saint-Laurent nord-ouest, 1 en Montérégie et aucun au Saint-Laurent sud-ouest, si bien que la contrainte de neige n'existe aujourd'hui que par endroits. NEISIM couvre tout le domaine.

L'APPORT VERTICAL est le produit le plus intéressant, et ce n'était pas attendu. C'est exactement la grandeur que la colonne calcule en interne et que `SimDiagnostics` expose sous le nom trompeur de `snowmelt`, puisqu'elle contient l'apport total au sol et non la fonte. Une cible gridée sur quarante-cinq ans pour cette variable contraindrait le CALENDRIER de la fonte, qui commande la crue printanière, et pas seulement la masse accumulée. Aucune observation disponible ne le fait aujourd'hui.

RÉSERVE DÉCISIVE. NEISIM est un MODÈLE, pas une mesure, et l'employer comme cible imposerait ses biais aux nôtres. La question préalable, en cours de mesure, est de savoir s'il s'accorde aux relevés au sol du réseau CanSWE là où les deux existent. S'il s'en écarte autant que notre propre modèle, il n'apporte qu'une seconde opinion et n'a pas sa place comme cible. Banc : `.runs/quebec/neisim_contre_canswe.py`.

Le repère de comparaison est connu : le manteau simulé vaut 0,77 de celui du réseau au sol en mars sur l'Outaouais, et NEISIM 0,81, de sorte que l'écart est partagé par un modèle indépendant.

---

## 6. Forçage climatique MRCC6 et scénarios

Pourquoi. Le plan de travail prévoit une modélisation exploratoire selon des scénarios de prélèvements et de rejets. Le Modèle régional canadien du climat de sixième génération, développé à l'UQAM avec Ouranos, est la source régionale naturelle pour le Québec.

Ce qu'il faut comprendre avant de commencer. Un modèle climatique reproduit la statistique d'un climat, pas la météorologie d'une journée donnée. Il ne sert donc ni à l'entraînement ni à un calcul d'efficacité contre des débits observés. L'usage correct est d'entraîner sur la réanalyse CaSR corrigée, puis de simuler avec les sorties climatiques.

Ce que le chantier demande. Obtenir les six variables de la colonne au pas journalier, les interpoler aux tronçons, puis corriger leur biais contre CaSR sur une période commune. Cette correction est l'étape déterminante, le forçage fixant le plafond de performance.

Critère de réussite. Les signatures hydrologiques simulées sous le climat historique du modèle régional, après correction, sont compatibles avec celles obtenues sous la réanalyse.

Ce que la différentiabilité apporte. La dérivée du débit par rapport à chaque paramètre et à chaque variable de forçage est exacte. Une projection peut donc attribuer son changement à ses causes.

## 7. Voie positionnelle du champ spatial

Pourquoi. La voie des attributs interpole, mais celle de la position extrapole, et l'encodage de Fourier est périodique. Ses deux bandes les plus fines, de 150 et 75 km, sont plus courtes qu'une région.

Mesuré le 2026-09-14. Au transfert du Saguenay vers la Gaspésie, déplacer les positions de 277 km en médiane change les paramètres de 0,5 % en médiane. Les trois conductivités à saturation font exception, de 3,7 à 6,6 %. Le gradient attribue pourtant 45,7 % de la sensibilité à la position : le réseau s'appuie sur elle, mais la surface apprise est plate à grande échelle.

Priorité basse, décidée par Essi le 2026-09-14. À reprendre si un transfert lointain échoue sans explication. Le script est `audit_position.py`.

## 8. Enveloppe du scénario naturalisé

La passe naturalisée du pilote rejoue la simulation avec les prélèvements à zéro et les mêmes poids. Elle n'écrit pas les quantiles, et le second étage ne la déclenche pas. Une naturalisation probabiliste demanderait d'ajouter les quantiles à cette passe puis de reprendre le second étage : environ une heure de travail et une de calcul. Essi l'a jugée non nécessaire le 2026-09-15.

## Chantiers fermés le 2026-09-16

Fonction objectif non paramétrique. Mesurée sans entraînement le 2026-09-12, la version non paramétrique du KGE tolère davantage le lissage que la version usuelle. Le rabotage des pointes n'existe par ailleurs que dans les basses-terres, et le terme des variations y relève les pointes de la Montérégie de 0,74 à 0,98. La justification première du chantier est tombée.

Plateaux d'hiver. La perte rejette déjà un hiver figé sur toutes les stations. Ajouter le terme des variations fait passer la plus longue suite plate de 60 à 35 jours en médiane. L'absence des paramètres de gel dans les anciens points de reprise n'expliquait rien.

Cause du gradient non fini. Close le 2026-09-08 : la perte posait des NaN dans le débit simulé pour ignorer les observations manquantes, et leur rétropropagation contaminait le champ. Corrigé, test de non-régression écrit.

Modèle trop lissé et temps de transfert du routage. Un temps de transfert fixé par la longueur et la pente de chaque tronçon, éprouvé sur Narval le 2026-09-15, corrige les pointes. Il dégrade en revanche le KGE, la platitude et les suites plates. Le lissage ne concerne que les basses-terres ; ailleurs, le modèle est trop nerveux.

Erreur d'amplitude du forçage. La précipitation cumulée avant chaque pointe n'a pas de biais mesurable alors que le pic simulé vaut la moitié de l'observé. Le déficit est dans la transformation pluie-débit, et le rabotage qui motivait le chantier est localisé aux basses-terres.

Écoulement rapide d'été. Le modèle déployé produit déjà 53 % de son écoulement estival en ruissellement de surface, et l'excès d'infiltration sous-journalier n'ajoute que 0,6 point. Le canal de durée d'averse reste disponible, désactivé par défaut.

## 10. Données candidates pour l'identifiabilité — OUVERT le 2026-09-22, avec son critère

Le critère a changé, et c'est le résultat le plus utile de la journée. Ce qui compte n'est ni la résolution ni le volume : c'est le nombre de directions indépendantes qu'une source ajoute À CE QUE LES AUTRES PORTENT DÉJÀ. Mesuré sur l'Outaouais, au pas mensuel, l'apport propre de chaque source vaut sept pour le réseau de neige au sol, quatre pour les puits, deux pour le débit, et ZÉRO pour la gravimétrie, l'évapotranspiration MODIS et NEISIM. Les trois produits sur grille totalisent des dizaines de millions de valeurs et n'ajoutent rien.

La conséquence pour toute donnée candidate : un produit sur grille dérivé d'un modèle météorologique lisse portera presque sûrement une seule direction, quelle que soit sa résolution. Ce qui ajoute est un réseau de POINTS, ou un observable d'une autre nature que ceux déjà employés.

### Ce qui reste à prendre dans les données déjà détenues

Les puits écartés. Sur 186 puits du réseau de suivi, 88 passent les filtres : 81 sont captifs et 33 sont influencés par un pompage. Les influencés sont récupérables sans donnée nouvelle, puisque le modèle simule déjà les prélèvements ; il suffit de comparer le niveau simulé sous prélèvement au niveau mesuré. Les captifs mesurent une charge et non un stock, et demandent une physique de nappe captive, donc un chantier de modélisation et non d'acquisition.

Le déséquilibre entre territoires. L'Outaouais a 16 jauges et 110 sites de neige, le Saint-Laurent sud-ouest 41 jauges et 4 sites, la Montérégie 28 jauges et 1 site. Mais le Saint-Laurent sud-ouest compte 54 puits et la Montérégie 46, les deux plus riches du domaine. Une recette provinciale à poids fixes sur-contraindra ou sous-contraindra selon l'endroit ; les poids devraient suivre ce que le territoire porte réellement.

### Conductivité du Réseau-rivières — le meilleur candidat externe

Le défaut mesuré le 2026-09-22 est un déficit d'écoulement lent d'environ huit centièmes d'indice à variabilité égale, présent dans tous les modèles y compris avant tout entraînement. Il n'est mesuré qu'à travers un filtre numérique, lequel n'est qu'un proxy : la séparation par TRACEUR CHIMIQUE est la méthode physique du partage entre eau d'événement et eau pré-événement.

Le suivi physicochimique des rivières et du fleuve du ministère de l'Environnement mesure la conductivité et la température, de 2000 à 2023, sous licence CC-BY 4.0, en CSV. C'est un réseau de points, donc du bon côté du critère, et c'est un observable d'une nature que le modèle n'a jamais confrontée. Réserve : l'échantillonnage est un prélèvement ponctuel et non une mesure continue, ce qui interdit la séparation d'un hydrogramme de crue mais autorise la fraction saisonnière, qui est justement la grandeur en défaut.

Test qui dira s'il tient, et il se fait AVANT tout entraînement : apparier les stations de conductivité aux jauges, séparer par bilan de masse à deux composantes, et comparer la fraction lente obtenue à celle du filtre numérique. Si les deux s'accordent, le déficit de huit centièmes est confirmé par une seconde méthode et devient une cible. S'ils divergent, c'est le filtre qui est en cause et non le modèle.

### Altimétrie SWOT — pour les paramètres de routage, qui ne sont contraints par rien

Manning, les coefficients de Muskingum et la géométrie des tronçons ne sont observés que par le débit à seize jauges. SWOT mesure l'élévation et la pente de la surface libre par tronçon d'environ dix kilomètres et par nœud de deux cents mètres, depuis 2023, distribué par le centre de données océanographiques de la NASA. C'est une observation directe des objets que le modèle route.

LE TEST PRÉALABLE EST FAIT, ET IL EST CONCLUANT (2026-09-22). Un cycle complet de vingt-et-un jours, 54 granules et 267 Mo, donne les tronçons réellement observés :

| territoire | tronçons vus | dont au moins cent mètres de large |
| --- | --- | --- |
| Outaouais | 429 | 335 |
| Saint-Laurent nord-ouest | 382 | 210 |
| Saguenay | 274 | 152 |
| Saint-Laurent sud-ouest | 248 | 200 |
| Montérégie | 112 | 91 |
| Gaspésie | 64 | 20 |

Mille huit tronçons larges sur les six territoires, revisités tous les vingt-et-un jours depuis 2023. Le seuil que je m'étais fixé avant de regarder, quelques dizaines par territoire, est franchi d'un ordre de grandeur, et ce sont les cours d'eau principaux, donc là où le routage compte. Le banc est `.runs/quebec/swot_troncons_observables.py`.

CE QUI RESTE À MESURER AVANT D'ALLER PLUS LOIN, et c'est le critère du chantier : combien de directions INDÉPENDANTES ces mille tronçons portent. L'élévation de deux tronçons voisins de la même rivière est presque la même variable, et le compte brut ne dit rien. La mesure demande plusieurs cycles, donc quelques gigaoctets, à passer dans le banc d'apport propre. La réserve de durée demeure : trois ans de série contre vingt-cinq pour le débit.

### Ce qui est déconseillé, et c'est mesuré

Ajouter un produit satellitaire sur grille de plus. Les trois en place apportent zéro direction propre. Un quatrième dérivé des mêmes forçages météorologiques n'a aucune raison de faire mieux, et il coûtera de la mémoire sur une carte qui déborde déjà.

### La mesure qui trancherait vraiment, et que seul ce modèle peut faire

Tout ce qui précède mesure la redondance des SÉRIES. La grandeur qui répond à la question est le rang de la matrice de sensibilité des observations aux PARAMÈTRES : une source prédictible à partir du débit peut contraindre une combinaison que le débit ne contraint pas, puisqu'elle regarde une autre sortie du modèle. C'est ce qui s'est produit en mai, quand l'évapotranspiration et la gravimétrie ont décollapsé la partition verticale d'un facteur six à huit alors qu'elles n'ajoutent ici aucune direction. Le modèle étant différentiable, cette matrice se calcule. C'est le seul endroit où la revendication centrale du projet se vérifie en acte, et c'est le banc à écrire avant de télécharger quoi que ce soit.

## 11. Plancher d'étiage et nappe identifiable, ouvert le 2026-09-30

Pourquoi. Sur les deux sous-bassins d'essai, le minimum simulé de sept jours est trop haut de 9 à 15 %, alors que le débit moyen d'août est trop bas d'un tiers. Les jours sous le dixième centile observé sont sous-comptés d'un tiers à deux tiers. Le modèle dessine des étiages plus plats que le réel. Ce biais est de l'ordre de la signature d'un prélèvement de 3 à 5 % du débit moyen. C'est la grandeur que la gestion du manque d'eau doit résoudre.

Ce qui est établi. Le plancher se règle entièrement par la nappe libre, et chaque bassin veut un réglage différent. L'Outaouais veut une conductance doublée, la Montérégie l'exposant de vidange mesuré sur sa propre récession. Ces réglages donnent le même KGE avec des étiages qui diffèrent d'un tiers : le débit journalier ne les sépare pas. Les cinq puits recevables de la Montérégie, en corrélation mensuelle, ne les séparent pas non plus. Conductance, extraction et exposant sont désormais des scalaires apprenables du modèle.

Test qui dira s'il tient. Entraînement avec un terme de soutien d'étiage, sur deux graines. Les trois scalaires convergent vers la même valeur. Le minimum de sept jours, les jours sous le seuil et le volume d'août à septembre rejoignent l'observé, sans perte sur la crue. Si les graines divergent, l'étiage n'est pas identifiable par le débit. Il faut alors un paramètre mesuré par station, l'exposant de récession, ou une observation d'une autre nature.

## 12. Lacs, ouvert le 2026-09-29

Pourquoi. Sur un sous-bassin de 769 km² du Saint-Laurent nord-ouest, riche en lacs, toutes les configurations échouent. Le 99e centile vaut la moitié de l'observé et le KGE va de 0,35 à 0,43. Les six nœuds de lac routés comme des rivières rendent 0,08 de KGE et un tiers de la pointe. Les paramètres de lac sont appris par le champ spatial et ne sont contraints que par le débit à l'exutoire.

Une pièce manque. La fraction en eau d'un tronçon n'évapore que les jours de pluie, à hauteur de la pluie. Les nœuds de lac ne perdent rien de leur stock par évaporation. Sur un territoire où l'eau libre couvre une part notable de l'aire, l'évaporation estivale des plans d'eau manque presque entièrement.

Test qui dira s'il tient. Un nœud de lac perd chaque jour l'évaporation potentielle sur son aire. Le débit d'août du bassin d'essai, deux fois l'observé, rejoint l'observé sans que le printemps ne recule. Puis les paramètres de lac reçoivent une contrainte mesurée, courbe de tarage ou bathymétrie quand elle existe, au lieu d'être appris librement.

## 13. Prélèvements dans le banc d'essai et sensibilité, ouvert le 2026-09-30

Ce qui est établi. Les prélèvements nets de la base io-eau valent 1,7 % du débit d'août en Montérégie et 5 à 6 % en Outaouais. Ils n'expliquent pas le déficit d'étiage du modèle. La réponse du modèle à un prélèvement de test de 5 % du débit moyen se reproduit au centième d'une graine à l'autre. Elle vaut vingt à trente fois la dispersion. Un prélèvement en surface abaisse le minimum de sept jours de 16 à 32 % ; un prélèvement souterrain deux fois moins, avec retard.

Ce qui reste. L'effet d'un prélèvement se mesure par la différence entre deux passes, et le modèle y répond juste. La naturalisation en valeur absolue est limitée par le biais d'étiage du chantier 11. Les ouvrages régulés, présents dans les bases, doivent entrer explicitement dans toute naturalisation.

## 14. Configuration unique et portage au pilote régional, ouvert le 2026-09-30

Ce qui est établi. Une seule configuration, sans réglage par territoire, réussit sur les années 2020 à 2024 jamais vues à l'entraînement. Elle comprend une nappe libre à l'exposant de Boussinesq et une sortie latérale de la couche profonde en puissance de l'excès, bornée. S'y ajoutent une percolation plafonnée, la formule de Penman, une phénologie par photopériode restreinte aux feuillus et aux cultures, et une porte de gel continue. En Montérégie le KGE passe de 0,59 à 0,80 et la corrélation d'hiver de 0,40 à 0,79 ; en Outaouais le volume se ferme et les quatre saisons montent. Le fichier `.runs/quebec/config/configuration-nuit-2026-09-30.toml` la décrit.

Ce qui est branché le 2026-09-30, sans exécution encore. La formule de Penman, le modulateur phénologique et la porte de gel continue entrent dans le pilote par des clés de configuration, formule de la section et, section phénologie, porte continue de la section sol. Le coefficient de culture y est appris par le champ, ce qui est voulu. Le terme MOD16 doit y être centré et non absolu ; cette différence a coûté 0,21 de KGE en Montérégie sur la longue fenêtre.

Test qui dira s'il tient. Le pilote régional reproduit sur un territoire entier le gain mesuré sur son sous-bassin d'essai, contre l'ensemble des six calages d'Hydrotel sur 2022 à 2024.

## 15. Pointes annuelles sur la longue fenêtre, ouvert le 2026-09-30

Pourquoi. Sur l'Outaouais, la pointe annuelle simulée vaut 0,86 de l'observée sur la seule année 2013, mais 0,70 sur les quinze années 2010 à 2024. Le 99e centile vaut 0,71. Dès que la fenêtre s'allonge, le déficit de pointes plafonne le KGE à 0,69, quelles que soient les corrections de nappe. C'est le défaut ancien de la génération d'écoulement rapide, attribué à la conductivité de la couche de surface et à l'absence d'intensité sous-journalière.

Test qui dira s'il tient. Le rapport des pointes annuelles sur 2010 à 2024 dépasse 0,85 sur les deux sous-bassins d'essai, sans que le volume ni l'étiage ne reculent. Ce test précède toute ronde provinciale.
