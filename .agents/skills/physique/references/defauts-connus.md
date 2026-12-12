# Défauts de physique connus et leur statut

Tenu à jour à chaque pièce (étape 6 du skill). Source : revue du 2026-11-18 (R576), chantiers 11 a à 11 k de `experiments/chantiers_a_venir.md`. Statuts : CORRIGÉ (réglage et banc, défaut éteint par défaut), OUVERT, DÉCISION (attend Essi).

## Routage

- CORRIGÉ, `routing.scheme = "travel_time"` : le Muskingum appliquait C0 et C1 au même débit amont du jour, donc un réservoir linéaire sans translation où seul K(1−x) compte, retard nul sous K = 7,5 h, mêmes bornes de 100 m à 70 km. Remplacé par un retard moyen longueur / célérité par tronçon. Banc `tests/test_routing/test_travel_time.py`. Passe avant 0,8521 à 0,5 m/s contre 0,8454.
- CORRIGÉ, sans réglage (R600) : un point de reprise entraîné sous Muskingum et repris sous `travel_time` gardait sa sortie `K_musk_hours`, relue comme un facteur de célérité (0,22 à 2,19 m/s pour 0,5 déclarés) ; la ligne est remise à zéro à la reprise. Banc `tests/test_routing/test_travel_time_warm_start.py`. Les passes du 18 et du 19 novembre portent cette carte héritée.
- MESURÉ (R602, R603) : à poids figés, la perte a un minimum net pour un centre de conductivité de l'aquifère de 10 m/j (1,214 à 1 m/j, 0,916 à 100) ; elle ne distingue pas une célérité uniforme de 0,5 et de 1 m/s et écarte 0,3. Les deux grandeurs reçoivent un gradient aussi cohérent entre blocs que la porosité : elles restent apprises.
- MESURÉ (R601) : tout affinage du modèle figé dégrade 2022-2024, témoin compris ; un affinage ne départage pas deux physiques. `MEANDRE_DUMP_CHAMPS` arrête le pilote après l'écriture des champs.
- CORRIGÉ, sans réglage : débit en rivière et file de versant repartaient de zéro à chaque bloc d'entraînement. Banc `tests/test_block_continuity.py`.
- MESURÉ, mineur (R599) : lacs routés sur le stock de la veille, un jour de retard par lac ; 0,1 jour en médiane par station, plus d'un jour à 22 stations sur 178, toutes sur le Bouclier. Le mode « operator » le supprime mais, à poids figés, dégrade la perte de 0,045 et coûte 44 % de temps en plus (R604) : mode de la recette gardé.
- OUVERT : stock des lacs détaché du gradient.
- OUVERT : aucune dépendance de la célérité au débit.

## Évaporation

- CORRIGÉ, `column.open_water_demand = "reference"` : K_c et la phénologie des feuillus multipliaient l'évaporation de l'eau libre, des lacs et des milieux humides. Banc `tests/test_evaporation_demand.py`.
- CORRIGÉ, `groundwater.extraction_capped_by_demand` : l'extraction de la nappe s'ajoutait à l'ETR du sol sans plafond ; ETR > ETP possible.
- CORRIGÉ, `column.wetland_evaporation_capped_by_demand` : le réservoir des milieux humides évaporait sur une surface déjà évaporée par le sol. Banc dans `tests/test_evaporation_demand.py`.
- AJOUTÉ PAR CODEX, éteint : interception du couvert (`column.canopy_interception`, 0,862 seule en passe avant), K_c borné par couvert (`column.kc_bounds_by_cover`, 0,844). Le 1,192 de R583 venait de la loi de versant au facteur 100 (R597).
- OUVERT : rayonnement net du forçage sans émissivité sur l'infrarouge incident et albédo de 0,23 sur conifères ; K_c absorbe le biais de précipitation de CaSR.

## Sol

- CORRIGÉ, `column.interlayer_conductivity = "harmonic"` : la conductivité entre couches était celle de la plus conductrice ; une argile ne freinait jamais la descente (111 contre 6 mm/j au banc). Banc `tests/test_interlayer_conductivity.py`. Passe avant 0,8536.
- CORRIGÉ PAR RÉGLAGE, à juger réappris (R629), `column.interlayer_conductivity = "suction_path"` : toute moyenne des conductivités des deux nœuds tend vers zéro avec la plus petite, et prive un sous-sol sec (harmonique 0,00 à 1,22 fois l'écoulement permanent de référence, géométrique 0,14 à 1,25, sur 30 états du sol de la Montérégie). La conductivité moyenne le long du chemin de succion, demi-couches en série à succion égale, donne 0,71 à 0,99. Limite : fort contraste de texture (0,12 à 1,60 pour un sable sur un limon silteux), où la succion de l'interface serait à résoudre. La moyenne géométrique rendait de plus un gradient non fini dès qu'une couche ne conduisait plus (corrigé) ; l'harmonique le fait encore quand deux couches voisines ne conduisent plus (essai de constat). Banc `tests/test_interlayer_conductivity.py`.
- CORRIGÉ PAR RÉGLAGE, à juger réappris (R627), `column.interlayer_conductivity = "geometric"` : entre deux couches de même texture, la moyenne harmonique fait décroître le flux quand la couche du dessous s'assèche (0,12 à 0,98 fois l'écoulement permanent intégré entre les nœuds) ; la couche 1 du profil unifié restait au-dessus de sa capacité au champ et ruisselait. La moyenne géométrique suit la référence (0,61 à 1,12) mais freine moins un fort contraste de texture (46 mm/j dans une argile de 14,4 mm/j au banc), absent des champs appris. Banc `tests/test_interlayer_conductivity.py`. À poids figés en Montérégie : perte 1,565 à 1,304, surface 434 à 324 mm par an.
- OUVERT, chemin rapide (les décrues observées vont à l'inverse de la géométrie du versant, R591) : l'écoulement latéral K·sin(pente)·z n'a pas de longueur de versant. La loi de versant saturé (`BASE_HILLSLOPE_SATURATED`, Codex) l'ajoute, mais avec le réseau de PHYSITEL (1 211 m) son temps de vidange vaut 47 jours au facteur 100 (R585) ; avec le GRHQ en Montérégie, 281 m et un facteur médian de 700 pour 3 jours (R586). Sur la plaine agricole, le chemin rapide est le drain : R342 à R347.
- OUVERT : couche 3 vidée par des constantes déclarées (3 j, 2 j, plafond par classe de drainage) ; K_sat_3 n'est lu que par la conductivité d'interface.
- CORRIGÉ PAR RÉGLAGE (R665), `column.implicit_outflows` : le schéma semi-implicite ne linéarisait que Darcy entre couches, et le critère de Courant ne surveille que les couches 1 et 2. Un jour sans apport, le sous-pas vaut 24 h et la sortie latérale de Dupuit de la couche 3, de taux f K_sat sin(pente) / (L (θ_s − θ_fc)) jusqu'à 3 par jour sur un versant raide, dépasse la capacité au champ puis s'éteint : dérivée journalière −1,9, norme du gradient d'un bloc 92 248 pour une médiane de 0,031. Le réglage met les sorties propres à chaque couche dans la jacobienne et les compte au point linéarisé ; plus fort bloc 0,55, perte 2022-2024 à poids figés 0,9366 contre 0,9374. Banc `tests/test_soil_implicit_outflows.py`. Un banc de couche 3 doit porter des jours SANS apport : une pluie plafonne le sous-pas à une heure et cache le défaut.
- EN COURS (R608, R609) : profil unifié du sous-sol, `experiments/unified-profile/recipe-unified.toml`. Couches 2 et 3 de même physique (van Genuchten, Darcy vertical, latéral de Dupuit sur la partie saturée avec la longueur de versant du GRHQ), roc dont la conductivité vient de la lithologie du SIGEOM, un seul facteur de versant appris pour le sol et le roc, percolation vers le roc plafonnée par le substratum. Bancs `tests/test_unified_profile.py`, banc fictif et bilan faits ; entraînement depuis zéro lancé le 2026-11-20. Reste : décrue d'été à 36,6 jours à poids figés (12,6 observés), le latéral du sol ne rendant rien sous la capacité au champ ; profondeur du lit de la rivière uniforme (5 m).
- MESURÉ (R610 à R614) : entraîné de zéro, le profil unifié donne une perte 2022-2024 de 0,980 contre 0,852 au modèle retenu ; il gagne sur la décrue et le volume d'été, il perd sur la crue de printemps (en avance de 1,3 jour, pointe à 1,12 de l'observé). Le plateau de validation (1,04) tient à la structure : même plateau repris des poids du modèle retenu. Le roc coûte peu ; les latéraux de Dupuit sans la percolation bornée par le roc forment un profil incohérent : les pièces ne se jugent pas une à une. L'épaisseur de la couche 3 n'y est pas apprise (0,97 à 1,01 m).
- OUVERT (R613, R614) : la recette unifiée ne déclare pas de ruissellement, donc retombe sur l'aire contributive (theta1/thetas1)^8 et la pente de la réponse d'orage sur la pluie vaut 0,60 au banc (1,2 à 1,5 observé). Avec `SPILL_GW` et la référence « nappe à la surface » (1000 × porosité de drainage × profondeur du lit), 1,15 à 65 mm de capacité et 1,35 à 50 mm ; `recipe-unified-spill.toml`. Repris à chaud, l'entraînement se dégrade ; de zéro, non jugé.
- OUVERT (R612, R614) : gradients non finis (NaN dans la passe arrière, perte finie) quand les lois à seuil du modèle retenu tournent avec van Genuchten et le roc, un bloc sur quatre jeté.
- OUVERT : une seule courbe de rétention de Campbell pour tous les tronçons, K_sat appris indépendamment.
- MESURÉ, sans effet : les 64 sous-pas tronquent rarement la journée dans le modèle figé (aucun tronçon-jour au-dessus de 1 %).

## Nappe

- CORRIGÉ, sans réglage : une nappe qui atteint la surface détruisait son excédent ; il sort en débit de base. Banc dans `tests/test_water_table_feedback.py`.
- CORRIGÉ, sans réglage : le couplage nappe-colonne n'atteignait jamais le sol. Banc `tests/test_water_table_coupling.py`.
- CORRIGÉ, `groundwater.dupuit_boussinesq` : la loi uniforme 1,5 mm/j × (stock / 100 mm)² devient q = 2 K h² / L² par tronçon, K sortie `K_aquifer` du champ, L longueur de versant du GRHQ (R590, R596). Banc `tests/test_dupuit_boussinesq.py`.
- RÉFUTÉ (R598) : une porosité de drainage par tronçon tirée des dépôts ; l'amplitude mesurée aux puits libres (0,8 m par an) ne dépend ni du type d'aquifère ni des dépôts du tronçon. Elle reste uniforme (0,05).
- OUVERT : amplitude simulée de la nappe à confronter aux 0,8 m mesurés ; seuils de débordement 65 et 80 mm sans grandeur mesurable ; pompage sans plancher de stock.

## Neige et gel

- CORRIGÉ, `column.frost_scheme = "relaxed"` : le taux explicite de Rankinen diverge au-delà de α = 2,31e-7 m²/s et l'amortissement nival ramenait le sol profond à 0 °C. Banc `tests/test_frost_relaxed.py`. Passe avant 0,8397.
- CORRECTIF DISPONIBLE, à juger en passe provinciale (R653, R654) : les schémas rankinen et relaxed relaxent chaque profondeur vers l'air, sans conduction ni chaleur du bas ; le gel simulé atteint 44 à 52 cm en mars sous la neige et persiste après la fonte, contre 6 cm mesurés en forêt comparable. `column.frost_scheme = "conduction"` résout l'équation de la chaleur (neige en résistance de surface, sol profond à la base). Banc `tests/test_frost_conduction.py`. Approximations : chaleur latente répartie par la diffusivité apparente, conductivité de la neige fixe.
- OUVERT : la porte de gel n'agit que sans neige (seuil de 10 mm), donc jamais pendant la crue de fonte ; à l'amplitude 1, 15 cm de gel ferment tout le profil. Le seuil est déclaré depuis le 2026-11-24 (`column.frozen_gate_snow_cutoff_mm`, défaut 10). Mesuré sur la province (R649, R651) : les jours de montée d'hiver le sol simulé est gelé sur 26 à 31 cm et infiltre 71 à 88 % de l'eau reçue hors du sud ; porte active sous la neige, l'amplitude 1 rend la réponse aux montées (1,01) mais assèche l'étiage d'hiver (0,19), et l'amplitude 0,5 ne produit aucun ruissellement. La porte réduit une capacité au lieu de partager la pluie, et freine aussi le drainage : forme à revoir (porte de partage, sans frein du drainage sous la neige).
- OUVERT : facteur de fonte = taux global × C_f, non séparables ; prior de C_f sur un facteur qu'il n'est plus.
- CONTRAINTE DISPONIBLE, à juger réappris (R634, R635) : le débit n'identifie pas la carte de fonte (échelles apprises par deux modèles différant de 0,52 à 2,74 fois selon le tronçon) et le manteau du profil unifié fond 2 à 5 jours avant la grille NEISIM. La sonde `probe.snow_calendar` cale l'échelle et le seuil de fonte sur le calendrier de NEISIM, module de neige seul, jamais sur la quantité de neige ; `spatial.imposed_fields` impose la carte au modèle. NEISIM demande une échelle de 0,4 et un seuil de −1 °C. À poids figés : KGE médian 0,701 à 0,715 sur 2022-2024, corrélation de la crue 0,812 à 0,850. Reste : le manteau simulé passe de 75 % à 10 % de son maximum cinq jours plus vite que celui de NEISIM, quel que soit le réglage (un seul niveau d'altitude par tronçon).

## Décrues d'été

- OUVERT : le modèle figé se vide en 25 jours contre 12,6 observés (143 stations, R592 à R595). Ni la forme de la couche 2, ni son intensité, ni la nappe, ni les constantes des lacs hors réseau, ni le routage n'en sont la cause unique ; sans lacs hors réseau, 18 jours. L'observé dépend de la part de lacs du bassin (pente 0,91), le simulé très peu (0,28).
- OUVERT : lacs hors réseau à deux constantes calées (coefficient de part 6,7, hauteur mobilisable 171 mm), à tirer des lacs et du réseau du GRHQ.

## Champ spatial

- MESURÉ : douze sorties sur trente ne reçoivent rien du débit (`tests/test_field_outputs_read.py`) ; le modèle figé vit dans cinq directions de son champ (R572).

## Modèle de graphe à cellules de masse

- OUVERT (R695) : le minimum d'été ne suit pas les étés secs aux cours d'eau à faible soutien (pente des anomalies 0,05 contre 0,64 pour le GRU, 2019-2021) ; l'évapotranspiration ne puise que dans les cellules, la nappe alimente la rivière quelle que soit l'ETP de l'été (sensibilité −0,04 contre −0,26 observée). Correctif proposé : ETR non satisfaite prise en partie à la nappe, porte apprise, masse conservée.
- MESURÉ (R695) : vitesse de vidange de la nappe à sa borne lente (trente fois sous la valeur commune) dans les bassins jaugés, stock non identifié (410 mm d'écart entre graines) ; l'accélérer à poids figés ne rend pas la réponse aux étés secs.
