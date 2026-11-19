# Défauts de physique connus et leur statut

Tenu à jour à chaque pièce (étape 6 du skill). Source : revue du 2026-11-18 (R576), chantiers 11 a à 11 k de `experiments/chantiers_a_venir.md`. Statuts : CORRIGÉ (réglage et banc, défaut éteint par défaut), OUVERT, DÉCISION (attend Essi).

## Routage

- CORRIGÉ, `routing.scheme = "travel_time"` : le Muskingum appliquait C0 et C1 au même débit amont du jour, donc un réservoir linéaire sans translation où seul K(1−x) compte, retard nul sous K = 7,5 h, mêmes bornes de 100 m à 70 km. Remplacé par un retard moyen longueur / célérité par tronçon. Banc `tests/test_routing/test_travel_time.py`. Passe avant 0,8521 à 0,5 m/s contre 0,8454.
- CORRIGÉ, sans réglage : débit en rivière et file de versant repartaient de zéro à chaque bloc d'entraînement. Banc `tests/test_block_continuity.py`.
- OUVERT : lacs routés sur le stock de la veille (un jour de retard par lac, 40 à 53 % des lacs sont de purs retards) ; stock des lacs détaché du gradient.
- OUVERT : aucune dépendance de la célérité au débit.

## Évaporation

- CORRIGÉ, `column.open_water_demand = "reference"` : K_c et la phénologie des feuillus multipliaient l'évaporation de l'eau libre, des lacs et des milieux humides. Banc `tests/test_evaporation_demand.py`.
- CORRIGÉ, `groundwater.extraction_capped_by_demand` : l'extraction de la nappe s'ajoutait à l'ETR du sol sans plafond ; ETR > ETP possible.
- CORRIGÉ, `column.wetland_evaporation_capped_by_demand` : le réservoir des milieux humides évaporait sur une surface déjà évaporée par le sol. Sans banc propre.
- AJOUTÉ PAR CODEX, éteint : interception du couvert (`column.canopy_interception`), K_c borné par couvert (`column.kc_bounds_by_cover`). Effet conjoint avec le versant à poids figés : 1,192 (R583), à démêler.
- OUVERT : rayonnement net du forçage sans émissivité sur l'infrarouge incident et albédo de 0,23 sur conifères ; K_c absorbe le biais de précipitation de CaSR.

## Sol

- CORRIGÉ, `column.interlayer_conductivity = "harmonic"` : la conductivité entre couches était celle de la plus conductrice ; une argile ne freinait jamais la descente (111 contre 6 mm/j au banc). Banc `tests/test_interlayer_conductivity.py`. Passe avant 0,8536.
- DÉCISION, chemin rapide : l'écoulement latéral K·sin(pente)·z n'a pas de longueur de versant. La loi de versant saturé (`BASE_HILLSLOPE_SATURATED`, Codex) l'ajoute, mais avec le réseau de PHYSITEL (1 211 m) son temps de vidange vaut 47 jours au facteur 100 (R585) ; avec le GRHQ en Montérégie, 281 m et un facteur médian de 700 pour 3 jours (R586). Sur la plaine agricole, le chemin rapide est le drain : R342 à R347.
- OUVERT : couche 3 vidée par des constantes déclarées (3 j, 2 j, plafond par classe de drainage) ; K_sat_3 n'est lu que par la conductivité d'interface.
- OUVERT : une seule courbe de rétention de Campbell pour tous les tronçons, K_sat appris indépendamment.
- MESURÉ, sans effet : les 64 sous-pas tronquent rarement la journée dans le modèle figé (aucun tronçon-jour au-dessus de 1 %).

## Nappe

- CORRIGÉ, sans réglage : une nappe qui atteint la surface détruisait son excédent ; il sort en débit de base. Banc dans `tests/test_water_table_feedback.py`.
- CORRIGÉ, sans réglage : le couplage nappe-colonne n'atteignait jamais le sol. Banc `tests/test_water_table_coupling.py`.
- OUVERT : loi uniforme sur la province, 1,5 mm/j × (stock / 100 mm)² ; profondeur non comparable aux puits ; seuils de débordement 65 et 80 mm sans grandeur mesurable ; pompage sans plancher de stock.

## Neige et gel

- CORRIGÉ, `column.frost_scheme = "relaxed"` : le taux explicite de Rankinen diverge au-delà de α = 2,31e-7 m²/s et l'amortissement nival ramenait le sol profond à 0 °C. Banc `tests/test_frost_relaxed.py`. Passe avant 0,8397.
- OUVERT : la porte de gel n'agit que sans neige (seuil de 10 mm), donc jamais pendant la crue de fonte ; à l'amplitude 1, 15 cm de gel ferment tout le profil.
- OUVERT : facteur de fonte = taux global × C_f, non séparables ; prior de C_f sur un facteur qu'il n'est plus.

## Champ spatial

- MESURÉ : douze sorties sur trente ne reçoivent rien du débit (`tests/test_field_outputs_read.py`) ; le modèle figé vit dans cinq directions de son champ (R572).
