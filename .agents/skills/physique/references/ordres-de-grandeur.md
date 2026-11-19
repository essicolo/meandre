# Ordres de grandeur physiques

Plages pour juger une valeur apprise ou simulée. Chaque ligne dit sa source ; « à confirmer » signale une valeur de mémoire, à vérifier avant de l'écrire dans un livrable.

## Mesurés sur les données du projet

- Récession de Brutsaert-Nieber : b = 1,60 en médiane sur 76 stations, soit n = 2,27 pour Q = c·S^n ; territoires de 1,36 (MONT) à 4,65 (OUTV) (CLAUDE.md, ancrage de récession).
- Décrues en temps sec, Montérégie, juin à octobre 2019-2024, 23 stations : baisse de 17,3 % par jour au début, 10,5 % à la fin (R584).
- Longueur de versant, aire locale sur deux fois la longueur de rivière : réseau de PHYSITEL 1 211 m en médiane sur la province ; GRHQ, Montérégie, 281 m (130 à 551 m) (R585, R586).
- Tronçon de rivière médian : 2,9 à 5,7 km selon le territoire ; Outaouais de 100 m à 70 km (R576).
- Effet d'un jour de décalage sur le KGE de l'observé contre lui-même : 0,71 en Montérégie, 0,94 en Outaouais (R344).

## Littérature

- Conductivité à saturation : argile sous 1e-8 m/s ; till de 1e-8 à 1e-6 m/s (0,001 à 0,09 m/j) ; loam de 1e-6 à 1e-5 m/s (0,09 à 0,9 m/j) ; sable de 1e-5 à 1e-3 m/s (1 à 86 m/j) (Freeze et Cherry 1979 ; Rawls et al. 1982).
- Anisotropie de la matrice, K_h sur K_v : 1 à 10 dans un sol stratifié (Freeze et Cherry 1979). Une conductivité latérale effective de versant, macropores compris, peut dépasser de un à trois ordres la conductivité de matrice : plage large, à confirmer par terrain.
- Porosité des sols minéraux : 0,30 à 0,55 ; porosité de drainage : 0,01 (roc fracturé) à 0,30 (sable) (Freeze et Cherry 1979).
- Vitesse d'écoulement en rivière : 0,2 à 2 m/s ; célérité de l'onde cinématique c = 5/3 v sous Manning (Chow, Maidment et Mays 1988).
- Facteur degré-jour de fonte : 1,5 à 8 mm/°C/j selon la surface (Hock 2003).
- Coefficient de l'eau libre peu profonde sur l'ETP de référence : 1,05 (FAO-56, Allen et al. 1998).
- Évapotranspiration réelle de la forêt boréale : 400 à 500 mm/an (mémoire du projet, `reference_casr_wetbias_et_litterature`).
- Écartement des drains agricoles : 15 à 30 m (R342 ; pratique québécoise, à confirmer).
- Température du sol à 1 m en été au Québec méridional : de l'ordre de 10 à 14 °C (à confirmer sur une station de mesure).

## Inégalités qu'aucune valeur ne doit violer

- ETR ≤ ETP, sur chaque nœud et chaque jour.
- Point de flétrissement < capacité au champ < porosité.
- Une température du sol reste entre sa valeur de la veille et celle de l'air dans un schéma de relaxation.
- La masse ferme : précipitation = évapotranspiration + débit + variation de stock, à la précision numérique (audit `ETL_BILAN=1`).
- Une simulation coupée en blocs rend la simulation continue.
