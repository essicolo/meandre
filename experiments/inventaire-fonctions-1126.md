# Inventaire des fonctions de meandre : rabotages, portes, lois empiriques et valeurs codées en dur, avec leurs remplacements

Inventaire du 26 novembre 2026, établi par lecture du code de la branche nettoyage (commit 38af2ac), sans simulation. Il remplace `experiments/inventaire-portes-1125.md`, rangé par processus, par des fiches rangées par fonction, chacune assez complète pour être confiée à un agent indépendant.

## Configuration jugée

Le modèle présenté (21 novembre) : `experiments/unified-profile/recipe-unified.toml` avec, posés au lancement, le gel relaxé, le routage par temps de parcours à 0,7 m/s, la demande de référence pour l'eau libre, l'extraction de la nappe et l'évaporation des milieux humides plafonnées par la demande, la conductivité harmonique entre couches, la nappe de Dupuit-Boussinesq avec les longueurs de versant du GRHQ, l'interception, les bornes de K_c par couvert, les sorties implicites du sol, le degré-jour diurne et la carte de fonte imposée. Un élément est dit actif quand il s'exécute sous cette configuration.

## Constat d'ensemble

- Le sol ne résout pas l'équation de Richards : trois réservoirs, une teneur par couche, Darcy entre centres, et quatre corrections algorithmiques (infiltration à porte, cascade de saturation, compensation des teneurs négatives, percolation plafonnée). C'est la fiche SOL-1, dont dépendent la plupart des autres.
- La capacité au champ et le point de flétrissement interviennent à quatre endroits : la paramétrisation de la courbe de rétention (SOL-5), la porte de l'écoulement latéral (SOL-6), le stress hydrique (ET-2, ET-3) et les bornes du champ (CHA-1).
- Le gel agit par une porte booléenne sur la neige (10 mm), une profondeur de front divisée par 15 cm et un facteur 0,5 (GEL-4).
- Quatorze des 36 sorties du champ ne sont lues par aucun calcul (CHA-2).
- L'état est détaché tous les 90 jours (ORC-1) : aucun remplacement d'un processus lent ne peut être appris tant que ce n'est pas corrigé.

## Comment utiliser une fiche

Chaque fiche donne la fonction et ses lignes, son rôle, chaque rabotage, porte, loi empirique ou valeur codée en dur avec sa valeur, puis des alternatives physiques publiées, des alternatives par petit MLP et un banc pour juger le remplacement. Un petit MLP désigne un réseau d'une ou deux couches cachées de 8 à 32 neurones, à poids communs à toute la province, inséré à l'endroit exact de la loi qu'il remplace, monotone par construction quand la physique l'exige (poids positifs, Daniels et Velikova 2010), à sortie bornée dans sa plage physique, initialisé par distillation de la loi actuelle. Un réseau ne vaut que si la loi qu'il remplace est fautive et si une observation indépendante du débit le contraint.

Règles pour l'agent qui reprend une fiche, tirées de `.agents/skills/physique/SKILL.md` :
- écrire l'équation et ses unités, chercher le mécanisme dans `experiments/registre_index.md` ;
- écrire le banc dans `tests/` avant le code, et le voir échouer sur le code actuel ;
- entrer le remplacement par une clé déclarée dans `meandre/utils/settings.py`, défaut identique au bit près ;
- juger sur la grandeur physique de la fiche, à poids figés puis par réentraînement, jamais sur la perte seule ni sur un effet à poids figés ;
- ne jamais remplacer une porte par une autre porte, ni une notion agronomique par une autre (pas de capacité au champ ni de point de flétrissement dans un remplacement).

## Dépendances entre fiches

Les fiches ne sont pas indépendantes. Ordre conseillé :
1. ORC-1 (blocs d'une année) et SOL-8 (schéma numérique) : sans eux, aucun processus lent n'apprend.
2. SOL-5 (courbe de rétention sans θfc ni θwp) : ET-2, ET-3, SOL-6 et GEL-2 lisent ψ.
3. SOL-1 (Richards maillé) : absorbe SOL-2, SOL-3, SOL-4, SOL-6 en partie, SOL-7 et SOL-9.
4. GEL-2 (teneur en glace par couche) avant GEL-4 (impédance de la glace).
5. NAP-1 (profondeur du lit et porosité de drainage) avant NAP-2 et SOL-7.
Les fiches de neige (NEI), d'évapotranspiration hors stress (ET-1, ET-5 à ET-9), de lacs (NAP-3 à NAP-6), de routage (ROU) et du champ (CHA-2, CHA-3) peuvent partir en parallèle.

## Fiches

| Fiche | Fonction | Défaut principal | Priorité |
|---|---|---|---|
| SOL-1 | `BV3C2Clone.forward`, structure | trois réservoirs, pas Richards | haute |
| SOL-2 | aire contributive | (θ1/θs1)^8 | haute |
| SOL-3 | infiltration | pluie uniforme sur 24 h, porte de saturation | moyenne |
| SOL-4 | `interlayer_conductivity` | règle d'interface | basse |
| SOL-5 | `vg_through` et rétention | courbe forcée par θfc et θwp, θr sans gradient | haute |
| SOL-6 | `base_dupuit` | porte à la capacité au champ, facteur libre de 1 à 1000 | haute |
| SOL-7 | `perc_interface` et plafond | plafond, rampe, facteur 0,5 | haute |
| SOL-8 | sous-pas et jacobienne | temps non traité qui ruisselle, jacobienne détachée | haute |
| SOL-9 | cascade de saturation | troncature qui crée de l'eau | moyenne |
| SOL-10 | `params_from_nerf`, sol | replis et état initial | basse |
| SOL-11 | viscosité | loi physique, à garder | basse |
| NEI-1 | `_split_precip` | seuil uniforme, portes | moyenne |
| NEI-2 | `calcul_densite_neige` | polynôme discontinu | basse |
| NEI-3 | `conductivite_neige` | polynôme | basse |
| NEI-4 | `calcule_fonte` | fonte basale 0,5 mm/j, albédo et tassement en dur, pas de sublimation | moyenne |
| NEI-5 | facteur de fonte | sinusoïde de calendrier, facteurs par classe, carte sans gradient | moyenne |
| NEI-6 | rayonnement potentiel | orientation en 8 secteurs | basse |
| GEL-1 | `Rankinen.forward` | relaxation sans conduction, isolation exponentielle | moyenne |
| GEL-2 | `_frost_depth_cm` | front à −0,5 °C, pas de teneur en glace | haute |
| GEL-3 | maillage du gel | dépend du domaine chargé | moyenne |
| GEL-4 | portes du sol gelé | porte de neige à 10 mm, 15 cm, facteur 0,5 | haute |
| ET-1 | `penman_monteith` | gazon de référence pour tout couvert | haute |
| ET-2 | `_stress` | loi empirique sur l'eau utile | haute |
| ET-3 | `calcule_etr` | θfc et θwp de la couche 1 pour toute la zone racinaire | haute |
| ET-4 | assemblage ETR et K_c | K_c écrêté, tables de LAI | moyenne |
| ET-5 | `PhenologyModulator` | paramètres gelés, porte au jour 172 | moyenne |
| ET-6 | demande sous la neige | fraction enneigée et albédo en dur | basse |
| ET-7 | frein par le sol froid | facteur ad hoc | moyenne |
| ET-8 | interception | capacité constante | moyenne |
| ET-9 | eau libre | coefficient 1,05, pas de stock | moyenne |
| ET-10 | extraction par la nappe | rampe 0,15 × ETP sur 6 m | haute |
| NAP-1 | `WaterTable.forward` | z_riv 5 m et Sy 0,05 uniformes | haute |
| NAP-2 | rampe de percolation | frange de 0,5 m | haute |
| NAP-3 | lacs hors réseau | c = 6,7, D = 171 mm fixés | haute |
| NAP-4 | lacs routés | tarage d'Hydrotel, stock détaché chaque jour | moyenne |
| NAP-5 | milieu humide isolé | sortie qui chute au maximum | moyenne |
| NAP-6 | prélèvements | déficit hors bilan | basse |
| ROU-1 | routage des rivières | réservoir linéaire sans diffusion physique | moyenne |
| ROU-2 | temps de parcours | célérité uniforme, plafond 48 h | basse |
| ROU-3 | hydrogramme géomorphologique | noyau figé d'Hydrotel | moyenne |
| CHA-1 | bornes du champ | bornes sigmoïdes fixes | moyenne |
| CHA-2 | sorties mortes | 14 sorties sur 36 | moyenne |
| CHA-3 | prior de littérature | cibles moyennes uniformes | moyenne |
| CHA-4 | carte de fonte imposée | sans gradient ni bornes | basse |
| CHA-5 | architecture du champ | position en entrée | moyenne |
| ORC-1 | troncature du gradient | état détaché tous les 90 jours | haute |
| ORC-2 | état initial | θ = 0,9 porosité, nappe vide | basse |

Les fiches d'évapotranspiration ET-1 à ET-10 suivent celles du gel dans le document.

## Sol

Le sol ne résout pas l'équation de Richards. C'est le réservoir à trois couches du BV3C2 d'Hydrotel : une teneur en eau par couche, z1 = 0,15 m uniforme, Z2 entre 0,30 et 1,50 m et Z3 entre 0,50 et 4,00 m appris. Entre les couches, le flux est un Darcy-Buckingham entre centres, q = K_int (2 (ψ_b − ψ_a)/(z_a + z_b) + 1) (bv3c2.py:487-488), ce qui revient à une discrétisation de Richards à trois nœuds. Quatre choses en sortent : l'infiltration en surface (min(pluie, K_sat1) avec portes), la saturation (pas de pression positive, une cascade algorithmique redistribue l'excès), la négativité (compensée par la couche du dessous) et les limites latérales et basales (Dupuit et percolation plafonnée). La rétention est paramétrée par la capacité au champ et le point de flétrissement.

### SOL-1. Structure verticale (meandre/hydrotel/bv3c2.py:263 `BV3C2Clone.forward` ; hydrotel_column.py:228, 458)

Rôle : bilan vertical journalier, état θ1, θ2, θ3 (m³/m³), sous-pas de 24 h / 64 au plus.

Rabotages, portes et valeurs en dur :
- hydrotel_column.py:228 : `z1 = column.z1 = 0.15` m, uniforme pour toute la province.
- field_network.py:69 et configuration `[soil]` : Z2 dans (0,30 ; 1,50) m, Z3 dans (0,50 ; 4,00) m, bornes sigmoïdes ; le 12 novembre, Z2 et Z3 étaient au plancher sur 25 et 39 % des tronçons.
- profondeur totale du sol sans lien avec la profondeur au roc.

Alternatives physiques :
- Équation de Richards en forme mixte (Celia et al. 1990) sur une grille verticale de 10 à 20 mailles jusqu'au roc, schéma implicite conservatif, condition de surface d'infiltration-suintement (flux imposé tant que la surface n'est pas saturée, charge nulle ensuite), condition de base par Darcy vers la nappe ou le roc. Références d'implantation différentiable : δHBV et δMG (Song et al. 2024), Hydrus-1D comme référence de banc.
- Profondeur jusqu'au roc tirée des épaisseurs de dépôts (SIGEOM, Pelletier et al. 2016) au lieu de Z2 et Z3 appris.
- Intermédiaire si Richards maillé coûte trop : modèle à couches minces de CLM (10 couches, Niu et al. 2005), même équation, grille plus grossière.

Alternatives par petit MLP : aucune pour la structure ; voir SOL-5 pour les propriétés.

Banc pour juger : infiltration d'une pluie de 50 mm sur sol sec (front d'humectation contre Hydrus-1D et contre la solution de Philip), drainage libre après saturation (θ(t) contre la solution de Sisson et al. 1980), bilan fermé à 1e-6.

### SOL-2. Ruissellement par aire contributive (meandre/hydrotel/bv3c2.py:313-318)

Rôle : avant le sol, une part (θ1/θs1)^b de l'apport ruisselle.

Rabotages, portes et valeurs en dur :
- bv3c2.py:318 : exposant `b = 8.0` uniforme (`column.saturated_area_exponent`, configuration).
- bv3c2.py:313 : `clamp(θ1/θs1, 0, 1)`.
- La part ruisselée dépend de la couche de 15 cm seulement, pas de la nappe ni du stock profond.

Alternatives physiques :
- Aire saturée par l'indice topographique et la profondeur de nappe (TOPMODEL, Beven et Kirkby 1979) : codée (`column.saturated_area_law = water_table`), voisine d'une forme réfutée le 4 novembre parce qu'appliquée à toutes les pluies.
- Remplissage-débordement commandé par le stock (Tromp-van Meerveld et McDonnell 2006) sur une distribution de capacités de stockage (Moore 1985, PDM ; Xinanjiang) : PDM et Xinanjiang ont été réfutés au registre sous l'ancien sol.
- Avec Richards maillé (SOL-1), le ruissellement par saturation sort de la condition de surface : plus de loi séparée.

Alternatives par petit MLP :
- (apport du jour, pluie des 7 jours, θ1/θs1, charge de nappe de la veille, pente, part agricole) → part ruisselée dans [0, 1] par sigmoïde, monotone croissante en apport, θ1 et charge. Ajustée d'abord hors modèle sur les coefficients d'épisode observés (pente observée de 0,49 à 0,64 sur l'humidité antérieure, 0,23 pour meandre).

Banc pour juger : même orage sous nappe haute et nappe basse, coefficient d'épisode contre les épisodes observés.

### SOL-3. Infiltration (meandre/hydrotel/bv3c2.py:329, 493-514)

Rôle : entrée de l'eau dans la couche 1 à chaque sous-pas.

Rabotages, portes et valeurs en dur :
- bv3c2.py:329 : apport journalier réparti uniformément sur 24 h.
- bv3c2.py:503-504 : capacité `min(prec, ks1 × (1 − froz_frac × frozen))` (porte de gel, voir GEL-4).
- bv3c2.py:493 : porte de saturation `t1 >= θs1 − 1e-4` : infiltration nulle, toute la pluie ruisselle.
- bv3c2.py:509 : ruissellement hortonien `clamp(prec − pinf, min=0)`.
- bv3c2.py:514 : sous-pas plafonné à 1 h pendant l'infiltration.

Alternatives physiques :
- Green et Ampt (1911) ou Philip (1957), capacité continue qui tend vers K_sat à saturation.
- Désagrégation de l'intensité intra-journalière (loi de Poisson des averses, ou intensités horaires de CaSR, qui existe au pas horaire).
- Avec Richards maillé : condition de surface en flux, basculant en charge nulle (suintement) à saturation.

Alternatives par petit MLP :
- (pluie journalière, Tmax, mois, pente) → part de la pluie au-dessus de K_sat dans [0, 1].

Banc pour juger : infiltration cumulée contre Green et Ampt analytique pour trois textures, pluie de 10 à 80 mm/j.

### SOL-4. Échanges entre couches (meandre/hydrotel/bv3c2.py:141 `interlayer_conductivity`, 487-490)

Rôle : flux de Darcy entre centres de couches, conductivité d'interface.

Rabotages, portes et valeurs en dur :
- bv3c2.py:149 : moyenne harmonique (`column.interlayer_conductivity = harmonic`) ; alternatives codées : `max` (clone C++), `geometric`, `suction_path`.
- bv3c2.py:490 : échanges multipliés par le frein de gel de la couche 1 (voir GEL-4).

Alternatives physiques :
- Avec Richards maillé fin, la règle d'interface devient secondaire (moyenne arithmétique en amont ou intégrale de Kirchhoff, Haverkamp et Vauclin 1979).

Alternatives par petit MLP : aucune.

Banc pour juger : flux à l'interface sable sur argile contre la solution à maillage fin (1 mm).

### SOL-5. Courbe de rétention (meandre/hydrotel/bv3c2.py:77-133 `vg_K`, `vg_psi`, `vg_through` ; hydrotel_column.py:483-493)

Rôle : θ(ψ) et K(ψ) de van Genuchten-Mualem par couche.

Rabotages, portes et valeurs en dur :
- bv3c2.py:93-94 : `PSI_FC_M = 33/9.80665` et `PSI_WP_M = 1500/9.80665` : la courbe est forcée de passer par la capacité au champ et le point de flétrissement (notions agronomiques).
- bv3c2.py:113-122 : θr cherché par 60 itérations de dichotomie sous `torch.no_grad` ; θwp_2 et θwp_3 n'ont aucun gradient (le gradient implicite ajouté le 26 novembre est éteint et à retirer).
- hydrotel_column.py:491-493 : un seul `vg_n` par tronçon pour les trois couches, borné (1,3 ; 2,7).
- field_network.py:66 : θfc dans (0,30 ; 0,85) de la porosité, θwp dans (0,05 ; 0,60) de θfc, porosités (0,20 ; 0,60).
- bv3c2.py:74, 82, 89 : Se bornée à (1e-3 ; 1 − 1e-6).
- hydrotel_column.py:233-240, 461-463 et bv3c2.py:31-39 : six paramètres de Campbell (b, ψs par couche) appris et morts sous van Genuchten ; table de textures d'Hydrotel.
- K_sat : bornes (3,355e-4 ; 54,6) m/j, puis un facteur 3 autour de la texture (pilot.py:576-598) ; le 12 novembre K_sat1 était collé à texture/3 partout.

Alternatives physiques :
- Paramètres de van Genuchten (θr, θs, α, n) et K_sat appris directement par couche, avec la pédotransfert Rosetta (Schaap et al. 2001) en prior lognormal centré, écart-type publié par Rosetta, sans borne dure ni capacité au champ ni point de flétrissement.
- Courbe bimodale (Durner 1994) pour les sols à macropores et les tills.
- K_sat de surface corrigée par la macroporosité selon l'occupation du sol (Jarvis 2007).

Alternatives par petit MLP :
- Rosetta est déjà un réseau : (sable, limon, argile, densité apparente, carbone organique) → (θr, θs, α, n, K_sat) avec θr < θs et n > 1 ; le reprendre tel quel, puis apprendre un écart par tronçon contraint par le prior.

Banc pour juger : courbes de rétention contre les mesures de laboratoire des levés pédologiques du Québec (IRDA) ; K_sat contre les essais d'infiltration publiés.

### SOL-6. Écoulement latéral (meandre/vertical/soil_processes.py:198 `base_dupuit`, 37 `_storage_above`)

Rôle : écoulement hypodermique des couches 2 et 3, q = f K_sat h (sin β + 2 h/L)/L.

Rabotages, portes et valeurs en dur :
- soil_processes.py:222, 46, 50 : épaisseur saturée h = z (θ − θfc)/(θs − θfc), nulle sous la capacité au champ (porte agronomique).
- soil_processes.py:223 et field_network.py:75 : facteur `hillslope_factor` appris dans (1 ; 1000), centre 100, qui multiplie K_sat ; il multiplie aussi la conductivité de la nappe (hydrotel_column.py:769-770).
- soil_processes.py:209 : longueur de versant bornée à 1 m ; hydrotel_column.py:71-75 : médiane de la table GRHQ pour un tronçon absent.
- bv3c2.py:456-457 : multiplié par le frein de gel de la couche 1.

Alternatives physiques :
- Transmissivité intégrée sur la courbe de van Genuchten sous équilibre hydrostatique (Koster et al. 2000 ; Niu et al. 2005) : codée (`column.lateral_transmissivity = hydrostatic`), sans porte, mais elle garde l'hypothèse d'équilibre et, réentraînée sur la Montérégie le 26 novembre, elle ne rejoint pas le témoin.
- Avec Richards maillé : écoulement latéral de la zone saturée seulement (pression positive au-dessus du roc), loi de Dupuit-Boussinesq sur la nappe perchée.
- Conductivité décroissant avec la profondeur (Beven 1984), intégrée, au lieu d'un facteur multiplicatif libre.

Alternatives par petit MLP :
- (dépôt SIGEOM, classe de drainage, texture, pente) → log de l'anisotropie K_h/K_v, borné par les mesures publiées.

Banc pour juger : récession de versant contre la solution de Boussinesq (Troch et al. 2003) sur versant de longueur et de pente du territoire.

### SOL-7. Percolation vers le roc (meandre/vertical/soil_processes.py:226 `perc_interface`, 357 `SoilProcess.flux` ; bv3c2.py:463-471 ; hydrotel_column.py:865-873 ; pilot.py:630-682)

Rôle : drainage de la couche 3 vers la nappe.

Rabotages, portes et valeurs en dur :
- soil_processes.py:235 : moyenne harmonique de K(θ3) et de la conductivité du roc (table SIGEOM, médiane pour un tronçon absent), gradient unitaire.
- soil_processes.py:384 : plafond `min(q, plafond)` : 2 mm/j déclarés, remplacés par `clip(10^(1,416 − 0,32 × classe de drainage), 0,25, 4)` mm/j (pilot.py:639).
- hydrotel_column.py:865-873 : rampe `clamp((profondeur de nappe − base du sol)/0,5 m, 0, 1)` avec z_riv = 5 m et Sy = 0,05 (configuration) ; alternative codée : Darcy vers la nappe (`groundwater.deep_drainage_gradient = darcy`).
- bv3c2.py:463 : percolation × 0,5 dès que le sol gèle (voir GEL-4).
- hydrotel_column.py:471 : `krec` lu du champ et inutilisé (sortie morte).

Alternatives physiques :
- Darcy en série sol, dépôt meuble, roc, chacun avec sa conductivité et son épaisseur (Gleeson et al. 2011 pour le roc ; épaisseur du dépôt SIGEOM), gradient vers la nappe calculé par la succion de van Genuchten : un seul mécanisme remplace la moyenne, le plafond et la rampe.
- Avec Richards maillé jusqu'à la nappe, la percolation n'existe plus comme loi : c'est le flux à la dernière interface.

Alternatives par petit MLP :
- (dépôt, lithologie, classe de drainage, épaisseur) → conductivité d'interface en logarithme, prior sur la table du roc.

Banc pour juger : calendrier de la recharge (impulsion d'avril) et amplitude saisonnière aux puits du réseau de suivi ; recharge annuelle comparée aux ordres de grandeur publiés (sans prendre les cartes de recharge régionales comme cible, elles sont calées sur le débit de base).

### SOL-8. Pas de temps et schéma numérique (meandre/hydrotel/bv3c2.py:478-633)

Rôle : sous-pas de Courant et intégration semi-implicite.

Rabotages, portes et valeurs en dur :
- bv3c2.py:479 : 64 sous-pas au plus (`column.n_substeps`).
- bv3c2.py:515 : critère de Courant `cin = 0.03` sur les couches 1 et 2 seulement.
- bv3c2.py:529-540 : plancher de durée, quantification `floor` paire ou impaire, échelles `24/48`, `24/288`, `24/1152` h (dérivée nulle).
- bv3c2.py:692 : la pluie du temps non traité ruisselle (troncature physique).
- bv3c2.py:569-623 : jacobienne par différences finies `h = 1e-5` sous `no_grad`, `nan_to_num`, `dtc.detach()` dans la matrice.

Alternatives physiques :
- Schéma implicite à pas adaptatif contrôlé par l'erreur (Clark et Kavetski 2010 ; Kavetski et Clark 2010), Newton à jacobienne analytique (Celia et al. 1990), différentiation par adjoint ou par le théorème des fonctions implicites (Song et al. 2024), sans temps non traité.

Alternatives par petit MLP : aucune.

Banc pour juger : convergence en pas (solution à 64, 256 et 1024 sous-pas identiques à 1e-4) et gradient contre différences finies sur une colonne.

### SOL-9. Saturation et négativité (meandre/hydrotel/bv3c2.py:642-698, 735-737)

Rôle : traitement des excès au-dessus de θs et des teneurs négatives.

Rabotages, portes et valeurs en dur :
- bv3c2.py:644-657 : cascade de saturation, l'excès d'une couche remonte à la couche du dessus, plafonds à θs (`torch.where(doB, ths2, t2)`), puis déborde en ruissellement (bv3c2.py:659, 664).
- bv3c2.py:661-662 : teneur négative compensée par la couche du dessous.
- bv3c2.py:663, 698 : `t3 = clamp(t3, min=0)` sans compensation : crée de l'eau.
- bv3c2.py:735-737 : productions bornées à zéro.

Alternatives physiques :
- Richards en forme mixte avec pression positive et condition de suintement (Celia et al. 1990) : la saturation devient un état, pas une correction.
- Flux limités par le stock disponible sur le pas (Clark et Kavetski 2010), ce qui rend la négativité impossible par construction.

Alternatives par petit MLP : aucune.

Banc pour juger : bilan fermé à 1e-6 sur une année de forçage réel, aucune eau créée par la troncature.

### SOL-10. Assemblage des paramètres du sol (meandre/vertical/hydrotel_column.py:307 `params_from_nerf`, parties sol)

Rabotages, portes et valeurs en dur :
- hydrotel_column.py:328-330 : fractions d'eau, d'imperméable et de sol écrêtées à (0, 1).
- hydrotel_column.py:350-354 : pente bornée à (0,001 ; 0,5) m/m, repli 4 %.
- hydrotel_column.py:625-630 : profondeur du maillage de gel fixée par la moyenne détachée de Z2 et Z3 du domaine chargé (voir GEL-3).
- model.py:505-512 : teneur initiale = 0,9 × porosité (configuration `column_theta_init_frac`).
- hydrotel_column.py:475-476 : `cin = 0.03`, `coef_recharge = 0`.
- hydrotel_column.py:1493-1539 (`build_static_params`, `_TEXTURE_ALPHA`) et bv3c2.py:741 (`make_params`) : valeurs de banc, hors du chemin du pilote, à ne pas confondre avec le modèle.

Alternatives physiques :
- Pente et longueur de versant calculées par tronçon depuis le modèle numérique de terrain, sans repli.
- État initial par une mise en régime de plusieurs années plutôt qu'une fraction de la porosité.

Alternatives par petit MLP : aucune.

### SOL-11. Viscosité (meandre/vertical/hydrotel_column.py:1342-1363)

Rôle : K_sat corrigée par la viscosité de l'eau (loi de Vogel) à la température de chaque couche, référence 5 °C.

Rabotages, portes et valeurs en dur :
- température bornée à 0 °C (sous 0, le gel prend le relais), replis `dz = 0.05` et dernier nœud du profil.

Alternatives physiques : la loi est physique ; à garder telle quelle.

## Neige, phase de la précipitation et gel du sol

### NEI-1. `_split_precip` (meandre/vertical/hydrotel_column.py:1037)

Rôle : partage journalier pluie-neige en mm, seuil au thermomètre mouillé.

Rabotages, portes et valeurs en dur :
- hydrotel_column.py:1058 : seuil `−0.8` °C (configuration `[snow] wet_bulb_threshold`), uniforme.
- hydrotel_column.py:1063-1065 : thermomètre mouillé de Stull (2011), régression empirique.
- hydrotel_column.py:1062 : humidité relative bornée à (5 ; 100) %.
- hydrotel_column.py:1067-1069 : part de pluie linéaire entre Tmin et Tmax, portes tout-neige si Tmax < seuil et tout-pluie si Tmin ≥ seuil.

Alternatives physiques :
- Probabilité logistique de neige en température et humidité (Jennings et al. 2018), coefficients publiés pour l'hémisphère nord.
- Bilan d'énergie de l'hydrométéore (Harder et Pomeroy 2013), température de l'hydrométéore par psychrométrie.
- Phase fournie par CaSR (le système de prévision sépare pluie et neige) si le forçage la contient.

Alternatives par petit MLP :
- (T moyenne, Tmin, Tmax, pression de vapeur, altitude) → fraction de neige dans [0, 1], décroissante en température, entraînée hors modèle sur les observations de phase des stations (ECCC), puis gelée.

Banc pour juger : fraction de neige contre les observations de phase et contre les accumulations NEISIM de novembre et d'avril.

### NEI-2. `calcul_densite_neige` (meandre/hydrotel/snow.py:41)

Rôle : masse volumique de la neige fraîche (kg/m³) selon la température.

Rabotages, portes et valeurs en dur :
- snow.py:43 : polynôme `151 + 10.63 T + 0.2767 T²`.
- snow.py:44-45 : 50 kg/m³ sous −17 °C, 150 kg/m³ au-dessus de 0 °C ; fonction discontinue aux deux bornes.

Alternatives physiques :
- Hedstrom et Pomeroy (1998), exponentielle continue en température ; effet du vent (Vionnet et al. 2012).

Alternatives par petit MLP :
- (T, vent) → masse volumique dans (50 ; 250) kg/m³, croissante en vent.

Banc pour juger : hauteur de neige fraîche contre les stations de hauteur de neige (CanSWE).

### NEI-3. `conductivite_neige` (meandre/hydrotel/snow.py:49)

Rôle : conductivité thermique du manteau, polynôme d'ordre 4 en masse volumique (coefficients d'Hydrotel).

Alternatives physiques : Sturm et al. (1997), loi publiée en masse volumique. Alternatives par petit MLP : aucune.

### NEI-4. `calcule_fonte` (meandre/hydrotel/snow.py:163)

Rôle : bilan d'énergie et de masse du manteau d'une classe de couvert sur un pas.

Rabotages, portes et valeurs en dur :
- snow.py:210-216 : perte de chaleur par diffusion seulement si T < seuil de fonte, profondeur effective par morceaux `0.5 h` si h < 0,4 m, sinon `0.2 + 0.25 (h − 0.4)`.
- snow.py:227 et hydrotel_column.py:413 : fonte basale constante `0.5` mm/j toute l'année.
- snow.py:233-241 : albédo, neige fraîche `0.8`, asymptote `0.5`, taux `0.2` par jour doublé par l'eau liquide, sol `0.15`, `1 − exp(−0,5 eq_neige)` pour le mélange.
- snow.py:258 : fonte = facteur × degré-jour × indice de rayonnement potentiel × (1 − albédo) (voir NEI-5).
- snow.py:266-273 et hydrotel_column.py:413-414 : tassement à `0.1` par jour × (1 − ρ/ρmax), ρmax = `466` kg/m³.
- snow.py:289-293 : manteau sous 0,1 mm remis à zéro.
- snow.py:296 : eau liquide retenue jusqu'à `0.1 × densité relative × stock`.
- Sublimation absente (`sublimation_kuzmin` codée, jamais posée par le pilote).

Alternatives physiques :
- Bilan d'énergie de surface complet : rayonnement solaire et atmosphérique de CaSR, flux turbulents par la stabilité, chaleur de la pluie, flux du sol (Anderson 1976 ; schéma de CLASS, Verseghy 1991 ; Crocus simplifié, Vionnet et al. 2012). Le forçage CaSR contient le rayonnement.
- Flux du sol par conduction sur le profil de température déjà simulé (Zhang 2005) au lieu de 0,5 mm/j.
- Albédo pronostique de CLASS ; tassement visqueux d'Anderson ; rétention de Coléou et Lesaffre (1998) ; sublimation du manteau par les flux turbulents et de la neige interceptée par les conifères (Pomeroy et al. 1998).

Alternatives par petit MLP :
- Terme de fonte appris, monotone en température et en rayonnement net (codé, `snow.learned_melt`) ; seul libre, il n'a rien amélioré le 25 novembre.
- (âge du manteau, T, chute récente, couvert) → albédo dans (0,4 ; 0,9), contraint par l'albédo MODIS.

Banc pour juger : équivalent en eau contre CanSWE et NEISIM (date de disparition, maximum), albédo contre MCD43, sur des sites sans calage.

### NEI-5. Facteur de fonte et carte imposée (meandre/hydrotel/snow.py:324-389 `DegreJourModifie.forward` ; hydrotel_column.py:243-245, 377-414 ; field_network.py:1108-1120)

Rôle : coefficient de fonte par classe de couvert et par tronçon.

Rabotages, portes et valeurs en dur :
- hydrotel_column.py:243-245 : trois facteurs `12`, `14`, `16` mm/(°C·j) (conifères, feuillus, découvert), scalaires appris pour toute la province.
- hydrotel_column.py:377-379 : échelle `clamp(C_f/4.5, 0.15, 1.8)` par tronçon.
- snow.py:347-351 : modulation sinusoïdale du calendrier, amplitude `0.5`, phase jour `81`, période 365 j.
- field_network.py:1110-1120 : C_f et T_melt remplacés par une carte calée sur NEISIM (`spatial.imposed_fields`) : sans gradient, sans repasser par les bornes ; T_melt n'est borné nulle part en aval.
- hydrotel_column.py:409-410 : un seul seuil de fonte pour les trois classes ; les retards de canopée du champ ne sont pas lus.

Alternatives physiques :
- Indice de température amélioré avec le rayonnement solaire de CaSR (Pellicciotti et al. 2005 ; Hock 2003), codé (`melt_mode = eti`, jamais posé par le pilote) : la saison vient du rayonnement observé, pas d'une sinusoïde.
- Bilan d'énergie de NEI-4, qui retire le facteur de fonte.
- Rayonnement sous couvert par Beer-Lambert et le LAI, au lieu d'un facteur par classe.

Alternatives par petit MLP :
- (T, rayonnement net, vent, humidité, couvert) → flux de fonte ≥ 0, monotone en T et rayonnement, préentraîné sur NEISIM hors modèle.

Banc pour juger : date de fin de fonte contre NEISIM et MOD10A1 sur un printemps hâtif et un printemps tardif ; insensibilité au calendrier quand le rayonnement est décalé.

### NEI-6. `indice_radiation`, `init_ce`, `degre_jour_effectif` (meandre/hydrotel/snow.py:67-160)

Rôle : rayonnement potentiel de la pente et degrés-jours intégrés sur un cycle diurne sinusoïdal.

Rabotages, portes et valeurs en dur :
- hydrotel_column.py:360-363 : orientation quantifiée en 8 secteurs, repli code 7 sans donnée.
- snow.py:126 : indice 1 si l'ensoleillement horizontal est nul.
- snow.py:140-160 : cycle diurne sinusoïdal entre Tmin et Tmax (approximation acceptable).

Alternatives physiques : orientation continue (sin et cos de l'aspect déjà disponibles) ; rayonnement horaire de CaSR à la place du cycle sinusoïdal. Alternatives par petit MLP : aucune.

### GEL-1. `Rankinen.forward` (meandre/hydrotel/frost.py:61)

Rôle : profil de température du sol (°C), nœuds tous les 5 cm.

Rabotages, portes et valeurs en dur :
- frost.py:96-105 : schéma `relaxed` : chaque profondeur relaxe vers l'air au taux 1 − exp(−Δt α/(2z)²), sans conduction entre nœuds (Rankinen et al. 2004).
- frost.py:81 : amortissement nival `exp(−fs × hauteur)`, fs appris dans (0,5 ; 6) m⁻¹ (loi empirique).
- frost.py:85 et field_network.py:70 : diffusivité apprise dans (4e-8 ; 2,2e-7) m²/s, indépendante de θ et de la glace.
- frost.py:39 et hydrotel_column.py:716 : profil initial uniforme à 4 °C ; replis kt 0,8, cs 1e6, cice 4e6.

Alternatives physiques :
- Équation de la chaleur avec changement de phase (codée sans changement de phase : `column.frost_scheme = conduction`) ; conductivité de Johansen (1975) fonction de θ, de la texture et de la glace ; capacité des constituants (Farouki 1981) ; chaleur latente par la courbe de gel (Dall'Amico et al. 2011).
- Isolation nivale par la résistance hauteur/λ_neige avec λ de Sturm (NEI-3), au lieu de exp(−fs h).
- Température profonde égale à la moyenne annuelle de l'air du tronçon.

Alternatives par petit MLP :
- (θ, porosité, texture, teneur en glace) → diffusivité positive, si la loi de Johansen ne suffit pas.

Banc pour juger : température du sol à 5, 20, 50 et 100 cm contre les stations climatologiques qui la mesurent (réseau du ministère et ECCC) et contre les profils de gel publiés.

### GEL-2. `_frost_depth_cm` (meandre/hydrotel/frost.py:157)

Rôle : profondeur de gel (cm), au dernier nœud sous le seuil, interpolée.

Rabotages, portes et valeurs en dur :
- frost.py:160 : seuil `−0.5` °C.
- frost.py:162-163 : choix d'indice entier, sans gradient par la position.
- frost.py:174 : plage de congélation `0` °C par défaut, dérivée divergente sur un profil isotherme.

Alternatives physiques :
- Teneur en glace par couche par la courbe caractéristique de gel (Clausius-Clapeyron sur la courbe de rétention, Dall'Amico et al. 2011 ; Hansson et al. 2004), au lieu d'une profondeur de front. Les portes de GEL-4 lisent alors une teneur en glace.

Alternatives par petit MLP :
- (température du nœud, θ, θs, texture) → fraction gelée dans [0, 1], décroissante en température.

Banc pour juger : profondeur de gel contre les tubes de gel publiés ; continuité de la fraction gelée en température.

### GEL-3. Maillage du gel (meandre/vertical/hydrotel_column.py:625-630, 661)

Rôle : nombre de nœuds du profil de température.

Rabotages, portes et valeurs en dur :
- profondeur du maillage = z1 + moyenne détachée de Z2 et Z3 sur tout le domaine chargé, Δz = 0,05 m : le modèle d'un tronçon dépend du domaine simulé (perte 2022-2024 de 1,204 contre 1,192 selon le domaine sur le sous-bassin 089907).

Alternatives physiques : maillage propre à chaque tronçon jusqu'à sa profondeur, ou profondeur de référence déclarée commune. Alternatives par petit MLP : aucune.

Banc pour juger : sortie d'un tronçon identique au bit qu'il soit simulé seul ou dans la province.

### GEL-4. Portes du sol gelé (meandre/hydrotel/bv3c2.py:334-371, 456-463, 490, 503-504)

Rôle : freins de l'infiltration, des échanges entre couches, des sorties latérales et de la percolation quand le sol gèle.

Rabotages, portes et valeurs en dur :
- bv3c2.py:334 : porte booléenne `gel > 0 et SWE < 10 mm` (`column.frozen_gate_snow_cutoff_mm`) : sous 10 mm de neige, le sol est gelé ; au-dessus, il ne l'est plus.
- bv3c2.py:357 : part gelée = profondeur de gel / z1, `clamp(0, 1)` : 15 cm de gel ferment le sol.
- bv3c2.py:359, 371 : frein `1 − amplitude × part`, amplitude `1.0`, appliqué à toutes les couches (mode `layer1`).
- bv3c2.py:463 : percolation de la couche 3 × `0.5` dès que le sol gèle (`l3_gel_facteur`, jamais posé).
- bv3c2.py:503-504 : capacité d'infiltration `K_sat1 (1 − part gelée)`.
- bv3c2.py:252 : porte surfacique de Koren écrite en dur à False.

Alternatives physiques :
- Impédance de la glace K × 10^(−Ω F_glace) par couche (Hansson et al. 2004 ; Swenson et al. 2012), Ω = 6 publiée, codée (`column.frozen_conductivity = ice_impedance`) : retire le seuil de neige, l'amplitude, le facteur 0,5 et le frein unique. Elle demande la teneur en glace par couche (GEL-2).
- Infiltration en sol gelé de Zhao et Gray (1999), fonction de la teneur en glace et de la température.
- Avec Richards maillé : K(ψ) de chaque maille réduite par sa propre teneur en glace ; plus de porte.

Alternatives par petit MLP :
- (fraction gelée, θ/θs, hauteur de neige) → facteur de conductivité dans [0, 1], décroissant en glace.

Banc pour juger : ruissellement de fonte sur sol gelé et non gelé (même manteau) contre les observations publiées (bassins expérimentaux des Prairies et du Québec) ; continuité du flux quand le manteau passe 10 mm.

## Évapotranspiration et végétation

### ET-1. `ETModule.penman_monteith` (meandre/vertical/evapotranspiration.py:31)

Rôle : ETP du gazon de référence FAO-56 en mm/j, à partir de Tmin, Tmax, du rayonnement net (MJ/m²/j), du vent à 2 m (m/s) et de la pression de vapeur (kPa). Appelée par `HydrotelColumn._etp` (hydrotel_column.py:1135).

Rabotages, portes et valeurs en dur :
- evapotranspiration.py:72-73 : coefficients du gazon de référence `900.0`, `0.34 * u2`, `0.408` : la résistance de surface (70 s/m) et la résistance aérodynamique d'un gazon de 0,12 m sont figées pour tout couvert, forêt comprise.
- evapotranspiration.py:65 et physics.py:6 : constante psychrométrique `0.0665` kPa/°C, sans correction d'altitude.
- evapotranspiration.py:68 : flux de chaleur du sol `G = 0`.
- evapotranspiration.py:58 et 76 : déficit de vapeur et ETP bornés à zéro (`clamp(min=0.0)`) : la rosée est ignorée.
- evapotranspiration.py:75 : `denom + 1e-6`.

Alternatives physiques :
- Penman-Monteith complet (Monteith 1965) avec résistance aérodynamique tirée de la hauteur du couvert et du vent, et résistance de surface de Jarvis (1976) ou de Stewart (1988) fonction du rayonnement, du déficit de vapeur, de la température et du potentiel de l'eau du sol. K_c disparaît alors (voir ET-5).
- Constante psychrométrique fonction de la pression atmosphérique, tirée de l'altitude (FAO-56, éq. 7).
- G tiré du profil de température du sol déjà simulé par le gel (conduction entre la surface et le premier nœud).
- Condensation comptée comme apport quand le déficit est négatif.

Alternatives par petit MLP :
- (déficit de vapeur, rayonnement, température, ψ racinaire, LAI, classe de couvert) → conductance de surface positive, décroissante en déficit, croissante en rayonnement et en ψ (Zhao et al. 2019 ; ElGhawi et al. 2023), insérée dans l'équation de Penman-Monteith, pas en sortie de l'ETP. Préentraînement sur les tours de flux (FLUXNET, AmeriFlux canadiennes), jugement sur ECOSTRESS en forme.

Banc pour juger : ETR simulée contre les tours de flux boréales et tempérées sur des journées sans stress hydrique, puis rapport ETR/ETP par couvert contre ECOSTRESS, hors de la perte.

### ET-2. `_stress` (meandre/hydrotel/et.py:19)

Rôle : facteur de stress hydrique sans dimension, (1 − e^(−α f))/(1 − 2 e^(−α) + e^(−α f)), forme d'Hydrotel (bv3c2.cpp:2266), appliqué à l'évaporation du sol et à la transpiration.

Rabotages, portes et valeurs en dur :
- et.py:20-23 : loi empirique ; α est un seul scalaire appris pour toute la province (`log_etr_alpha`, départ `log(4.5)`, hydrotel_column.py:241, settings.py:211).
- Son argument f est l'eau utile (θ − θwp)/(θfc − θwp) (voir ET-3) : la loi repose entièrement sur la capacité au champ et le point de flétrissement.

Alternatives physiques :
- Fonction de Feddes et al. (1978) en potentiel matriciel ψ, avec les succions de Feddes publiées par couvert, ψ donné par la courbe de van Genuchten de chaque couche. C'est une fonction par morceaux : la version continue est la loi en S de van Genuchten (1987), α(ψ) = 1/(1 + (ψ/ψ50)^p), avec ψ50 et p par couvert publiés.
- Prélèvement racinaire par Darcy entre le sol et la racine : flux = K(ψ) (ψ_sol − ψ_racine)/résistance, borné par la demande (Lai et Katul 2000 ; modèle de Couvreur et al. 2012). Pas de seuil : le flux tombe avec K(ψ).

Alternatives par petit MLP :
- (ψ par couche, densité racinaire par couche, ETP) → facteur dans [0, 1], monotone croissant en ψ (poids positifs) et décroissant en ETP ; distillé d'abord sur la loi de van Genuchten 1987.

Banc pour juger : colonne seule, sécheresse de 60 jours sur trois sols (sable, loam, argile), ETR/ETP contre la courbe publiée de Feddes et contre les tours de flux en août sec.

### ET-3. `calcule_etr` (meandre/hydrotel/et.py:26)

Rôle : ETR par couche en m par pas : évaporation du sol nu sur la couche 1, transpiration répartie sur la zone racinaire. Entrées : θ1, θ2, θ3 (m³/m³), ETP par classe (m), profondeur racinaire (m), indice foliaire, θfc et θwp de la couche 1, α, épaisseurs. Sorties : etr1, etr2, etr3 (m).

Rabotages, portes et valeurs en dur :
- et.py:53 : eau utile de la couche 1 `clamp((θ1 − θwp)/(θfc − θwp), 0, 1)` : notion agronomique et porte double (zéro sous θwp, plafond au-dessus de θfc).
- et.py:71 : stress de toute la zone racinaire jugé avec θfc et θwp de la seule couche 1 (mode `layer1`, défaut de `column.root_zone_stress`).
- et.py:51 : partage sol/végétation par extinction `exp(−des × LAI)`, `des = 0.6` uniforme (settings.py:212).
- et.py:16, 79 : `BETA = 1.1` (constantes.hpp:48), facteur de transpiration entre 1,0 et 1,1 selon le rapport esnu/evapo.
- et.py:55, 79 : `coef_assech = 1.0` (settings.py:213).
- et.py:50 : porte `etp > 0`.
- et.py:81-85 : transpiration répartie au prorata de θ_i dz_i, l'eau totale de chaque couche et non l'eau disponible ; porte `zc > 0` ; planchers `1e-12`.
- et.py:65-69 : profondeur racinaire plafonnée à l'épaisseur du sol, planchers à zéro.
- et.py:59 : `dz1` calculé puis écrasé à la ligne 66 (code sans effet).
- Aucune borne par l'eau disponible : la négativité est refoulée dans le sol (voir le sol, cascade).

Alternatives physiques :
- Évaporation du sol nu en deux phases de Ritchie (1972), ou par la résistance de surface du sol fonction de θ1 (Sellers et al. 1992), sans θfc ni θwp.
- Partage par le rayonnement transmis sous couvert (Beer-Lambert) avec un coefficient d'extinction mesuré par couvert, au lieu d'un `des` uniforme.
- Prélèvement par couche selon la densité racinaire et K(ψ) de chaque couche, avec compensation (Jarvis 1989) : une couche humide compense une couche sèche.

Alternatives par petit MLP :
- (ψ par couche, densité racinaire par couche, ETP, LAI) → répartition de la transpiration entre couches par softmax (somme 1), plus le facteur global de ET-2.
- (θ1 ou ψ1, LAI, ETP) → part du sol nu dans [0, 1].

Banc pour juger : bilan fermé (ETR ≤ ETP, aucune couche sous θr), sécheresse de 60 jours, et absence de transpiration quand toute la zone racinaire est à ψ = 150 m sans qu'aucun seuil ne l'impose.

### ET-4. `HydrotelColumn.params_from_nerf`, bloc ETR et K_c (meandre/vertical/hydrotel_column.py:563-654)

Rôle : assembler les classes d'ETR (part, indice foliaire, racines), le K_c et les propriétés de sol de l'ETR.

Rabotages, portes et valeurs en dur :
- hydrotel_column.py:639-649 : K_c du champ écrêté par couvert, forêt (0,6 ; 1,4), cultures (0,3 ; 1,3), autres (0,3 ; 1,2) (settings.py:73-75). Sous la phénologie, ce K_c borné ne sert qu'aux classes non modulées : feuillus et cultures lisent le K_c brut du champ (model.py:689, 692-695).
- hydrotel_column.py:650 : `thetacc = θfc_1`, `thetapf = θwp_1` passés à l'ETR (notion agronomique).
- hydrotel_column.py:651 : `des = 0.6`, `coef_assech = 1.0` uniformes.
- hydrotel_column.py:570-574 et 1480-1490 : cycles par défaut de LAI et de racines (tables `_JBP`, `_LEAF`, `_ROOT`) en repli des profils du projet PHYSITEL : par exemple racines feuillus 1,5 m, conifères 1,0 m, cultures de 0 à 0,8 m ; LAI conifères 5 toute l'année.
- hydrotel_column.py:368-374 : repli, sans fraction de conifères toute la forêt va en feuillus ; les forêts mixtes sont comptées en feuillus.
- hydrotel_column.py:595-602 : classe « ouverts » = reste `clamp(fsa − couverts, min=0)`, parts non normalisées.

Alternatives physiques :
- LAI saisonnier mesuré (MODIS MCD15, Copernicus) par tronçon et par classe, au lieu des tables DELISLE.
- Profondeurs racinaires par biome de Schenk et Jackson (2002), avec la profondeur du sol comme plafond.
- K_c supprimé au profit de la conductance de surface de ET-1.

Alternatives par petit MLP : aucune ; ce bloc doit lire des données, pas apprendre.

Banc pour juger : somme des parts de classe égale à la fraction de sol de chaque tronçon ; LAI interpolé contre MODIS sur une année.

### ET-5. `PhenologyModulator` (meandre/temporal/phenology_modulator.py:66-223) et son application (meandre/model.py:398-404, 667-695 ; hydrotel_column.py:1255-1288)

Rôle : forme saisonnière de K_c des feuillus et des cultures : levée par degrés-jours, sénescence par la longueur du jour.

Rabotages, portes et valeurs en dur :
- phenology_modulator.py:107-117 : levée à 56,81 °C·j, longueur du jour critique 11,82 h, largeurs 21,1 °C·j et 0,9 h, paramètres calés sur MODIS puis gelés (`requires_grad_(False)`, `torch.no_grad`).
- phenology_modulator.py:149, 167 : porte de calendrier, sénescence permise seulement après le jour 172 (settings.py:248).
- phenology_modulator.py:217-222 : degrés-jours au-dessus de 10 °C (settings.py:243), remis à zéro le 1er janvier (porte de calendrier).
- phenology_modulator.py:165-168 : cultures, levée à 500 °C·j, largeur 100 °C·j.
- phenology_modulator.py:185-190 : K_c de dormance borné (0,05 ; 1), facteur de plateau (0,5 ; 2), plancher 0,05 ; deux scalaires appris pour toute la province.
- phenology_modulator.py:137 : déclinaison de Cooper (formule astronomique approchée, acceptable).
- Conifères, milieux humides et ouverts : demande constante dans l'année.
- hydrotel_column.py:1275-1285 : la demande des classes non modulées est obtenue en divisant par le K_c dynamique des feuillus (`clamp(min=1e-6)`) : couplage numérique entre classes.

Alternatives physiques :
- Débourrement par le modèle unifié de Chuine (2000), besoin de froid puis forçage thermique, sans remise à zéro au 1er janvier.
- Sénescence par photopériode et température (Delpierre et al. 2009), sans porte au jour 172.
- Indice de saison de croissance de Jolly et al. (2005), fonction continue de Tmin, de la photopériode et du déficit de vapeur, qui s'applique aussi aux conifères.
- LAI observé (MODIS) en entrée directe, ce qui retire tout modèle phénologique pour la période historique ; le modèle ne sert qu'aux scénarios.

Alternatives par petit MLP :
- (cumul de chaleur, cumul de froid, photopériode, Tmin) → indice de croissance dans [0, 1], monotone en cumul de chaleur, entraîné hors modèle sur le LAI MODIS par classe, puis gelé.

Banc pour juger : dates de débourrement et de sénescence contre MODIS MCD12Q2 par classe et par année, y compris les printemps hâtifs.

### ET-6. `HydrotelColumn.forward`, demande sous la neige (meandre/vertical/hydrotel_column.py:1245-1253)

Rôle : réduit l'ETP et la demande de l'eau libre sous le manteau.

Rabotages, portes et valeurs en dur :
- fraction enneigée `1 − exp(−SWE/5 mm)` (settings.py:218), loi empirique.
- rayonnement net du forçage supposé à albédo 0,23 (settings.py:219), corrigé par l'albédo de la neige simulée.
- `clamp(min=0)` aux lignes 1249-1250.

Alternatives physiques :
- Rayonnement net recalculé avec l'albédo de surface composite (neige et couvert), à partir du rayonnement solaire et atmosphérique de CaSR.
- Fraction enneigée de Niu et Yang (2007), fonction de la hauteur et de la densité.
- Sublimation explicite du manteau (voir neige) au lieu d'une demande réduite.

Alternatives par petit MLP :
- (SWE, hauteur de neige, part forestière) → fraction enneigée dans [0, 1], croissante en SWE, contrainte par la couverture de neige MODIS en forme.

Banc pour juger : fraction enneigée contre MOD10A1 au printemps, hors de la perte.

### ET-7. `HydrotelColumn.forward`, frein par le sol froid (meandre/vertical/hydrotel_column.py:1311-1327)

Rôle : facteur 1 − exp(−softplus(T)/1 °C) sur l'ETR de chaque couche, T moyenne du profil de gel dans la couche.

Rabotages, portes et valeurs en dur :
- `T_ref = 1.0` °C (configuration, `column.transpiration_soil_temp_ref`).
- Le facteur s'applique aussi à l'évaporation du sol nu contenue dans etr1, pas seulement à la transpiration.
- hydrotel_column.py:1314, 1325 : replis `dz = 0.05` et température du dernier nœud pour une couche sans nœud.

Alternatives physiques :
- Conductance racinaire réduite par la viscosité de l'eau et la perméabilité des membranes au froid (Kramer et Boyer 1995), avec la loi de Vogel déjà codée pour la viscosité.
- Transpiration nulle sur l'eau gelée seulement : la fraction d'eau liquide de la courbe de gel (voir gel) limite le prélèvement, sans facteur de température.

Alternatives par petit MLP :
- (T du sol par couche, fraction gelée, jour) → facteur dans [0, 1], croissant en T.

Banc pour juger : reprise de la transpiration au printemps contre les tours de flux boréales (date du premier jour d'ETR à plus de 1 mm/j).

### ET-8. Interception (meandre/vertical/hydrotel_column.py:835-854, 1289-1297)

Rôle : réservoir d'interception de la pluie sur le couvert, évaporé à la demande.

Rabotages, portes et valeurs en dur :
- capacité `2.0` mm en forêt, `1.0` mm en culture (settings.py:68-69), constante dans l'année et indépendante du LAI.
- seule la pluie est interceptée, pas la neige.
- `cover = clamp(f_forest + f_agri, 0, 1)` ; captage `minimum(pluie × couvert, capacité libre)`.
- évaporation à `etp_ref × couvert × 1.0` (settings.py:70), sans K_c ni facteur de neige.

Alternatives physiques :
- Modèle analytique de Gash (1979, révisé 1995) avec capacité proportionnelle au LAI saisonnier et taux d'évaporation pendant la pluie tiré de Penman-Monteith à résistance de surface nulle.
- Interception et sublimation de la neige par les conifères (Hedstrom et Pomeroy 1998 ; Pomeroy et al. 1998).

Alternatives par petit MLP :
- (pluie, LAI, vent, ETP) → interception de l'épisode, plafonnée par la capacité libre.

Banc pour juger : perte par interception annuelle contre les mesures publiées (15 à 30 % de la pluie sous conifères boréaux).

### ET-9. Évaporation de l'eau libre (meandre/hydrotel/bv3c2.py:703-705, 727-728 ; hydrotel_column.py:1238)

Rôle : évaporation de la fraction d'eau libre (fse) du tronçon.

Rabotages, portes et valeurs en dur :
- hydrotel_column.py:1238 : demande `etp_ref × 1.05` (settings.py:65), coefficient fixe.
- bv3c2.py:705 : évaporation bornée par l'apport du jour, `clamp((apport − etp_eau)/1000, min=0)` : sans stock, un jour sec n'évapore rien de la fraction d'eau ; le déficit est retiré ailleurs (évaporation de l'eau libre au débit latéral et lacs hors réseau, voir nappe et lacs).

Alternatives physiques :
- Évaporation de Penman pour l'eau libre (1948) avec stockage de chaleur du plan d'eau (de Bruin 1982 ; modèle d'équilibre de Finch 2001), qui décale l'évaporation vers l'automne.
- Un seul réservoir d'eau libre par tronçon, au lieu de trois traitements séparés (fraction fse, déficit au débit latéral, lacs hors réseau).

Alternatives par petit MLP :
- (rayonnement net, température de l'air, vent, profondeur moyenne des lacs, jour) → évaporation ≥ 0.

Banc pour juger : évaporation mensuelle contre les bilans de lacs publiés au Québec et en Ontario (lacs expérimentaux), et contre la température de surface des lacs (Landsat) pour le décalage saisonnier.

### ET-10. Extraction de la nappe par les racines (meandre/vertical/hydrotel_column.py:926-964)

Rôle : ETR tirée directement de la nappe.

Rabotages, portes et valeurs en dur :
- `0.15 × ETP × (1 − z/6 m)` (configuration, `extraction_fraction`, `extinction_depth_m`), loi empirique linéaire en profondeur ; défauts de repli 0,35 et 9 m (hydrotel_column.py:995-996).
- plafond par la demande non satisfaite `min(e_max, clamp(ETP − ETR, min=0))` (`groundwater.extraction_capped_by_demand=1`).

Alternatives physiques :
- Remontée capillaire stationnaire depuis la nappe (Gardner 1958), fonction de la profondeur et de la courbe de rétention : elle remplit la couche racinaire, qui transpire normalement ; plus de flux direct nappe-atmosphère.
- Profondeurs d'extinction par couvert et texture (Shah et al. 2007) si un flux direct est gardé.

Alternatives par petit MLP :
- (profondeur de nappe, ψ de la couche 3, ETP, texture) → flux ascendant ≥ 0, décroissant en profondeur.

Banc pour juger : récession de sécheresse sous trois profondeurs de nappe (1, 3, 6 m) contre la solution de Gardner ; puis amplitude estivale aux puits du réseau de suivi.

## Nappe, lacs, milieux humides et prélèvements

### NAP-1. `WaterTable.forward` (meandre/vertical/water_table.py:54) et son appel (hydrotel_column.py:905-964)

Rôle : nappe libre par tronçon, profondeur z (m) comme état, débit de base, extraction, prélèvement.

Rabotages, portes et valeurs en dur :
- configuration `[groundwater]` : profondeur du lit `z_riv = 5` m et porosité de drainage `Sy = 0.05`, uniformes ; hydrotel_column.py:761 lit la porosité du roc dans la table SIGEOM puis la jette.
- water_table.py:89-90 et hydrotel_column.py:922-925 : q = 2 K h²/L², exposant 2 et charge de référence 1 m écrits en dur, K = conductivité du roc × `hillslope_factor` (le même facteur appris que l'écoulement latéral du sol).
- water_table.py:89 : porte, débit nul quand la nappe est sous le lit.
- water_table.py:94 : extraction par les racines en rampe linéaire (EVT de MODFLOW), voir ET-10.
- water_table.py:105 : aucune borne basse, le stock peut descendre sans limite ; water_table.py:108-109 : exfiltration au-dessus de la surface.
- water_table.py:77 : Euler explicite, 4 sous-pas.
- water_table.py:101-102 : prélèvement souterrain sans limite de stock.
- Une nappe par tronçon, sans échange avec les voisins ; état initial S = 0, soit z = 5 m.

Alternatives physiques :
- Profondeur du lit par la hauteur au-dessus du drainage le plus proche (HAND, Nobre et al. 2011), tirée du modèle numérique de terrain, ou par la géométrie hydraulique (Leopold et Maddock 1953).
- Porosité de drainage par lithologie et dépôt (Johnson 1967), en prior ; la table du roc existe déjà.
- Boussinesq sur versant de largeur variable (Troch et al. 2003) ; exposant de récession mesuré par station (Brutsaert et Nieber 1977), médiane 2,27 sur 76 stations, en contrôle et non en paramètre.
- Écoulement régional entre tronçons (Fan et al. 2013) pour les grands aquifères granulaires.
- Schéma implicite pour la nappe, stock borné par construction.

Alternatives par petit MLP :
- (h, L, pente, K) → débit ≥ 0, croissant en h, nul à h = 0, si la loi de Boussinesq ne rend pas les récessions.
- (aire drainée, pente, dépôt) → profondeur du lit dans (0,5 ; 20) m.
- (dépôt, lithologie, épaisseur) → Sy dans (0,005 ; 0,35), contrainte par les niveaux du réseau de suivi.

Banc pour juger : récession sans recharge contre la solution de Boussinesq ; amplitude et calendrier des niveaux aux puits du réseau de suivi (non circulaire), sans les cartes de recharge régionales comme cible.

### NAP-2. Rampe de percolation par la nappe (meandre/vertical/hydrotel_column.py:865-873 ; bv3c2.py:466-467)

Rôle : coupe la percolation quand la nappe remonte vers la base du sol.

Rabotages, portes et valeurs en dur :
- `clamp((z − base du sol)/0,5 m, 0, 1)`, frange de 0,5 m (`groundwater.water_table_coupling`), profondeur calculée avec z_riv = 5 m et Sy = 0,05.

Alternatives physiques : voir SOL-7, Darcy vers la nappe (codé) ou Richards jusqu'à la nappe.

### NAP-3. Lacs hors réseau (meandre/model.py:797-817 dans `HydroModel.simulate` ; 1224-1264 `set_distributed_lakes_from_settings`, `distributed_lakes_values`)

Rôle : part de l'écoulement local qui traverse un lac non routé, réservoir et évaporation.

Rabotages, portes et valeurs en dur :
- model.py:1258 : part `1 − exp(−c f)`, c = `6.7` fixé (loi empirique) ; part mesurée par chemins D8 codée (`lakes.share_table`), éteinte.
- model.py:1241, 1263 : séjour T = D f/(0,5 × précipitation moyenne), D = `171` mm fixé, `T ≥ 1 j` ; R = 0,5 × précipitation moyenne de toute la série.
- model.py:811 : vidange q = f k h^β, β = `1.0`, h_ref = `0.5` m, décalage `1e-9`.
- model.py:813-815 : évaporation `(ETP_eau − apport)+ × f`, plafonnée par le stock ; stock borné à zéro.
- model.py:1217 : c et T en tampons non appris (`lakes.learn = []`).
- model.py:817 : état détaché d'un bloc à l'autre.

Alternatives physiques :
- Part mesurée par chemins D8 jusqu'au premier plan d'eau (codée, moyenne 0,31 sur 24 406 tronçons).
- Hauteur mobilisable tirée de la bathymétrie (profondeur moyenne de HydroLAKES, Messager et al. 2016) ; R pris sur l'écoulement simulé du tronçon.
- Loi de seuil Q = C L h^1,5 au-dessus de l'exutoire (Chow 1959) ; remplissage et débordement des lacs du Bouclier (Spence et Woo 2006).
- Évaporation de Penman eau libre avec stockage de chaleur (voir ET-9).

Alternatives par petit MLP :
- (aire et profondeur moyenne des lacs, relief) → hauteur mobilisable D > 0.

Banc pour juger : temps de réponse et amortissement des crues en aval de bassins lacustres (Côte-Nord, Abitibi) contre les observés, à poids figés.

### NAP-4. Lacs routés (meandre/routing/operator_routing.py:304 `_lagged_lake_release`, 327 `route_operator` ; field_network.py:810 `lake_params` ; pilot.py:745-778)

Rôle : débit d'un lac sur le réseau, Q = min(k h^β A, S/Δt), sur le stock de la veille.

Rabotages, portes et valeurs en dur :
- pilot.py:768-770 : k et β repris du calage d'Hydrotel (troncon.trl), hors gradient ; replis k = `1e-4` s⁻¹, β = `1.5`.
- field_network.py:834-843 : pour les lacs sans tarage, tête du champ, k dans (1e-6 ; 1e-2), β dans (1,0 ; 2,5).
- pilot.py:776 : surface de repli `1.0` km².
- operator_routing.py:322-324 : hauteur `≥ 1e-6`, plafond par le stock.
- operator_routing.py:486-489 : stock borné à zéro après évaporation et détaché chaque jour : k et β n'apprennent que par la sortie du jour.
- lake.py (`LakeModule`, Newton) et dam.py (barrages) ne sont jamais appelés.

Alternatives physiques :
- Loi de seuil à largeur d'exutoire mesurée (ou tirée de l'aire drainée par géométrie hydraulique), surfaces de HydroLAKES.
- Gradient à travers le stock, tronqué au bloc comme le reste de l'état.
- Lâchers observés aux barrages (le module existe, sans données branchées).

Alternatives par petit MLP :
- (aire du lac, aire drainée, pente de l'exutoire) → k > 0.

Banc pour juger : laminage d'une crue synthétique par un lac de surface connue contre la solution de Puls modifiée ; puis stations en aval de grands lacs.

### NAP-5. Milieu humide isolé (meandre/hydrotel/wetland.py:57 `calcul_milieu_humide_isole`, 36 `wetland_geom_vec`, 49 `capped_wetland_demand` ; hydrotel_column.py:669 `_wetland_from_territorial`, 1411-1442)

Rôle : réservoir de SWAT par tronçon qui reçoit une part de la production.

Rabotages, portes et valeurs en dur :
- wetland.py:44-45, 67 : surface B V^A (loi puissance de SWAT).
- wetland.py:68 : évaporation `10 × c_ev × ETP × surface`, c_ev du projet, repli `0.6`.
- wetland.py:69 : infiltration `K × surface`, K repli `0.5`.
- wetland.py:102-111 : sortie (V − V_normal)/c_prod sous le maximum, V − V_max au-dessus : la sortie chute d'un coup au passage du maximum (plus d'eau, moins de débit) ; c_prod repli `10` j ; loi continue codée (`wetland.outflow_law = continuous`), éteinte.
- wetland.py:83-88 : volume sous 0,001 m³ remis à zéro, le négatif reporté sur l'infiltration puis l'évaporation, qui peut devenir négative.
- hydrotel_column.py:687-690 : replis de géométrie 0,3 m, 0,8, 0,2 m ; tronçons sans milieu humide reçoivent une géométrie factice de 1 km².
- hydrotel_column.py:1426-1427 : évaporation plafonnée par la demande que le sol n'a pas satisfaite.

Alternatives physiques :
- Relations volume-surface-profondeur de Hayashi et van der Kamp (2000) ; sortie par seuil ; stockage en dépression à contribution variable (Shook et Pomeroy 2011).
- Évaporation de Priestley et Taylor (1972) pour les surfaces humides.
- Tourbières : nappe à conductivité décroissante avec la profondeur (modèle acrotelme-catotelme, Ingram 1983).

Alternatives par petit MLP :
- (volume relatif, aire, pente) → débit sortant ≥ 0, croissant en volume.

Banc pour juger : sortie monotone en volume, bilan fermé, aucune évaporation négative.

### NAP-6. Prélèvements (meandre/routing/operator_routing.py:387-431 ; model.py:657-665 ; water_table.py:101-102)

Rôle : prélèvements de surface au routage, souterrains dans la nappe du tronçon.

Rabotages, portes et valeurs en dur :
- operator_routing.py:398-431 : débit négatif épinglé à zéro, le déficit n'est pas compté au bilan.
- model.py:665 : conversion sur l'aire locale avec plancher `1e-3` km².
- nappe : prélèvement sans limite de stock.

Alternatives physiques : demande non satisfaite comptée au bilan des usages ; prélèvement d'un puits réparti sur sa zone d'appel. Alternatives par petit MLP : aucune.

Banc pour juger : bilan d'eau fermé quand la demande dépasse le débit.

## Routage

### ROU-1. Routage des rivières (meandre/routing/message_passing.py:128 `RoutingLayer.forward`, 205-207 ; operator_routing.py:327 `route_operator`)

Rôle : un réservoir linéaire par tronçon, c2 = τ/(1 + τ), τ = temps de parcours / 1 jour, un pas par jour.

Rabotages, portes et valeurs en dur :
- message_passing.py:205-207 : réservoir linéaire sans translation ; la dispersion croît avec le nombre de tronçons traversés, sans paramètre de diffusion physique.
- message_passing.py:73-74 : un seul sous-pas sous `travel_time`.
- operator_routing.py:398-431 : débit négatif épinglé à zéro (5 itérations au plus).
- message_passing.py:180 : sans aire, un apport en mm/j est pris pour des m³/s (repli).
- Schéma `operator-lagged` : `LakeModule` (Newton) et le schéma de Muskingum à K et x existent, inactifs.

Alternatives physiques :
- Muskingum-Cunge à diffusion physique, D = Q/(2 B S0) (Cunge 1969), avec largeur et pente du tronçon tirées de la géométrie hydraulique ; onde diffusive (Mizukami et al. 2016, mizuRoute).
- Sous-pas horaires pour les tronçons courts (temps de parcours inférieur à quelques heures).

Alternatives par petit MLP : aucune pour le schéma.

Banc pour juger : impulsion sur une cascade de tronçons de longueur et pente du territoire, temps d'arrivée et atténuation contre la solution de l'onde diffusive.

### ROU-2. Temps de parcours (meandre/model.py:1147 `_set_travel_time_anchor` ; field_network.py:747 `set_routing_anchor`, 1069-1077)

Rôle : τ = L/c par tronçon, modulé par le champ.

Rabotages, portes et valeurs en dur :
- célérité uniforme `0.7` m/s (`routing.celerity_m_per_s`).
- field_network.py:1073 : modulation par le champ `exp(1.5 tanh(x/1.5))`, facteur de 0,22 à 4,48.
- field_network.py:807, 1074 : plafond `48` h (borne de `routing.muskingum_k_hours`), touche les tronçons de plus de 121 km ; plancher `1e-4` h.
- field_network.py:799 : longueur minimale 50 m, NaN remplacé par 1 km ; model.py:1161 : exutoire à la longueur médiane.
- sortie `x_musk` du champ calculée et ignorée ; `K_musk_hours` non lue aux lacs.

Alternatives physiques :
- Célérité cinématique dépendant du débit par la géométrie hydraulique (Leopold et Maddock 1953) : c = (5/3) v pour Manning, v tirée du débit, de la largeur et de la pente ; codée en partie (`dq_celerity`, non posée par le pilote).
- Rugosité de Manning par classe de lit, sans modulation libre.

Alternatives par petit MLP :
- (aire drainée, pente du chenal, débit de la veille) → célérité > 0, croissante en débit.

Banc pour juger : décalage des pointes entre stations amont et aval d'un même cours d'eau (corrélation croisée des débits observés).

### ROU-3. Hydrogramme géomorphologique (meandre/model.py:717-734, 1167 `set_hgm_kernel` ; pilot.py:711-735 ; hgm_loader.py)

Rôle : étale la production de chaque tronçon sur au plus 10 jours par un noyau d'Hydrotel lu du projet PHYSITEL.

Rabotages, portes et valeurs en dur :
- noyau précalculé, figé, non appris ; posé sans condition (pilot.py:733), le réglage annoncé en commentaire n'est pas lu ; branche morte `elif False` (pilot.py:729).
- hgm_loader.py:65, 71 : poids d'aire 1 sans aire, réponse instantanée pour une UHRH-lac.

Alternatives physiques :
- Hydrogramme unitaire géomorphologique tiré de la fonction de largeur du tronçon et d'une vitesse de versant (Rodríguez-Iturbe et Valdés 1979 ; Rinaldo et al. 1991).
- Avec un écoulement de versant explicite (sol de Richards et Dupuit), le noyau devient superflu pour la part souterraine ; il ne reste que le ruissellement de surface.

Alternatives par petit MLP :
- (aire, longueur de versant, pente, densité de drainage) → forme et échelle d'une loi gamma, masse conservée.

Banc pour juger : temps de montée des petits bassins (moins de 100 km²) contre l'observé, sur des épisodes isolés.

## Champ spatial des paramètres

### CHA-1. Bornes des sorties (meandre/spatial/field_network.py:64-79 `FIELD_BOUNDS`, 971 `_apply_constraints`)

Rôle : chaque sortie du réseau passe par une sigmoïde entre des bornes fixes.

Rabotages, portes et valeurs en dur :
- porosités (0,20 ; 0,60), mais sous prior par tronçon `clamp(c exp(0,20 z), 0,05, 0,75)` (0,95 pour la couche 1), écrêtage dur sans gradient au-delà (field_network.py:1013).
- θfc/θs (0,30 ; 0,85), θwp/θfc (0,05 ; 0,60), vg_n (1,3 ; 2,7), K_c (0,3 ; 1,5), Z2 (0,30 ; 1,50), Z3 (0,50 ; 4,00), C_f (0,5 ; 8), T_melt (−2 ; 3), diffusivité (4e-8 ; 2,2e-7), fs (0,5 ; 6), hillslope_factor (1 ; 1000) centre 100.
- K_sat : bornes par tronçon texture/3 et texture × 3 (Saxton et Rawls, pilot.py:580-598) ; pente `0.25` en dur (field_network.py:1017).
- Centres logarithmiques et pentes déclarés (`[field_constraints]`).

Alternatives physiques :
- Priors lognormaux ou bêta centrés sur la pédotransfert (Rosetta) et sur les mesures, écart-type publié, sans borne dure ; une borne ne reste que là où la physique l'impose (θr < θs, n > 1).

Alternatives par petit MLP : aucune (c'est la sortie du réseau elle-même).

Banc pour juger : part des tronçons collés à une borne (à zéro, idéalement), et dispersion des paramètres contre les mesures disponibles (levés IRDA pour les sols).

### CHA-2. Sorties mortes (meandre/spatial/field_network.py ; lecteurs dans hydrotel_column.py, bv3c2.py, frost.py)

Rôle : sorties du champ qu'aucun calcul exécuté ne lit sous la configuration.

Liste (14 sur 36) : manning_n, k_gw, T_gw, K_atm, x_musk, krec, dT_canopee_feu, dT_canopee_conif, k_sub, k_vert_3, k_lat_3, c_conn_3, K_aquifer, vsa_exponent. S'y ajoutent K_musk_hours aux lacs, θwp_2 et θwp_3 sans gradient, et C_f et T_melt là où la carte imposée les remplace. Le prior de littérature tire encore la moyenne de k_gw, krec et des deux retards de canopée.

Alternative : retirer ces sorties et leurs termes de prior ; elles partagent le tronc du champ avec les sorties lues.

Banc pour juger : sonde des sorties lues (`meandre/probes/field_outputs.py`), gradient nul attendu pour aucune sortie restante.

### CHA-3. Prior de littérature et départ (meandre/spatial/field_network.py:419 `init_from_literature`, 480 `_literature_raw_vector`, 1232 `physical_prior_loss`)

Rôle : départ du champ et rappel de la moyenne de chaque sortie vers des valeurs de la littérature (`w_prior = 0.005`).

Rabotages, portes et valeurs en dur :
- cibles uniformes : K_sat 0,080, 0,040, 0,015 m/j ; porosités 0,46, 0,44, 0,42 ; θfc 0,30, 0,30, 0,28 ; θwp 0,125, 0,125, 0,12 ; C_f 4,5 ; T_melt −0,5 ; vg_n 1,5 ; K_c 1,0 ; Z2 0,70 ; Z3 1,00 ; krec 2e-5 ; poids `physical_prior_weights` (0,1 à 1,0).
- poids de sortie réduits à 0,1 au départ (`literature_weight_shrink`).
- au départ à froid, les cibles uniformes sont relues sous les bornes de texture : K_sat part à 0,36, 0,47 et 0,75 fois la texture (calcul de lecture, non mesuré).

Alternatives physiques :
- Départ et prior par tronçon tirés des cartes (texture, dépôts, occupation du sol) au lieu de cibles moyennes uniformes ; un prior de moyenne provinciale n'a pas de sens physique quand les sols varient du sable à l'argile.

Alternatives par petit MLP : aucune.

### CHA-4. Carte de fonte imposée (meandre/spatial/field_network.py:1108-1120 ; pilot.py:902-907)

Voir NEI-5 : C_f et T_melt remplacés par une carte calée sur NEISIM, sans gradient ni bornes ; le prior de littérature continue d'agir sur la moyenne de ces sorties.

### CHA-5. Architecture et entrées (meandre/spatial/field_network.py:312, 702-719 ; positional_encoding.py)

Rôle : perceptron de deux couches de 256 neurones, position projetée (centre 72° O, 52° N, rayon 1200 km), six fréquences de Fourier, 17 attributs normalisés.

Valeurs en dur : centre et rayon de projection, nombre de fréquences, largeur.

Alternatives :
- Perceptron sur les attributs seuls, sans position, pour que les paramètres se transfèrent aux bassins non jaugés par les attributs et non par la géographie.
- Régionalisation par fonctions de transfert à l'échelle fine puis agrégation (Samaniego et al. 2010, MPR), qui rend les paramètres indépendants du découpage en tronçons.
- Paramètres dynamiques par petit réseau récurrent (Feng et al. 2022) : à éviter tant que la structure n'est pas établie, un paramètre libre dans le temps absorbe l'erreur de structure.

Banc pour juger : territoire entier retiré de l'entraînement, KGE et termes d'étiage sur ses stations.

## Orchestration et état

### ORC-1. Troncature du gradient et état détaché (meandre/model.py:645-653, 964-969 ; hydrotel_column.py:116, 787-790 ; operator_routing.py:489 ; configuration `chunk_steps = 90`, `tbptt_steps = 365`)

Rôle : l'état de la colonne, des lacs et du routage est détaché à chaque bloc de 90 jours.

Conséquence : l'optimiseur ne voit jamais l'effet de la recharge de printemps sur l'étiage d'été, ni d'un réservoir lent sur la saison suivante ; les stocks des lacs routés sont détachés chaque jour.

Alternatives :
- Blocs d'une année hydrologique (octobre à septembre), avec recalcul par segments pour la mémoire (déjà codé, `compute.gradient_segments`).
- Adjoint continu sur l'année pour les états lents (nappe, couche profonde).

Banc pour juger : sonde de gradient du paramètre de nappe sur le terme d'étiage, avec blocs de 90 et de 365 jours.

### ORC-2. État initial (meandre/model.py:505-512, 557, 611-613 ; chargeurs S_gw = 0)

Rabotages, portes et valeurs en dur : θ = 0,9 × porosité, nappe vide (z = 5 m), lacs vides, débit nul au premier bloc.

Alternative : mise en régime de plusieurs années répétées jusqu'à stationnarité des stocks lents, état sauvegardé avec le modèle.

