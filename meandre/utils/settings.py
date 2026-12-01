"""Réglages du paquet : chaque réglage est déclaré ici, une seule fois.

Le paquet lisait sa physique et son calcul dans l'environnement, en dizaines d'endroits
dispersés. Chaque réglage est maintenant déclaré dans `SCHEMA` avec une clé en anglais,
qui est aussi sa clé dans le fichier de configuration (`column.n_substeps` est la clé
`n_substeps` de la section `[column]`), son ancien nom de variable d'environnement, gardé
comme alias pour que les scripts existants se comportent comme avant, son défaut et son
rôle.

Ordre de priorité, le même que celui de la section [recette] :
    1. la variable d'environnement de l'alias, si elle est posée ;
    2. la valeur du fichier de configuration passée à `configure` ;
    3. le défaut déclaré ici, identique au défaut historique du code.

Un lanceur qui n'appelle pas `configure`, comme les tests ou le banc SLSO, obtient les
étapes 1 et 3 : son comportement ne change pas.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Setting:
    env: str
    kind: type
    default: object
    doc: str


SCHEMA: dict[str, Setting] = {
    # -- Colonne verticale --------------------------------------------------------------
    "column.n_substeps": Setting("MEANDRE_NSUBSTEP", int, None, "Sous-pas du sol par jour ; absent, l'argument de construction de la colonne s'applique."),
    "column.z1": Setting("MEANDRE_Z1", float, 0.15, "Épaisseur de la couche 1 du sol, en mètres, uniforme ; 0,15 jusqu'ici en dur dans la colonne. Épreuve du calendrier de la réponse (2026-10-29) : une couche de surface mince et poreuse joue le rôle de l'horizon organique."),
    "spatial.z1_head": Setting("MEANDRE_Z1_CHAMP", bool, False, "Épaisseur de la couche 1 apprise par tronçon : tête linéaire du champ (fc_z1), nulle au départ en poids et dont le biais rend column.z1, bornée par Z1 de [field.bounds] (2026-10-29) ; absente, column.z1 uniforme."),
    "column.penman_snow": Setting("MEANDRE_PENMAN_NEIGE", bool, False, "Couvert nival dans l'ETP de Penman (R265)."),
    "column.transpiration_soil_temp_ref": Setting("MEANDRE_TRANSP_TSOL_REF", float, None, "Échelle, en degrés, du frein de la transpiration par le sol froid (R264) ; absent, pas de frein."),
    "column.viscosity_tref": Setting("MEANDRE_VISCOSITE_TREF", float, None, "Température de référence, en degrés, de la correction de conductivité par la viscosité de l'eau (Vogel) ; absent, pas de correction."),
    "column.semi_implicit_soil": Setting("MEANDRE_SOL_SEMI_IMPLICITE", bool, False, "Schéma linéairement implicite du sol : gradient borné, graines reproductibles."),
    "column.implicit_outflows": Setting("MEANDRE_SOL_SORTIES_IMPLICITES", bool, False, "Ajoute à la jacobienne du schéma semi-implicite du sol la dérivée des sorties propres à chaque couche (latérale de la couche 2, latérale et percolation de la couche 3), freins de gel compris ; sans effet sans column.semi_implicit_soil. Éteint (clone), ces sorties restent explicites et le critère de Courant ne surveille pas la couche 3 : un jour sans apport, l'écoulement de Dupuit d'un versant raide dépasse la capacité au champ et la teneur en eau oscille d'un jour à l'autre, dérivée journalière −1,9 (R664, 2026-11-25)."),
    "column.hydrostatic_saturated_top": Setting("MEANDRE_HYDROSTATIQUE_HAUT_SATURE", bool, False, "Transmissivite hydrostatique : une couche dont la teneur en eau atteint le haut de la table (saturee, nappe au sommet) prend exactement T et h du sommet, sans passer par l'interpolation du dernier segment. Eteint, la teneur en eau d'une couche saturee tombe sur le bord du dernier segment, large de 3e-5 a 4e-5 en teneur en eau quand la frange capillaire occupe toute la zone non saturee, et la derivee de l'interpolation par rapport aux bornes du segment, donc a la porosite et a l'epaisseur, vaut l'inverse de cette largeur (R690, 2026-11-29)."),
    "column.frozen_gate_amplitude": Setting("MEANDRE_GEL_AMPLITUDE", float, 1.0, "Amplitude de la porte de gel : capacité d'infiltration ks1 (1 − a · fraction gelée), et même facteur sur le drainage de la couche 1 ; 1 reproduit la porte d'origine, qui ferme le sol dès que le gel atteint l'épaisseur de la couche 1 (2026-10-23)."),
    "column.frozen_gate_snow_cutoff_mm": Setting("MEANDRE_GEL_SEUIL_NEIGE", float, 10.0, "Équivalent en eau du manteau, en mm, au-dessus duquel la porte de gel ne s'applique plus (infiltration, drainage de la couche 1, drainage profond) ; 10 reproduit la règle d'Hydrotel, qui laisse le sol gelé perméable sous la neige ; une valeur plus grande que tout manteau (inf) fait agir la porte sous la neige (R649, 2026-11-24)."),
    "column.frost_freezing_range_c": Setting("MEANDRE_GEL_PLAGE", float, 0.0, "Plage de congélation de l'eau du sol, en °C : écart de température minimal entre les deux nœuds qui encadrent le seuil de gel pour situer le front. La dérivée de la profondeur de gel est bornée par Δz / plage ; à zéro (clone) elle croît comme l'inverse de l'écart et explose sur un profil isotherme en début d'hiver (R661, 2026-11-25)."),
    "column.frozen_throttle":Setting("MEANDRE_GEL_FREIN", str, "layer1", "Frein du gel sur les flux du sol : « layer1 » (clone : tous les flux sont freinés par la part gelée de la couche 1, et le drainage de la couche 3 est divisé par deux dès que le sol gèle) ou « per_layer » (chaque flux est freiné par la part gelée de la couche qui le porte, part = (profondeur du gel − sommet de la couche) / épaisseur, bornée entre 0 et 1 ; le facteur fixe de la couche 3 disparaît) (R651, 2026-11-24)."),
    "column.deep_drainage_frost": Setting("MEANDRE_DRAINAGE_PROFOND_GEL", str, "half", "Effet du gel sur la percolation de la couche 3 sous le frein « layer1 » : « half » (clone : facteur 0,5 dès que le sol gèle sous moins de column.frozen_gate_snow_cutoff_mm de neige, d'où un saut au premier millimètre de gel) ou « layer_share » (frein de la couche 3 seule, clamp(1 − column.frozen_gate_amplitude × part gelée de la couche 3, 0, 1), part = (profondeur du gel − z1 − z2) / z3 ; continu, sans seuil de neige, le module de gel tenant déjà compte de l'isolation du manteau). Sans effet sous « per_layer » ou « ice_impedance », qui n'ont pas le facteur (SOL-7, 2026-11-26)."),
    "column.root_zone_stress": Setting("MEANDRE_STRESS_RACINAIRE", str, "layer1", "Stress hydrique de la transpiration : « layer1 » (fidèle, eau de la zone racinaire jugée sur la capacité au champ et le point de flétrissement de la couche 1) ou « layered » (eau utile de chaque couche, pondérée par sa part racinaire) ; une couche 1 organique jugeait les couches minérales presque sèches (R445, 2026-10-29)."),
    "land_cover.impervious_table": Setting("MEANDRE_TABLE_IMPERMEABLE", str, None, "Table parquet (territory, node_id, impervious) des surfaces réellement imperméables par tronçon, par exemple le bâti ESA WorldCover 2021, qui remplace la classe d'usage urbain de PHYSITEL (R455, 2026-10-30) ; absente, PHYSITEL."),
    "column.retention_implicit_gradient": Setting("MEANDRE_RETENTION_GRADIENT_IMPLICITE", bool, False, "Gradient de la teneur résiduelle de van Genuchten (vg_through) par le théorème des fonctions implicites : la dichotomie sous no_grad privait le point de flétrissement de tout gradient ; valeur inchangée, seul le gradient change (2026-11-26)."),
    "column.water_stress": Setting("MEANDRE_STRESS_HYDRIQUE", str, "available_water", "Stress hydrique de l'évapotranspiration : « available_water » (clone, loi d'Hydrotel sur l'eau utile entre point de flétrissement et capacité au champ, voir column.root_zone_stress) ou « matric » (loi continue en S de van Genuchten 1987 sur la succion de chaque couche, tirée de sa courbe de van Genuchten, transpiration répartie par la part racinaire de chaque couche fois son facteur, avec compensation de Jarvis 1989 ; exige column.retention = van_genuchten ; ignore column.root_zone_stress et le alpha d'assèchement appris) (2026-11-26)."),
    "column.water_stress_psi50_m": Setting("MEANDRE_STRESS_PSI50", float, 150.0, "Succion, en m d'eau, à laquelle le prélèvement racinaire tombe de moitié sous column.water_stress = matric ; 150 m (1,5 MPa) est la succion conventionnelle de flétrissement permanent, bas de la plage de 150 à 400 m retenue pour les couverts forestiers ; valeur par couvert à établir (2026-11-26)."),
    "column.water_stress_shape": Setting("MEANDRE_STRESS_FORME", float, 3.0, "Exposant p de la loi en S de van Genuchten (1987), 1 / (1 + (psi / psi50)^p), sous column.water_stress = matric ; 3 est la valeur de van Genuchten (1987) reprise par HYDRUS (2026-11-26)."),
    "column.water_stress_compensation": Setting("MEANDRE_STRESS_COMPENSATION", float, 0.5, "Indice critique omega_c de la compensation de Jarvis (1989) sous column.water_stress = matric, dans ]0, 1] : transpiration = demande × omega / (omega_c + (1 − omega_c) omega), forme continue de min(1, omega / omega_c) ; 1 sans compensation (2026-11-26)."),
    "column.root_uptake": Setting("MEANDRE_PRELEVEMENT_RACINAIRE", str, "layers", "Prélèvement racinaire sous le sol à tranches (column.deep_slices) : « layers » (défaut, modèle antérieur) juge le stress sur la teneur moyenne des anciennes couches 2 et 3, la couche 3 allant jusqu'au roc, et répartit l'ETR de chaque couche sur toutes les tranches qu'elle recouvre ; « root_zone » (2026-12-01, audit physique, défaut n° 4) prélève sur la couche 1 et les tranches comprises dans la profondeur racinaire de chaque classe de couvert, distribution racinaire de Jackson et al. (1996) (column.root_distribution_beta), stress de van Genuchten (1987) calculé tranche par tranche sur la succion de la loi des tranches (column.slice_retention), compensation de Jarvis (column.water_stress_compensation). L'eau sous la zone racinaire ne s'évapore que par remontée entre tranches. Exige column.deep_slices > 0 et column.water_stress = matric."),
    "column.root_distribution_beta": Setting("MEANDRE_RACINES_BETA", float, 0.966, "Coefficient beta de la distribution racinaire de Jackson et al. (1996), part cumulée des racines au-dessus de la profondeur d (cm) Y = 1 − beta^d, sous column.root_uptake = root_zone ; 0,966 est la valeur de la forêt tempérée décidue (forêt tempérée conifère 0,976, forêt boréale 0,943, cultures 0,961), 95 % des racines dans les 87 premiers cm. La distribution est tronquée à la profondeur racinaire de la classe et renormalisée."),
    "column.etr_capped_by_demand": Setting("MEANDRE_ETR_BORNEE_DEMANDE", bool, False, "Transpiration potentielle bornée par la demande moins l'évaporation du sol nu (meandre/hydrotel/et.py) : faux (clone d'Hydrotel), un sol de surface sec reporte 10 % de la demande du couvert en plus (BETA = 1,1), si bien que l'ETR totale dépasse la demande sous un couvert dense (1,045 fois à indice foliaire 5, audit du 2026-12-01) ; vrai, l'ETR d'une classe ne dépasse jamais sa demande."),
    "column.withdrawal_on_reach_area": Setting("MEANDRE_PRELEVEMENT_AIRE_TRONCON", bool, False, "Prélèvement souterrain du profil jusqu'au roc (column.bedrock_depth_table) : la hauteur prélevée est calculée sur l'aire locale du tronçon (model.py) ; faux (défaut, modèle antérieur), elle est retirée de la couche 3 comme une hauteur par unité de surface de sol, et le tronçon ne perd que le prélèvement multiplié par la fraction de sol fsa ; vrai (2026-12-01), elle est retirée divisée par fsa et la borne de l'eau disponible est multipliée par fsa : le tronçon perd exactement le prélèvement imposé tant que la couche 3 a de l'eau au-dessus de sa teneur résiduelle."),
    "column.retention": Setting("MEANDRE_RETENTION", str, "campbell", "Loi de rétention et de conductivité du sol : campbell (clone fidèle) ou van_genuchten (Mualem-van Genuchten, n = sortie vg_n du champ, theta_r et alpha tels que la courbe passe par la capacité au champ et le point de flétrissement de chaque couche) (2026-11-03)."),
    "column.vg_direct": Setting("MEANDRE_VG_DIRECT", bool, False, "Courbe de Mualem-van Genuchten paramétrée directement (2026-11-30, décision d'Essi) : sous column.retention = van_genuchten, alpha et n de la couche 1 (sorties vg_alpha_1, vg_n_1 du champ) et du sol profond, couches 2 et 3 et tranches (vg_alpha_deep, vg_n_deep), appris par tronçon ; theta_s est la porosité apprise de la couche ; theta_r vient de la classe de texture USDA du tronçon dans column.vg_texture_table, non appris. Ni capacité au champ ni point de flétrissement : exige column.water_stress = matric. Faux (défaut) : theta_r et alpha tirés de la capacité au champ et du point de flétrissement, n de la sortie vg_n."),
    "column.vg_texture_table": Setting("MEANDRE_VG_TABLE_TEXTURE", str, None, "CSV des paramètres de van Genuchten par classe de texture USDA (colonnes class, theta_r, theta_s, alpha_per_m, n), par exemple experiments/unified-profile/carsel-parrish-1988.csv (Carsel et Parrish 1988) ; {DERIVES} accepté, chemin relatif au dépôt sinon. Lu sous column.vg_direct : theta_r par tronçon, centres des priors de vg_alpha_* et vg_n_* (2026-11-30)."),
    "column.frozen_conductivity": Setting("MEANDRE_GEL_CONDUCTIVITE", str, "gate", "Effet du sol gelé sur les flux : « gate » (portes du clone : seuil de neige column.frozen_gate_snow_cutoff_mm, amplitude column.frozen_gate_amplitude, facteur 0,5 sur le drainage profond) ou « ice_impedance » (la glace des pores réduit la conductivité de chaque couche, K · 10^(−Ω F_glace), F_glace = part gelée de la couche × θ/θs ; Hansson et al. 2004, Swenson et al. 2012 ; sans seuil ni facteur) (2026-11-25)."),
    "column.ice_impedance_omega": Setting("MEANDRE_GEL_OMEGA", float, 6.0, "Facteur d'impédance Ω de la glace, sans dimension : K · 10^(−Ω F_glace) ; 6 dans CLM (Swenson et al. 2012), 7 ajusté par Hansson et al. (2004) sur des colonnes gelées."),
    "column.lateral_transmissivity": Setting("MEANDRE_TRANSMISSIVITE_LATERALE", str, "field_capacity", "Transmissivité de l'écoulement latéral de Dupuit (BASE_DUPUIT) : « field_capacity » (épaisseur saturée z (θ − θ_fc) / (θ_s − θ_fc), nulle sous la capacité au champ) ou « hydrostatic » (couche à l'équilibre hydrostatique au-dessus d'une nappe perchée, T = ∫ K dy sur la courbe de van Genuchten, sans seuil ; demande column.retention = van_genuchten) (2026-11-25)."),
    "column.bedrock_depth_table": Setting("MEANDRE_TABLE_PROFONDEUR_ROC", str, None, "Parquet (lon, lat, depth_to_bedrock_m) de la profondeur du roc par tronçon, en m (carte de Shangguan et al. 2017, experiments/bedrock-depth/build_depth_to_bedrock.py). Posé, le profil de sol descend jusqu'au roc : la couche 3 va jusqu'à la base de l'aquifère (layers_to_bedrock), sa zone saturée est la nappe et son écoulement latéral de Dupuit le débit de base ; les prélèvements souterrains sont pris dans l'eau de la couche 3. À employer sans réservoir de nappe (groundwater.water_table et groundwater.aquifer faux) et sans percolation déclarée sous la couche 3. La profondeur de la carte est multipliée par la sortie bedrock_depth_factor du champ (bornée de 0,25 à 4, centrée sur 1, moyenne rappelée vers 1). Absent, épaisseur de la couche 3 du champ (2026-11-27)."),
    "column.bedrock_depth_min_m": Setting("MEANDRE_PROFONDEUR_ROC_MIN", float, None, "Profondeur minimale du profil au-dessus du roc, en m, appliquée après le facteur appris (2026-12-01). La carte de Shangguan et al. (2017) moyennée sur un tronçon descend à 1 cm sur le roc affleurant (Côte-Nord E, tronçon 50 : médiane 0, 90e centile 5 cm ; 48 tronçons sous 0,5 m, 125 sous 1 m) ; le sol à tranches y devient singulier. Absent, aucune profondeur minimale (comportement antérieur, identique au bit)."),
    "groundwater.fractured_rock": Setting("MEANDRE_ROC_FRACTURE", bool, False, "Roc fracturé sous le profil jusqu'au roc (meandre/vertical/fractured_rock.py) : la couche 3 percole vers une couche de roc d'épaisseur rock_layer_thickness (sortie du champ, 5 à 100 m), de porosité de drainage et de conductivité de groundwater.rock_table ; la percolation garde la part 1 − S / S_max de son gradient et cesse quand le roc est plein ; le roc se vide vers la rivière par Dupuit-Forchheimer, conductivité latérale K du roc × hillslope_factor, longueur de groundwater.hillslope_length_table ; prélèvements souterrains pris dans le roc puis dans la couche 3. Stock dans S_gw. Demande column.bedrock_depth_table, groundwater.rock_table, groundwater.hillslope_length_table, groundwater.aquifer et groundwater.water_table faux, et une percolation déclarée sous la couche 3. Faux (défaut) : base fermée (2026-11-28)."),
    "column.interface_suction": Setting("MEANDRE_SUCCION_INTERFACE", str, "layer_mean", "Succion de la couche 3 dans l'échange de Darcy avec la couche 2 : « layer_mean » (succion de la teneur en eau moyenne, placée au milieu de la couche, à (z2 + z3) / 2 du milieu de la couche 2) ou « hydrostatic_top » (succion du sommet de la couche 3 à l'équilibre hydrostatique, z3 − w, w la hauteur de la nappe lue dans la table de transmissivité, à z2 / 2 du milieu de la couche 2 ; conductivité de la couche 3 prise à cette succion ; demande column.lateral_transmissivity = hydrostatic) (2026-11-28)."),
    "column.deep_slices": Setting("MEANDRE_TRANCHES_PROFONDES", int, 0, "Sol a N tranches (meandre/vertical/deep_slices.py, 2026-11-29) : 0 garde les couches 2 et 3 du clone ; N >= 2 en fait un seul sol, aux parametres de la couche 3, sur l'epaisseur Z2 + Z3, decoupe en N tranches egales qui echangent par Darcy dans un schema lineairement implicite a jacobienne exacte, chacune avec son ecoulement lateral de Dupuit-Forchheimer ; la nappe est la frontiere des tranches saturees. Base fermee."),
    "column.slice_retention": Setting("MEANDRE_TRANCHES_RETENTION", str, "gardner_kirchhoff", "Loi des tranches profondes : gardner_kirchhoff (defaut ; retention exponentielle Se = exp(-a psi) et K = K_s Se, Gardner 1958, a tire de la succion de demi-saturation de la courbe de van Genuchten) ou van_genuchten_ippisch (Mualem-van Genuchten avec succion d'entree d'air, Ippisch et al. 2006 ; banc du 2026-11-29 : avec n = 1,38 la conductivite perd 37 % pour 0,003 de desaturation, la jacobienne d'un jour d'une colonne saturee atteint 158 en norme 1 et la recession ne converge pas en N)."),
    "column.slice_air_entry_m": Setting("MEANDRE_TRANCHES_ENTREE_AIR", float, 0.02, "Succion d'entree d'air (m) de la loi van_genuchten_ippisch des tranches profondes ; 2 cm, valeur de Vogel, van Genuchten et Cislerova (2001), reprise par Ippisch et al. (2006)."),
    "column.slice_specific_storage_per_m": Setting("MEANDRE_TRANCHES_EMMAGASINEMENT", float, 1.0e-3, "Emmagasinement specifique (1/m) des tranches profondes au-dela de la saturation, forme mixte de Richards : theta = theta_s + S_s p, p la pression positive en m d'eau ; il rend la charge hydrostatique de la zone saturee continue en teneur en eau. 1e-3 /m, ordre des argiles moyennement raides et des sables laches (Freeze et Cherry 1979, tableau 2.5)."),
    "column.slices_saturation_scheme": Setting("MEANDRE_TRANCHES_SCHEMA_SATURATION", str, "linear", "Schema de pas du sol a tranches : « linear » (defaut, Euler lineairement implicite, une jacobienne prise a l'etat de debut de sous-pas ; instable a 64 sous-pas quand une tranche franchit la saturation sur un sol a alpha eleve, sable et loam sableux, banc tests/test_slices_saturation.py du 2026-11-30) ou « newton » (Euler implicite resolu par column.slices_newton_iterations iterations de Newton sans gradient, residu ecrit sur la teneur en eau, forme mixte de Celia et al. 1990 ; un itere qui franchit la saturation par le bas s'y arrete et la jacobienne y est prise du cote sous pression, Forsyth et al. 1995 ; puis un pas differentiable depuis l'itere detache, de derivee (I - dt A)^-1)."),
    "column.river_bed_depth": Setting("MEANDRE_LIT_RIVIERE", str, "none", "Profondeur du lit de la riviere sous la surface du sol, vue par l'ecoulement lateral de Dupuit (2026-12-01) : « none » (defaut, la riviere est a la base de chaque couche ou tranche, identique au bit au modele anterieur) ou « hydraulic_geometry » (d = a A^b a pleins bords, A aire drainee du troncon en km2, a et b par column.river_bed_coefficient et column.river_bed_exponent) ; seule l'eau saturee au-dessus du lit s'ecoule lateralement, la charge motrice est la hauteur de la nappe au-dessus du lit, et l'eau sous le lit reste dans le profil (base fermee)."),
    "column.river_bed_coefficient": Setting("MEANDRE_LIT_RIVIERE_A", float, 0.26, "Coefficient a (m) de la profondeur a pleins bords d = a A^b, A en km2. Defaut : division physiographique des Appalaches (Appalachian Highlands, 377 sites, R2 0,77, aires de 0,2 a 2 435 km2), Bieger et al. (2015, JAWRA 51(3), tableau 3) ; ensemble des Etats-Unis 0,30."),
    "column.river_bed_exponent": Setting("MEANDRE_LIT_RIVIERE_B", float, 0.287, "Exposant b de la profondeur a pleins bords d = a A^b. Defaut : Appalaches, Bieger et al. (2015, tableau 3) ; ensemble des Etats-Unis 0,213."),
    "column.river_bed_area_max_km2": Setting("MEANDRE_LIT_RIVIERE_AIRE_MAX", float, None, "Aire drainee (km2) au-dela de laquelle la relation de pleins bords n'est plus extrapolee : l'aire est plafonnee a cette valeur. Absent, pas de plafond. Bieger et al. (2015) couvrent 0,2 a 2 435 km2 dans les Appalaches."),
    "column.slices_newton_iterations": Setting("MEANDRE_TRANCHES_ITERATIONS_NEWTON", int, 1, "Iterations de Newton par sous-pas du sol a tranches sous column.slices_saturation_scheme = newton, avant le pas differentiable final. Une suffit au banc (sable, loam sableux, loam, argile, 32 a 256 sous-pas, memes etats a 1e-4 pres qu'avec trois) ; chacune coute environ une passe avant du pas lineaire (3000 troncons sur CPU, 64 sous-pas : 1,5 s par jour simule en lineaire, 2,7 avec une iteration, 5,2 avec trois)."),
    "column.conductivity_decay": Setting("MEANDRE_DECROISSANCE_K", bool, False, "Conductivité à saturation de la couche 3 décroissante avec la profondeur, K exp(−d / e), d la profondeur sous le sommet de la couche et e la sortie conductivity_decay_length du champ (0,1 à 100 m) : forme de Fan et al. (2013, Science 339, éq. S5). Ne s'applique qu'à la transmissivité de l'équilibre hydrostatique (column.lateral_transmissivity = hydrostatic). Faux (défaut) : conductivité uniforme (2026-11-28)."),
    "column.equilibrium_start_days": Setting("MEANDRE_EQUILIBRE_DEPART_JOURS", int, 0, "Départ à l'équilibre : un départ à froid répète les N premiers jours du forçage, état conservé d'un cycle au suivant, jusqu'à ce que l'eau du sol (trois couches, en mm) varie d'un cycle à l'autre de moins de column.equilibrium_start_tolerance_mm en moyenne sur les tronçons ; un état qui n'est pas un départ à froid (mise en régime chaude, suite d'un bloc) garde alors ses teneurs en eau au lieu d'être remis à 0,9 de la porosité. N en années entières pour que le cycle reparte le même jour de l'année. 0 (défaut) : remise à 0,9 de la porosité de tout état entrant, comportement antérieur (2026-11-28)."),
    "column.equilibrium_start_tolerance_mm": Setting("MEANDRE_EQUILIBRE_DEPART_TOLERANCE", float, 1.0, "Critère d'arrêt du départ à l'équilibre : variation moyenne sur les tronçons de l'eau du sol entre deux cycles, en mm par cycle (2026-11-28)."),
    "column.equilibrium_start_max_cycles": Setting("MEANDRE_EQUILIBRE_DEPART_CYCLES", int, 50, "Nombre maximal de cycles du départ à l'équilibre ; atteint sans convergence, la simulation part du dernier état et l'annonce (2026-11-28)."),
    "column.saturated_area_law": Setting("MEANDRE_AIRE_SATUREE_LOI", str, "surface_layer", "Loi de l'aire saturée où la pluie ruisselle : « surface_layer » (part (theta1/thetas1)^b de column.saturated_area_exponent, humidité de la couche de surface) ou « water_table » (part des cellules du tronçon où la nappe de versant affleure, a / tan(beta) ≥ L² / (2 h), h la charge de la veille, L la longueur de versant ; sans exposant ni paramètre ajouté ; demande groundwater.dupuit_boussinesq et column.saturation_index_table) (2026-11-25)."),
    "column.saturation_index_table": Setting("MEANDRE_TABLE_INDICE_SATURATION", str, None, "Parquet de la distribution de ln(a / tan beta) par tronçon (colonnes lon, lat, lam_<fraction de dépassement>), écrit par experiments/topographic-index/build_saturation_index.py depuis l'altitude de PHYSITEL ; {DERIVES} accepté ; lu par column.saturated_area_law = « water_table »."),
    "column.saturated_area_exponent_from_field": Setting("MEANDRE_VSA_CHAMP", bool, False, "L'exposant b de la part ruisselée sur aire saturée, (theta1/thetas1)^b, est pris par tronçon dans la sortie vsa_exponent du champ spatial, au lieu de la valeur uniforme column.saturated_area_exponent, qui doit rester posée ; l'optimum de b varie de 4 à 12 selon le type de bassin (R672, 2026-11-25)."),
    "column.saturated_area_exponent": Setting("MEANDRE_VSA_B", float, None, "Exposant b du ruissellement sur aire saturée, part (theta1/thetas1)^b (R386) ; absent, pas de ruissellement de saturation partiel."),
    "column.dynamic_compile": Setting("MEANDRE_COMPILE_DYNAMIQUE", bool, False, "Compilation du sol en formes dynamiques ; faux garde le mode fixe mesuré à x17,6."),
    "column.interlayer_conductivity": Setting("MEANDRE_K_ENTRE_COUCHES", str, "max", "Conductivité du flux de Darcy entre deux couches de sol : max (celle de la couche la plus conductrice, clone du C++ : une couche peu perméable ne freine jamais la descente) ou harmonic (moyenne harmonique des deux, celle de deux résistances en série : la couche la moins perméable gouverne ; exacte entre deux couches saturées, elle fait décroître le flux quand la couche du dessous s'assèche) ou geometric (racine du produit, Haverkamp et Vauclin 1979 : suit l'écoulement permanent intégré entre les deux nœuds tant que la couche du dessous reste au-dessus de 0,40 de sa porosité, R627) ou suction_path (moyenne de la conductivité des deux demi-couches en série le long du chemin de succion entre les deux nœuds, déduite de la loi de Darcy-Buckingham : 0,7 à 1,0 fois l'écoulement permanent jusqu'au point de flétrissement ; demande column.retention = van_genuchten, R629)."),
    "column.interlayer_path_points": Setting("MEANDRE_CHEMIN_SUCCION_POINTS", int, 3, "Nombre de points de Gauss-Legendre de la règle suction_path, en logarithme de la succion ; choix numérique : 3 points suffisent jusque sous le point de flétrissement (R629)."),
    "column.interlayer_path_span": Setting("MEANDRE_CHEMIN_SUCCION_PORTEE", float, 5.0, "Portée de la quadrature de la règle suction_path, en facteurs e de la succion comptés depuis le nœud le plus humide ; au-delà la conductivité est négligeable et la queue de l'intégrale est omise (R629)."),
    "column.frost_scheme": Setting("MEANDRE_GEL_SCHEMA", str, "rankinen", "Schéma du profil de température du sol : rankinen (clone du C++ : taux explicite Δt·α/(2z)², qui dépasse 1 à 5 cm et diverge au-delà de 2, et amortissement nival appliqué à la température elle-même, qui la rappelle vers 0 °C à toute profondeur) ou relaxed (taux exact 1 − exp(−Δt·α/(2z)²), amortissement nival appliqué à l'échange avec l'air : sous la neige le sol garde sa température) ou conduction (équation de la chaleur ∂T/∂t = α ∂²T/∂z² résolue sur le profil par un schéma implicite ; en surface la neige est une résistance thermique, hauteur / column.frost_snow_conductivity, en série avec le sol ; à la base, un sol profond à column.frost_deep_temperature, placé à une profondeur d'amortissement de l'onde annuelle sous le profil ; R653, 2026-11-24)."),
    "column.frost_snow_conductivity": Setting("MEANDRE_GEL_CONDUCTIVITE_NEIGE", float, 0.13, "Conductivité thermique de la neige, en W/(m·K), du schéma de gel conduction ; 0,13 est la valeur de Sturm et al. (1997) à 300 kg/m³ (0,138 − 1,01 ρ + 3,233 ρ², ρ en g/cm³). Le rapport à la conductivité du sol (frost_kt de la colonne) fixe la résistance de surface."),
    "column.frost_deep_temperature": Setting("MEANDRE_GEL_TEMPERATURE_PROFONDE", float, None, "Température du sol profond, en degrés, du schéma de gel conduction ; absente, la température de base du profil initial (frost_temp_ini de la colonne, 4 °C dans Hydrotel)."),
    "column.open_water_demand": Setting("MEANDRE_DEMANDE_EAU_LIBRE", str, "vegetation", "Demande atmosphérique appliquée à l'eau libre, aux milieux humides et aux lacs : vegetation (l'ETP multipliée par le K_c du champ et la phénologie des feuillus, comportement antérieur au 2026-11-18) ou reference (l'ETP de Penman multipliée par column.open_water_coefficient, sans K_c ni phénologie)."),
    "column.open_water_coefficient": Setting("MEANDRE_COEF_EAU_LIBRE", float, 1.05, "Coefficient de l'eau libre sur l'ETP de référence (FAO-56, eau peu profonde en climat tempéré : 1,05), lu quand column.open_water_demand vaut reference."),
    "column.wetland_evaporation_capped_by_demand": Setting("MEANDRE_MH_EVAP_PLAFONNEE", bool, False, "Plafonne l'évaporation du réservoir des milieux humides par la demande que le sol de la même surface n'a pas satisfaite, (ETP − ETR du sol)+ ; faux, elle s'ajoute à celle du sol (comportement antérieur au 2026-11-18)."),
    "column.canopy_interception": Setting("MEANDRE_CANOPY_INTERCEPTION", bool, False, "Interception de la pluie par le couvert dans un petit réservoir : faux conserve le modèle antérieur sans interception."),
    "column.canopy_forest_capacity_mm": Setting("MEANDRE_CANOPY_FOREST_CAPACITY", float, 2.0, "Capacité d'interception de la canopée forestière, en mm sur sa fraction de couverture."),
    "column.canopy_agriculture_capacity_mm": Setting("MEANDRE_CANOPY_AGRICULTURE_CAPACITY", float, 1.0, "Capacité d'interception de la canopée des cultures, en mm sur sa fraction de couverture."),
    "column.canopy_snow_interception": Setting("MEANDRE_CANOPY_NEIGE", bool, False, "Interception de la neige par le couvert forestier (2026-12-01, audit physique) : chargement de Hedstrom et Pomeroy (1998), la neige retenue rejoint le réservoir de la pluie interceptée et se sublime à la demande du couvert mouillé (Penman fois column.canopy_evaporation_coefficient) ; au-delà de la capacité de pluie elle tombe au sol en neige quand tmax dépasse 0 degré, sinon au taux column.canopy_snow_unloading_per_day. Exige column.canopy_interception. Faux : la neige passe le couvert sans perte, comme avant."),
    "column.canopy_snow_capacity_mm": Setting("MEANDRE_CANOPY_NEIGE_CAPACITE", float, 15.0, "Charge maximale de neige interceptée I_max, en mm d'eau sur la fraction forestière ; Hedstrom et Pomeroy (1998) donnent I_max = S (0,27 + 46 / densité de la neige fraîche) LAI, soit environ 15 mm pour S = 5,9 kg/m² (épinette), neige fraîche de 100 kg/m³ et LAI 3,5."),
    "column.canopy_snow_unloading_per_day": Setting("MEANDRE_CANOPY_NEIGE_DECHARGE", float, 0.1, "Part, par jour sans dégel, de la neige interceptée au-delà de la capacité de pluie qui tombe au sol ; valeur d'ordre de grandeur non mesurée ici, à établir sur les sites CanSWE forestiers."),
    "column.canopy_evaporation_coefficient": Setting("MEANDRE_CANOPY_EVAPORATION_COEFFICIENT", float, 1.0, "Coefficient de la demande de Penman appliqué à l'eau interceptée par la canopée."),
    "column.kc_bounds_by_cover": Setting("MEANDRE_KC_BORNES_COUVERT", bool, False, "Borne K_c par la composition forestière, agricole et autre du tronçon ; faux conserve la plage unique historique."),
    "column.deep_retention_pedotransfer": Setting("MEANDRE_DEEP_RETENTION_PEDOTRANSFER", bool, False, "Calcule la capacité au champ de L2 et le point de flétrissement de L2 et L3 depuis la texture par couche."),
    "column.kc_forest_bounds": Setting("MEANDRE_KC_BORNES_FORET", tuple, (0.6, 1.4), "Bornes de K_c sur une surface forestière."),
    "column.kc_agriculture_bounds": Setting("MEANDRE_KC_BORNES_AGRI", tuple, (0.3, 1.3), "Bornes de K_c sur une surface agricole."),
    "column.kc_other_bounds": Setting("MEANDRE_KC_BORNES_AUTRES", tuple, (0.3, 1.2), "Bornes de K_c sur une surface sans forêt ni culture."),
    "groundwater.dupuit_boussinesq": Setting("MEANDRE_NAPPE_BOUSSINESQ", bool, False, "Débit de base de Dupuit-Boussinesq par tronçon, q = 2 K h² / L², K la sortie K_aquifer du champ, L la longueur de versant de groundwater.hillslope_length_table ; faux, la loi uniforme k_b (h / h_ref)^n (comportement antérieur au 2026-11-19)."),
    "groundwater.hillslope_length_table": Setting("MEANDRE_NAPPE_LONGUEUR_VERSANT", str, None, "Parquet des longueurs de versant par tronçon (colonnes lon, lat, longueur_versant_grhq_m), apparié aux coordonnées des tronçons ; un tronçon absent prend la médiane."),
    "groundwater.rock_table": Setting("MEANDRE_NAPPE_TABLE_ROC", str, None, "Parquet des propriétés du roc par tronçon (colonnes lon, lat, k_rock_m_per_day, drainable_porosity), tirées de la lithologie du SIGEOM par experiments/unified-profile/build_rock_table.py ; posé, la conductivité du réservoir sous le sol est celle du roc et non K_aquifer (latéralement, multipliée par le facteur de versant du champ), et le profil de sol peut nommer k_rock ; la porosité de drainage reste groundwater.specific_yield."),
    "groundwater.extraction_capped_by_demand": Setting("MEANDRE_NAPPE_EXTRACTION_PLAFONNEE", bool, False, "Plafonne l'évaporation tirée de la nappe par la demande que le sol n'a pas satisfaite, (ETP − ETR du sol)+ ; faux, elle s'ajoute sans plafond (comportement antérieur au 2026-11-18)."),
    # -- Routage et calcul ----------------------------------------------------------------
    "routing.muskingum_k_hours": Setting("MEANDRE_KMUSK", tuple, (4.0, 48.0, 24.0), "Temps de transfert de Muskingum, en heures : borne basse, borne haute, valeur initiale."),
    "routing.scheme": Setting("MEANDRE_ROUTAGE_SCHEMA", str, "muskingum", "Schéma du routage en rivière : muskingum (réservoir à K et x appris, sans géométrie, celui des modèles antérieurs au 2026-11-18) ou travel_time (réservoir linéaire par tronçon dont le retard moyen vaut longueur du tronçon / célérité, célérité apprise autour de routing.celerity_m_per_s)."),
    "routing.celerity_m_per_s": Setting("MEANDRE_ROUTAGE_CELERITE", float, 1.0, "Célérité de l'onde au départ de l'apprentissage, en m/s (schéma travel_time) ; le champ la module d'un facteur exp(±1,5)."),
    "routing.substeps": Setting("ETL_ROUTAGE_SOUSPAS", int, 2, "Sous-pas du routage par jour."),
    "routing.lake_evaporation": Setting("MEANDRE_EVAP_LACS", bool, True, "Évaporation des lacs routés par temps sec."),
    "compute.operator_block": Setting("MEANDRE_OPERATOR_BLOCK", int, None, "Taille maximale d'un bloc de l'opérateur de routage ; absent, un bloc par étage. Résultat identique, mémoire bornée."),
    "compute.gradient_segments": Setting("MEANDRE_SEGMENT_GRADIENT", int, 0, "Longueur, en jours, des segments recalculés à la rétropropagation ; 0, pas de recalcul. Gradient identique, mémoire bornée."),
    # -- Tête de quantiles ----------------------------------------------------------------
    "quantile.enabled": Setting("ETL_QUANTILE", bool, False, "Tête de quantiles (phase probabiliste, épine dorsale gelée)."),
    "quantile.log_step": Setting("MEANDRE_QUANTILE_LOG_STEP", float, 0.05, "Largeur de chaque niveau de quantile, dans le logarithme du débit."),
    "quantile.log_bound": Setting("MEANDRE_QUANTILE_LOG_BOUND", float, 4.0, "Un quantile extrême reste entre e^-b et e^b fois la médiane."),
    "quantile.temporal": Setting("MEANDRE_QUANTILE_TEMPORAL", bool, False, "La largeur de l'enveloppe lit aussi la montée et la baisse du débit simulé d'un jour à l'autre (R551)."),
    # -- Diagnostics de sortie --------------------------------------------------------------
    "diagnostics.cpu": Setting("MEANDRE_DIAG_CPU", bool, False, "Diagnostics journaliers gardés sur le processeur plutôt que sur la carte graphique."),
    "diagnostics.half_precision": Setting("MEANDRE_DIAG_F16", bool, False, "Diagnostics non dérivés gardés en demi-précision sur le processeur."),
    "diagnostics.kept": Setting("MEANDRE_DIAG_KEEP", str, None, "Diagnostics journaliers collectés pendant la simulation, séparés par des virgules (noms internes de la colonne : etr, recharge, q_baseflow...) ; absent, tous. Les autres valent None, ce qui fait tenir une passe provinciale avec diagnostics en mémoire."),
    "diagnostics.retained": Setting("MEANDRE_DIAG_DERIVES", str, None, "Diagnostics gardés avec leur graphe, séparés par des virgules ; absent, tous ceux qu'un terme peut dériver."),
    # -- Données -----------------------------------------------------------------------------
    "data.on_fingerprint_mismatch": Setting("MEANDRE_EMPREINTES", str, "error", "Au chargement d'un point de reprise, un fichier d'entree dont l'empreinte differe de celle de l'entrainement : error arrete l'execution, warn avertit seulement (evaluation croisee voulue) (2026-11-09)."),
    "data.withdrawals_table": Setting("MEANDRE_WITHDRAWALS_TABLE", str, "withdrawals", "Table des prélèvements lue dans la base de chaque territoire."),
    "data.territorial_extra": Setting("MEANDRE_TERRITORIAL_EXTRA", str, "", "Tables territoriales supplémentaires ajoutées aux attributs du champ, séparées par des virgules."),
    # -- Entraîneur ---------------------------------------------------------------------------
    "trainer.lr_mult_heads": Setting("MEANDRE_LR_MULT_TETES", float, None, "Multiplicateur commun du taux des têtes du champ et des lacs ; absent, 10 pour la sortie du champ et lake_lr_mult pour les lacs."),
    "trainer.lr_mult_soil": Setting("MEANDRE_LR_MULT_SOL", float, 50.0, "Multiplicateur du taux du profil de sol appris."),
    "trainer.lr_mult_routing": Setting("MEANDRE_LR_MULT_ROUTAGE", float, 100.0, "Multiplicateur du taux de la tête du temps de transfert."),
    "trainer.lr_mult_lakes": Setting("MEANDRE_LR_MULT_LACS", float, 50.0, "Multiplicateur du taux des scalaires des lacs hors réseau."),
    "trainer.save_every_epoch": Setting("MEANDRE_SAUVER_EPOQUES", bool, False, "Un point de reprise par époque, pour évaluer toute la trajectoire."),
    "trainer.abandon": Setting("MEANDRE_ABANDON", str, None, "Arrêt époque:seuil si la métrique de sélection reste sous le seuil après cette époque."),
    "trainer.step_per_block": Setting("MEANDRE_PAS_PAR_BLOC", bool, False, "Un pas d'optimisation par bloc ; faux, un pas par époque (R78, R288)."),
    "trainer.held_out_stations": Setting("MEANDRE_STATIONS_RETIREES", str, None, "Stations retirées de l'entraînement et de la validation, évaluées seules sur la période d'évaluation : fichier d'un identifiant par ligne (territoire:station) ou liste séparée par des virgules ; remplace le découpage modulo de ETL_FOLD pour retirer exactement les stations d'un autre modèle (2026-11-25)."),
    "trainer.selection_years": Setting("MEANDRE_ANNEES_SELECTION", str, "", "Années de la période d'entraînement, séparées par des virgules, dont les débits entrent aussi dans la perte de sélection de chaque époque, simulées sans gradient avec les poids de fin d'époque (2026-11-25) ; vide, la validation seule."),
    "trainer.block_norm_skip_ratio": Setting("MEANDRE_SAUT_BLOCS_ABERRANTS", float, 0.0, "Garde des blocs aberrants : un bloc dont la norme du gradient avant coupure depasse ce multiple de la mediane des blocs deja vus (de l'entrainement en cours) ne fait pas de pas. 0, garde eteinte. Au Saint-Laurent sud-ouest, les blocs ordinaires restent sous 13 fois la mediane et les blocs aberrants, chacun venu d'un seul troncon en hiver, vont de 119 a 1625 fois (R690, 2026-11-29)."),
    "trainer.equilibrium_gradient": Setting("MEANDRE_GRADIENT_EQUILIBRE", bool, False, "Gradient de l'état d'équilibre (meandre/training/equilibrium_gradient.py, 2026-11-30, R690) : la sensibilité de l'état d'entrée de chaque bloc qui part à la date du cycle de mise à l'équilibre est approchée par celle de l'équilibre périodique, dS*/dp = (I − A)⁻¹ B par le théorème des fonctions implicites, A et B jacobiennes par tronçon du cycle, calculées une fois par époque ; chaque bloc ajoute à son gradient la part qui passe par son état d'entrée, avant son pas. Demande column.equilibrium_start_days. Faux (défaut) : état détaché entre blocs, entraînement inchangé au bit."),
    "trainer.equilibrium_gradient_states": Setting("MEANDRE_GRADIENT_EQUILIBRE_ETATS", str, "theta1,theta2,theta3,S_gw", "États de HydroState dont la sensibilité passe par l'équilibre, séparés par des virgules ; un état que le cycle ne modifie pas est écarté de lui-même. Les autres états (neige, gel, lacs, routage) restent détachés : leur mémoire ne dépasse pas l'année."),
    "trainer.equilibrium_gradient_iterations": Setting("MEANDRE_GRADIENT_EQUILIBRE_ITERATIONS", int, 200, "Nombre maximal de termes de la série de Neumann λ = Σ (Aᵀ)^j g par tronçon ; tronquée, elle donne la sensibilité d'un état parti autant de cycles plus tôt d'un départ indépendant des paramètres."),
    "trainer.equilibrium_gradient_tolerance": Setting("MEANDRE_GRADIENT_EQUILIBRE_TOLERANCE", float, 1e-4, "Arrêt de la série de Neumann : terme ajouté rapporté à λ, sur tous les tronçons."),
    "trainer.propagated_state_gradient": Setting("MEANDRE_GRADIENT_PROPAGE", bool, False, "Sensibilité de l'état du sol propagée d'un bloc au suivant (meandre/training/propagated_gradient.py, 2026-12-01, R694) : J_{k+1} = A_k J_k + B_k par tronçon, A_k et B_k jacobiennes de l'état de fin du bloc k par rapport à son état d'entrée et aux sorties du champ, une rétropropagation par état ; chaque bloc ajoute J_kᵀ g_k à son gradient avant son pas, g_k gradient de sa perte par rapport à son état d'entrée. Le bloc n'est pas tronqué à l'intérieur (tbptt_steps ignoré). Exclut trainer.equilibrium_gradient. Faux (défaut) : état détaché entre blocs, entraînement inchangé au bit."),
    "trainer.propagated_state_gradient_states": Setting("MEANDRE_GRADIENT_PROPAGE_ETATS", str, "theta1,theta2,theta3,S_gw", "États de HydroState dont la sensibilité est propagée, séparés par des virgules ; un état que le bloc ne modifie pas reçoit A et B nuls. « slices » désigne les teneurs des tranches du sol profond (column.deep_slices), état interne de la colonne hors de HydroState, une colonne de la sensibilité par tranche (R695) ; sous le sol à tranches, sans lui, la sensibilité du sol profond n'est portée que par les moyennes theta2 et theta3. Neige, gel, milieux humides, lacs et routage restent détachés."),
    "trainer.propagated_state_gradient_start": Setting("MEANDRE_GRADIENT_PROPAGE_DEPART", str, "equilibrium", "Sensibilité J_0 de l'état d'entrée du premier bloc : « equilibrium », celle de l'équilibre périodique du départ, (I − A)⁻¹ B sur le cycle de la mise à l'équilibre (série de Neumann bornée par trainer.equilibrium_gradient_iterations et trainer.equilibrium_gradient_tolerance ; demande column.equilibrium_start_days) ; « zero », état de départ tenu pour indépendant des paramètres."),
    "trainer.selection_years_in_gradient": Setting("MEANDRE_ANNEES_SELECTION_GRADIENT", bool, False, "Vrai : les années de sélection restent aussi dans la perte d'entraînement. Faux (défaut) : leurs débits observés en sont retirés et ne servent qu'à la sélection ; les garder dans le gradient ferait mesurer à la sélection l'ajustement aux données vues (2026-11-25)."),
    "trainer.history_priming":Setting("MEANDRE_HISTORIQUE_AMORCE", bool, False, "Passe sans gradient en début d'époque pour que chaque bloc voie le KGE de toute la période."),
    # -- Sondes de diagnostic -------------------------------------------------------------
    "probe.terms": Setting("MEANDRE_SONDE_TERMES", str, "", "Champs dont la sonde mesure le gradient de chaque terme, séparés par des virgules."),
    "probe.terms_only": Setting("MEANDRE_SONDE_TERMES_SEULS", str, "", "Termes retenus par la sonde, séparés par des virgules ; vide, tous."),
    "probe.terms_output": Setting("MEANDRE_SONDE_TERMES_SORTIE", str, "sonde_termes.npz", "Fichier de sortie de la sonde par terme."),
    "probe.block_vs_series_gradient": Setting("MEANDRE_SONDE_BLOC_SERIE", str, "", "Sonde du gradient par blocs contre le gradient de la série entière (meandre/probes/block_vs_series.py) : fichier npz ; vide, sonde éteinte. À poids figés, dérivée de la perte par rapport à un multiplicateur de chaque sortie du champ spatial, (A) somme des gradients de bloc de l'époque calculés comme par l'entraîneur, (B) un seul bloc couvrant la période d'entraînement, état non détaché ; le pilote s'arrête ensuite (2026-11-30)."),
    "probe.block_vs_series_by_term": Setting("MEANDRE_SONDE_BLOC_SERIE_TERMES", bool, True, "La sonde du gradient par blocs décompose la dérivée par terme de la perte, une rétropropagation par terme ; faux, le total seul, une rétropropagation par bloc."),
    "probe.block_vs_series_epoch": Setting("MEANDRE_SONDE_BLOC_SERIE_EPOQUE", int, 0, "Numéro d'époque dont la sonde du gradient par blocs reprend le découpage : le décalage aléatoire des frontières des blocs est tiré par époque."),
    "probe.conflict": Setting("MEANDRE_SONDE_CONFLIT", str, "", "Fichier de sortie de la sonde de conflit des gradients ; vide, sonde éteinte."),
    "probe.conflict_blocks": Setting("MEANDRE_SONDE_CONFLIT_BLOCS", int, 4, "Nombre de blocs mesurés par la sonde de conflit avant l'arrêt."),
    "probe.segment": Setting("MEANDRE_SONDE_SEGMENT", bool, False, "Sonde du recalcul par segments : gradient et mémoire du deuxième bloc."),
    "probe.melt_energy": Setting("MEANDRE_SONDE_FONTE", str, "", "Sonde de l'énergie de fonte (meandre/vertical/learned_melt.py) : fichier npz où cumuler le gradient de la perte par rapport à une énergie de fonte supplémentaire nulle, par classe de mois, de température moyenne et de rayonnement net ; vide, sonde éteinte (2026-11-24)."),
    "probe.melt_energy_node_day": Setting("MEANDRE_SONDE_FONTE_JOUR_TRONCON", bool, False, "La sonde de l'énergie de fonte porte aussi une énergie par jour de l'année et par tronçon ; le fichier garde les cent cases au plus fort gradient et les totaux par tronçon et par jour, pour situer un gradient isolé (R663, 2026-11-25)."),
    "probe.gradient_trace": Setting("MEANDRE_SONDE_TRACE", str, "", "Trace du gradient le long de la colonne d'un tronçon, « indice:fichier.npz » : gradient de la perte par rapport à chaque grandeur intermédiaire, cumulé par jour de l'année, et valeurs jour par jour de la première passe (R663, 2026-11-25)."),
    "probe.snow_calendar": Setting("MEANDRE_SONDE_CALENDRIER_NEIGE", str, None, "Sonde du calendrier de fonte : fichier TOML (grille de multiplicateurs du facteur de fonte et de décalages du seuil, hivers du calage et de la vérification, sortie) ; le pilote fait tourner le module de neige seul, juge le calendrier de chaque variante contre la grille NEISIM par tronçon, puis s'arrête (R635)."),
    # -- Phénologie : la section [phenology] est lue par le pilote, qui transmet ses valeurs
    # au modèle ; ces réglages ne servent qu'en son absence (voir PILOT_SECTIONS). ------------
    "phenology.params": Setting("MEANDRE_PHENOLOGIE_PARAMS", str, None, "Paramètres gelés du mode photo, « emergence,seuil,largeur1,largeur2 »."),
    "debug.simulate_end": Setting("MEANDRE_FIN_SIMULATION", str, None, "Coupe la fenêtre simulée à cette date (AAAA-MM-JJ), depuis le début du forçage : contrôles d'identité et essais de fumée en quelques minutes au lieu de 25 ans ; jamais dans un modèle livré (2026-10-26)."),
    "spatial.imposed_fields": Setting("MEANDRE_CHAMPS_IMPOSES", str, None, "Table parquet (region, troncon, puis une colonne par sortie du champ : C_f, T_melt...) de valeurs imposées par tronçon à la place de la sortie du champ ; une valeur absente laisse la sortie du champ. Sert aux grandeurs que le débit n'identifie pas et qui se calent sur une observation indépendante, comme la carte de fonte calée sur le calendrier de NEISIM (R634) ; absent, rien n'est imposé."),
    "spatial.priors": Setting("MEANDRE_PRIORS", bool, False, "Priors par tronçon sur le sol (porosités, capacité au champ, point de flétrissement, conductivités, épaisseurs) tirés de la texture et des dépôts du domaine ; le champ apprend un écart pénalisé ([training] w_deviation_prior). Les valeurs du modèle chargé sont conservées à l'adoption (2026-10-26)."),
    "priors.keys": Setting("MEANDRE_PRIOR_CLES", str, None, "Sorties placées sous prior, séparées par des virgules (par exemple « porosity_3,theta_fc_frac_3 ») ; absent, toutes celles du catalogue. Sous prior une sortie n'a plus de sigmoïde, donc plus de saturation : avec une pénalité nulle, c'est la façon de libérer une sortie collée à sa borne sans changer sa valeur de départ (2026-10-27)."),
    "stations.area_ratio": Setting("MEANDRE_RAPPORT_AIRES", bool, False, "Rapporte le débit observé de chaque station à l'aire du tronçon qui la porte (observé × aire du tronçon / aire de la station), à débit spécifique uniforme ; sans ce réglage, la station est comparée telle quelle au tronçon (2026-10-28, R429)."),
    "stations.exclude_reconstructed": Setting("MEANDRE_SANS_RECONSTITUES", bool, False, "Retire de la perte et de l'évaluation les débits que l'organisme a reconstitués (indicateur `reconstructed` de la base, remarque R), surtout sous la glace : interpolations entre jaugeages, pas des mesures (R385, décision d'Essi du 2026-10-28)."),
    "stations.attachment_table": Setting("MEANDRE_TABLE_RATTACHEMENT", str, None, "Table de rattachement station-tronçon écrite par `meandre/adapters/physitel/builders/audit_stations.py` (colonnes `territory`, `station`, `reach_id`, `status`), {DERIVES} accepté ; les stations `outside_territory` sont exclues, les `changed` prennent le tronçon `reach_id` (2026-10-28)."),
    "stations.excluded": Setting("MEANDRE_STATIONS_EXCLUES", str, None, "Stations retirées de la comparaison et de l'entraînement, séparées par des virgules, par exemple une station hors du réseau modélisé (062002, R429)."),
    "priors.k_sat_3_center": Setting("MEANDRE_PRIOR_KSAT3_CENTRE", str, None, "Centre du prior de la conductivité de la couche 3 : « substratum » prend la conductivité par tronçon de [soil.ceiling_from_drainage] (classe de drainage) au lieu de la pédotransfert de texture ; absent, la texture (2026-10-27)."),
    "priors.k_sub_center": Setting("MEANDRE_PRIOR_KSUB_CENTRE", str, None, "Centre du prior du plafond de percolation (sortie k_sub du champ) : « drainage » prend le plafond par tronçon de [soil.ceiling_from_drainage], et son default_mm_per_day hors classe ; « materials » celui de [soil.ceiling_from_materials], conductivité du matériau sous le sol ; le plafond devient appris par tronçon autour de la règle au lieu d'être imposé (2026-11-16)."),
    "priors.sigma_vg_alpha": Setting("MEANDRE_PRIOR_SIGMA_VG_ALPHA", float, 0.5, "Écart-type en logarithme naturel du prior de alpha de van Genuchten (vg_alpha_1, vg_alpha_deep) autour de la valeur de la classe de texture ; 0,5, ordre du coefficient de variation de alpha à l'intérieur d'une classe chez Carsel et Parrish (1988, tableau 3 : 0,2 à 1,5, 0,6 pour le loam) (2026-11-30)."),
    "priors.sigma_vg_n": Setting("MEANDRE_PRIOR_SIGMA_VG_N", float, 0.08, "Écart-type en logarithme naturel du prior de n de van Genuchten (vg_n_1, vg_n_deep) autour de la valeur de la classe de texture ; 0,08, ordre du coefficient de variation de n à l'intérieur d'une classe chez Carsel et Parrish (1988, tableau 3 : 0,05 à 0,11) (2026-11-30)."),
    "priors.sigma_k_sub": Setting("MEANDRE_PRIOR_SIGMA_KSUB", float, 0.693, "Écart-type en logarithme du prior du plafond de percolation : ln 2 ; non mesuré."),
    "priors.start_at_center": Setting("MEANDRE_PRIOR_DEPART_CENTRE", str, None, "Sorties sous prior qui DÉMARRENT au centre du prior à l'adoption, séparées par des virgules (par exemple « K_sat_3 ») ; les autres conservent la valeur du modèle chargé. Sert quand le centre est une grandeur physique que le modèle chargé n'a jamais vue (2026-10-27)."),
    "priors.level_keys": Setting("MEANDRE_PRIOR_CLES_NIVEAU", str, None, "Sorties sous prior jugées en mode niveau quel que soit priors.mode, séparées par des virgules : leur niveau est tenu par la carte, pas seulement leurs contrastes (2026-10-27)."),
    "priors.mode": Setting("MEANDRE_PRIOR_MODE", str, "anomaly", "Comparaison du champ à ses priors : level (niveau de la carte), anomaly (contrastes entre tronçons, niveau libre, comme MOD16), shape (motif seul, niveau et amplitude libres, comme GRACE). La dispersion mesurée contre l'IRDA est une dispersion centrée : elle correspond au mode anomaly (2026-10-26)."),
    "priors.sigma_k_sat": Setting("MEANDRE_PRIOR_SIGMA_KSAT", float, 1.609, "Écart-type, en logarithme naturel, du prior de conductivité : ln 5. Mesuré le 2026-10-26 contre la perméabilité des levés IRDA par tronçon : dispersion d'un facteur 2 au sud (Saint-Laurent sud-ouest, Montérégie, Outaouais), 2,8 à 5 au nord ; on retient le pire."),
    "priors.sigma_porosity": Setting("MEANDRE_PRIOR_SIGMA_POROSITE", float, 0.20, "Écart-type en logarithme du prior de porosité (pédotransfert de Saxton et Rawls) ; non mesuré contre une donnée indépendante."),
    "priors.sigma_theta_fc_frac": Setting("MEANDRE_PRIOR_SIGMA_CC", float, 0.20, "Écart-type en logarithme du prior de capacité au champ, en fraction de la porosité ; non mesuré."),
    "priors.sigma_theta_wp_frac": Setting("MEANDRE_PRIOR_SIGMA_PF", float, 0.30, "Écart-type en logarithme du prior de point de flétrissement, en fraction de la capacité au champ ; non mesuré."),
    "priors.sigma_z2": Setting("MEANDRE_PRIOR_SIGMA_Z2", float, 0.693, "Écart-type en logarithme du prior d'épaisseur de la couche 2 : ln 2 ; non mesuré."),
    "priors.sigma_z3": Setting("MEANDRE_PRIOR_SIGMA_Z3", float, 0.916, "Écart-type en logarithme du prior d'épaisseur de la couche 3 (épaisseur des dépôts SIGEOM) : ln 2,5 ; non mesuré."),
    "phenology.classes": Setting("MEANDRE_PHENOLOGIE_CLASSES", str, None, "Classes d'occupation modulées, séparées par des virgules ; absent, toutes."),
    "phenology.crop_params": Setting("MEANDRE_PHENOLOGIE_CULTURES", tuple, None, "Forme saisonnière propre aux grandes cultures, « levée (degrés-jours), seuil de longueur du jour (h), largeur de la levée, largeur de la sénescence », non apprise ; même dormance et même plateau que la forme principale. Absent, les cultures suivent la forme principale (2026-11-10)."),
    "phenology.crop_classes": Setting("MEANDRE_PHENOLOGIE_CLASSES_CULTURES", str, "agri", "Classes d'occupation qui suivent la forme des grandes cultures (phenology.crop_params), séparées par des virgules."),
    # -- Pilote régional : réglages lus sous forme de texte, comme dans l'environnement --------
    "snow.wet_bulb_threshold": Setting("ETL_SEUIL_TWB", str, None, "Seuil de partage pluie-neige au thermomètre mouillé, en degrés (Stull 2011) ; absent, seuil sur la température de l'air."),
    "snow.seasonal_melt_amplitude": Setting("ETL_MELT_SAISON", str, None, "Amplitude de la modulation saisonnière du facteur de fonte, s(j) = 1 + a sin(2π(j−81)/365) ; absent ou 0, clone fidèle."),
    "groundwater.aquifer": Setting("ETL_AQUIFER", str, None, "Voie souterraine active (aquifère restituant ou nappe libre)."),
    "groundwater.free_recession": Setting("ETL_KREC_LIBRE", str, None, "Constante de récession apprise par le champ, moyenne ancrée au prior."),
    "groundwater.water_table": Setting("ETL_NAPPE_LIBRE", str, None, "Nappe libre dont la profondeur est l'état, à la place du réservoir restituant."),
    "groundwater.exponent": Setting("ETL_NAPPE_EXP", str, None, "Exposant de vidange de la nappe, ou « mesure » pour l'ancrer sur les récessions observées ; absent, 2."),
    "groundwater.specific_yield": Setting("ETL_NAPPE_SY", str, None, "Porosité de drainage de la nappe ; absent, 0,05."),
    "groundwater.conductance": Setting("ETL_NAPPE_KB", str, None, "Conductance de vidange de la nappe ; absent, 2e-3."),
    "groundwater.river_depth_m": Setting("ETL_NAPPE_ZRIV", str, None, "Profondeur du lit de la rivière sous la surface, en mètres ; absent, 8."),
    "groundwater.reference_head_m": Setting("ETL_NAPPE_HREF", str, None, "Charge de référence de la nappe, en mètres ; absent, 4."),
    "groundwater.extinction_depth_m": Setting("ETL_NAPPE_ZEXT", str, None, "Profondeur d'extinction de l'extraction par les racines, en mètres ; absent, 9."),
    "groundwater.extraction_fraction": Setting("ETL_NAPPE_EFRAC", str, None, "Part de l'évapotranspiration prise dans la zone saturée ; absent, 0,35."),
    "spatial.no_latent_codes": Setting("ETL_NO_LATENT", str, None, "Codes latents par tronçon coupés (non transférables)."),
    "spatial.global_normalization": Setting("JOINT_GLOBAL_NORM", str, None, "Attributs du territoire normalisés sur toute la province."),
    "evaporation.open_water": Setting("ETL_EVAP_EAU_LIBRE", str, None, "Évaporation de l'eau libre par temps sec (R285, R286)."),
    "evaporation.open_water_reservoir": Setting("MEANDRE_RESERVOIR_EAU_LIBRE", str, None, "Réservoir de la pluie tombée sur l'eau libre hors lacs routés, « T,beta,h_ref » (séjour en jours à la hauteur h_ref en m, exposant de vidange) ; l'évaporation reste prise sur le débit latéral (R285). Exige evaporation.open_water. Absent, la pluie sur l'eau libre rejoint la rivière le jour même (2026-11-03)."),
    "withdrawals.disabled": Setting("ETL_SANS_PRELEV", bool, False, "Simulation sans prélèvements ni rejets (débits naturalisés)."),
    "lakes.enabled": Setting("MEANDRE_LACS_HORS_RESEAU", bool, False, "Lacs hors réseau (HydroModel.set_distributed_lakes) : une part de la production locale traverse un réservoir de la surface d'eau libre hors lacs routés, vidé par q = f k h^beta ; le ruissellement des processus déclarés les contourne (lakes.spill_bypass). Exige evaporation.open_water (2026-11-04)."),
    "lakes.share_table": Setting("MEANDRE_LACS_PART_TABLE", str, None, "Parquet de la part mesurée de l'écoulement local qui traverse un plan d'eau hors réseau, par tronçon (colonnes lon, lat, lake_drained_fraction), écrit par experiments/topographic-index/build_lake_drained_fraction.py (chemins d'écoulement D8 sur l'altitude de PHYSITEL jusqu'à la première eau libre hors réseau ou au réseau) ; {DERIVES} accepté ; remplace 1 − exp(−c f) et son coefficient lakes.share_coefficient ; absent, la formule (2026-11-25)."),
    "lakes.share_coefficient": Setting("MEANDRE_LACS_PART", float, 6.7, "Coefficient c de la part de la production locale qui traverse les lacs hors réseau, 1 − exp(−c × fraction d'eau libre hors lacs routés), sans dimension."),
    "lakes.residence_from_volume": Setting("MEANDRE_LACS_DIFFUS_VOLUME", bool, False, "Séjour des lacs hors réseau déduit par tronçon du volume des lacs et de l'eau qui les traverse, T = D f / (rd R), D = lakes.mobilizable_depth_mm ; faux, séjour uniforme lakes.residence_days (2026-11-05)."),
    "lakes.mobilizable_depth_mm": Setting("MEANDRE_LACS_HAUTEUR_MOBILISABLE", float, 171.0, "Hauteur d'eau mobilisable D des lacs hors réseau, en mm, lue quand lakes.residence_from_volume est vrai."),
    "lakes.residence_days": Setting("MEANDRE_LACS_SEJOUR", float, 30.0, "Temps de séjour uniforme des lacs hors réseau à la hauteur de référence, en jours, lu quand lakes.residence_from_volume est faux."),
    "lakes.outflow_exponent": Setting("MEANDRE_LACS_EXPOSANT", float, 1.0, "Exposant beta de la loi de vidange des lacs hors réseau, q = f k h^beta, sans dimension."),
    "lakes.reference_height_m": Setting("MEANDRE_LACS_HAUTEUR_REF", float, 0.5, "Hauteur au-dessus du seuil à laquelle le temps de séjour est défini, k = 1 / (T h_ref^(beta − 1)), en mètres."),
    "lakes.share_bounds": Setting("MEANDRE_LACS_PART_BORNES", tuple, (0.5, 50.0), "Bornes douces (sigmoïde en logarithme) du coefficient lakes.share_coefficient, min et max."),
    "lakes.mobilizable_depth_bounds_mm": Setting("MEANDRE_LACS_HAUTEUR_BORNES", tuple, (20.0, 2000.0), "Bornes douces de la hauteur mobilisable lakes.mobilizable_depth_mm, en mm."),
    "lakes.residence_bounds_days": Setting("MEANDRE_LACS_SEJOUR_BORNES", tuple, (2.0, 120.0), "Bornes douces du séjour uniforme lakes.residence_days, en jours."),
    "lakes.learn": Setting("MEANDRE_LACS_APPRIS", list, (), "Paramètres appris des lacs hors réseau, parmi share_coefficient et celui du séjour en vigueur (mobilizable_depth_mm ou residence_days) ; vide, aucun. Points de reprise : lakes_learn_c et lakes_learn_T."),
    "lakes.spill_bypass": Setting("MEANDRE_LACS_DIFFUS_CONTOURNES", bool, True, "Le ruissellement des processus déclarés (débordement commandé par la nappe) contourne les lacs hors réseau ; faux, il les traverse comme le reste de la production (2026-11-05)."),
    "lakes.runoff_ratio": Setting("MEANDRE_LACS_DIFFUS_COEF", float, 0.5, "Coefficient d'écoulement qui convertit la précipitation moyenne du tronçon en écoulement moyen R, pour le séjour déduit du volume des lacs."),
    "evaporation.mod16_snow_scale_mm": Setting("ETL_ET_NEIGE_MM", str, None, "Échelle, en mm, de la pondération du terme MOD16 hors neige, w = exp(−SWE/échelle) ; absent, poids 1."),
    "forcing.synthetic": Setting("MEANDRE_FORCAGE_FICTIF", str, None, "Banc fictif : fichier CSV d'une météo fabriquée (colonnes P, Tmin, Tmax, Rn, u2, ea, une ligne par jour depuis le début du forçage), appliquée telle quelle à tous les tronçons à la place du forçage ; à combiner avec debug.simulate_end. Jamais dans un modèle livré (2026-11-03)."),
    "bench.twin_truth": Setting("MEANDRE_JUMEAU_VERITE", str, None, "Banc jumeau : « graine,écart-type » d'un motif spatial connu posé sur les lignes de sortie du champ nommées par bench.twin_outputs ; jamais dans un modèle livré (2026-11-16)."),
    "bench.twin_outputs": Setting("MEANDRE_JUMEAU_SORTIES", str, "k_vert_3,k_lat_3,c_conn_3", "Banc jumeau : sorties du champ qui portent la vérité, séparées par des virgules."),
    "observations.synthetic_q": Setting("MEANDRE_DEBITS_FABRIQUES", str, None, "Banc jumeau : fichier --dump-q couvrant toute la période dont les débits simulés remplacent les observés, aux seuls jours observés ; jamais dans un modèle livré (2026-11-16)."),
    "trainer.learn_only_parameters": Setting("MEANDRE_APPRENDRE_PARAMETRES", str, None, "Seuls les paramètres dont le nom contient l'un de ces motifs (séparés par des virgules) sont appris ; tout le reste du modèle est figé. Sert à juger une pièce apprise sans que l'affinage déplace le reste du modèle (2026-11-24)."),
    "trainer.learn_only_outputs": Setting("MEANDRE_APPRENDRE_SEULEMENT", str, None, "Banc jumeau : sorties du champ seules apprises, séparées par des virgules ; tout le reste du modèle est figé (2026-11-16)."),
    "bench.variants": Setting("MEANDRE_BANC_VARIANTES", str, None, "Banc fictif en un seul processus : fichier TOML des variantes (multiplicateurs du champ, réglages) ; le pilote simule chacune avec son témoin sans orages, puis s'arrête (meandre/probes/synthetic_bench.py)."),
    "bench.real_variants": Setting("MEANDRE_BANC_REEL", str, None, "Banc sur débits réels : fichier TOML des variantes (multiplicateurs, réglages, lacs hors réseau, paramètres des processus déclarés) ; le pilote charge le domaine une fois, simule chaque variante sur le forçage réel, écrit les débits aux stations de la période d'évaluation (q-<nom>.npz), puis s'arrête (2026-11-04)."),
    "bench.output": Setting("MEANDRE_BANC_SORTIE", str, ".", "Dossier des grandeurs par tronçon du banc fictif, un parquet par variante."),
    "groundwater.transmissivity_feedback_mm_per_day": Setting("MEANDRE_NAPPE_TRANSMISSIVITE", float, 0.0, "Retroaction de transmissivite de la nappe libre : ecoulement lateral q0 exp(-z / m) quand la surface libre affleure, en mm/j a z = 0 ; 0 l'eteint (2026-11-09)."),
    "groundwater.transmissivity_decay_m": Setting("MEANDRE_NAPPE_TRANSMISSIVITE_M", float, 0.5, "Profondeur m de decroissance de la retroaction de transmissivite, en metres."),
    "groundwater.connectivity_head_m": Setting("MEANDRE_NAPPE_CONNECTIVITE", float, 0.0, "Connectivite versant-riviere : l'ecoulement hypodermique n'atteint la riviere que sur la part min(1, h / h_c) du versant, h la charge de la nappe au-dessus du lit ; le reste recharge la nappe. h_c en metres ; 0 l'eteint (2026-11-09)."),
    "groundwater.exchange_mm_per_day": Setting("MEANDRE_NAPPE_ECHANGE", float, 0.0, "Echange souterrain de la nappe libre, en mm/j : positif, perte vers un aquifere profond ou un bassin voisin ; negatif, gain ; 0 l'eteint (2026-11-09)."),
    "period.train_start": Setting("MEANDRE_DEBUT_ENTRAINEMENT", str, "2001-01-01", "Début de la période d'entraînement ; les jours depuis le début du forçage (2000-01-01) servent de mise en régime, simulés sans perte. Jusqu'au 2026-11-06, l'entraînement commençait au 2000-01-01, sans mise en régime."),
    "period.train_end": Setting("MEANDRE_FIN_ENTRAINEMENT", str, "2018-12-31", "Fin de la période d'entraînement ; JOINT_SPLIT la surcharge."),
    "period.val_start": Setting("MEANDRE_DEBUT_VALIDATION", str, "2019-01-01", "Début de la validation, qui choisit le point de reprise."),
    "period.val_end": Setting("MEANDRE_FIN_VALIDATION", str, "2021-12-31", "Fin de la validation."),
    "period.eval_start": Setting("MEANDRE_DEBUT_EVALUATION", str, "2022-01-01", "Début de l'évaluation, jamais vue à l'entraînement ; ETL_HELDOUT la surcharge."),
    "period.eval_end": Setting("MEANDRE_FIN_EVALUATION", str, "2024-12-31", "Fin de l'évaluation."),
    "forcing.suffix": Setting("JOINT_FX_SUFFIX", str, None, "Forçage météo d'entrée : suffixe du fichier, -casr-brut pour CaSR brut."),
    "groundwater.krec": Setting("ETL_KREC", str, None, "Constante de recharge imposée, uniforme ; absent, celle du champ."),
    "groundwater.krec_frozen": Setting("ETL_KREC_GEL", str, None, "Constante de recharge imposée gelée de bout en bout, y compris après le chargement d'un point de reprise."),
    "groundwater.krec_prior": Setting("ETL_KREC_PRIOR", str, None, "Valeur de krec visée par le prior physique ; absent, défaut du prior."),
    # -- Constantes de la physique, sorties du code le 2026-11-05 : défaut = valeur jusque-là en dur --
    "column.campbell_b_bounds": Setting("MEANDRE_CAMPBELL_B_BORNES", tuple, (1.4, 6.0), "Bornes de l'exposant b de Campbell, appris par couche, sans dimension."),
    "column.campbell_psi_s_bounds_m": Setting("MEANDRE_CAMPBELL_PSIS_BORNES", tuple, (0.01, 1.0), "Bornes de la succion d'entrée d'air psi_s de Campbell, apprise par couche, en mètres."),
    "column.campbell_initial_texture": Setting("MEANDRE_CAMPBELL_TEXTURE_INIT", str, "sandy_loam", "Texture de SOIL_TEXTURES (bv3c2) dont b = 1/lambda et psi_s donnent la valeur de départ des trois couches."),
    "column.etr_alpha_init": Setting("MEANDRE_ETR_ALPHA_INIT", float, 4.5, "Valeur de départ du coefficient d'assèchement alpha de l'ETR (appris, global), sans dimension."),
    "column.etr_des": Setting("MEANDRE_ETR_DES", float, 0.6, "Paramètre des de l'ETR d'Hydrotel, sans dimension."),
    "column.etr_drying_coefficient": Setting("MEANDRE_ETR_COEF_ASSECH", float, 1.0, "Coefficient d'assèchement coef_assech de l'ETR d'Hydrotel, sans dimension."),
    "column.courant_variation": Setting("MEANDRE_CIN", float, 0.03, "Variation relative maximale de la teneur en eau par sous-pas du sol (condition de Courant, cin d'Hydrotel), sans dimension."),
    "column.slope_default_pct": Setting("MEANDRE_PENTE_DEFAUT", float, 4.0, "Pente du tronçon, en pour cent, quand la base ne porte ni slope_fraction ni mean_slope_pct_raw."),
    "column.slope_bounds": Setting("MEANDRE_PENTE_BORNES", tuple, (0.001, 0.5), "Bornes de la pente du tronçon, en fraction (m/m)."),
    "column.aspect_default_code": Setting("MEANDRE_ORIENTATION_DEFAUT", float, 7.0, "Code d'orientation (0 à 7, par pas de 45 degrés) quand la base ne porte pas sin_aspect et cos_aspect."),
    "column.penman_snow_swe_scale_mm": Setting("MEANDRE_PENMAN_NEIGE_ECHELLE", float, 5.0, "Échelle, en mm d'équivalent en eau, de la fraction enneigée f = 1 − exp(−SWE/échelle) du couvert nival dans Penman."),
    "column.penman_forcing_albedo": Setting("MEANDRE_PENMAN_ALBEDO_FORCAGE", float, 0.23, "Albédo supposé par le rayonnement net du forçage, sans dimension ; sous la neige la demande est multipliée par (1 − albédo de la neige)/(1 − cet albédo)."),
    "snow.ground_melt_mm_per_day": Setting("MEANDRE_FONTE_SOL", float, 0.5, "Fonte par la chaleur du sol, en mm/j d'eau de fonte, apportée chaque jour à la chaleur du manteau (taux_fonte_geo de meandre/hydrotel/snow.py) hors calage régional imposé ; 0,5 est la valeur du calage d'Hydrotel, jusqu'ici en dur dans la colonne, soit un flux de 1,9 W/m², une trentaine de fois le flux géothermique ; SNOW-17 (Anderson 2006) retient 0 à 0,3 mm/j. La chaleur ne fait fondre que si le manteau est à 0 degré ; sinon elle réduit son déficit de chaleur."),
    "snow.melt_scale_reference": Setting("MEANDRE_FONTE_ECHELLE_REF", float, 4.5, "Valeur de C_f, en mm/(degré·j), qui donne une échelle de fonte spatiale de 1 : échelle = C_f / référence."),
    "snow.melt_scale_bounds": Setting("MEANDRE_FONTE_ECHELLE_BORNES", tuple, (0.15, 1.8), "Bornes de l'échelle de fonte spatiale C_f / référence, sans dimension."),
    "snow.learned_melt": Setting("MEANDRE_FONTE_APPRISE", bool, False, "Terme de fonte appris (meandre/vertical/learned_melt.py) : énergie de fonte supplémentaire monotone en température et rayonnement net, poids communs à la province, nulle au départ, ajoutée au bilan de chaleur du manteau (R392 : −26 % d'erreur sur la fonte mesurée aux sites retirés) ; faux, clone inchangé (2026-11-24)."),
    "snow.diurnal_melt": Setting("MEANDRE_FONTE_DIURNE", bool, False, "Le degré-jour de fonte intègre un cycle diurne sinusoïdal entre tmin et tmax au lieu de la moyenne des extrêmes (`degre_jour_effectif`) : un jour à moyenne sous le seuil mais à maximum au-dessus fond un peu. Faux conserve le clone fidèle."),
    "snow.seasonal_melt_phase_day": Setting("MEANDRE_FONTE_SAISON_PHASE", float, 81.0, "Jour de l'année où la modulation saisonnière de la fonte vaut 1 en montant, s(j) = 1 + a sin(2π(j − jour)/365) ; 81 place le maximum au solstice d'été."),
    "wetland.outflow_law": Setting("MEANDRE_MH_SORTIE", str, "hydrotel", "Sortie du milieu humide isolé au-dessus du volume normal : « hydrotel » (bv3c2.cpp : (V − V_normal) / c_prod sous le volume maximal, V − V_max au-dessus, d'où une chute du débit au passage du maximum) ou « continuous » (surverse max(V − V_max, 0) puis drainage du reste au-dessus du niveau normal sur c_prod : continue et croissante) (2026-11-25)."),
    "wetland.max_depth_m": Setting("MEANDRE_MH_WETDMAX", float, 0.3, "Profondeur maximale du milieu humide isolé (wetdmax), en mètres, quand le projet ne la donne pas."),
    "wetland.area_fraction": Setting("MEANDRE_MH_FRAC", float, 0.8, "Part de l'aire drainée par le milieu humide isolé (frac), sans dimension, quand le projet ne la donne pas."),
    "wetland.normal_depth_m": Setting("MEANDRE_MH_WETDNOR", float, 0.2, "Profondeur normale du milieu humide isolé (wetdnor), en mètres, quand le projet ne la donne pas."),
    "wetland.bottom_ksat": Setting("MEANDRE_MH_KSAT_BS", float, 0.5, "Conductivité du fond du milieu humide (ksat_bs, unité du projet Hydrotel), quand le projet ne la donne pas."),
    "wetland.evaporation_coefficient": Setting("MEANDRE_MH_C_EV", float, 0.6, "Coefficient d'évaporation du milieu humide (c_ev), sans dimension, quand le projet ne le donne pas."),
    "wetland.production_days": Setting("MEANDRE_MH_C_PROD", float, 10.0, "Durée de restitution du stock au-dessus du volume normal (c_prod), en jours, quand le projet ne la donne pas."),
    "groundwater.water_table_substeps": Setting("MEANDRE_NAPPE_SOUSPAS", int, 4, "Sous-pas par jour de la nappe libre."),
    "groundwater.deep_drainage_gradient": Setting("MEANDRE_DRAINAGE_PROFOND_GRADIENT", str, "ramp", "Gradient de la percolation de la couche 3 vers la nappe : « ramp » (rampe clamp((profondeur de nappe − base du sol) / groundwater.water_table_coupling, 0, 1)) ou « darcy » (Darcy entre le milieu de la couche 3 et la nappe, (d − s₃) / d borné à [0, 1], s₃ succion de van Genuchten, d distance à la nappe de la veille ; sans épaisseur fixée) (2026-11-25)."),
    "groundwater.river_depth_table": Setting("MEANDRE_NAPPE_LIT_TABLE", str, None, "Parquet (lon, lat, river_depth_m) de la profondeur du lit du cours d'eau sous la surface moyenne du tronçon, en m, appariée aux coordonnées arrondies à 1e-4 degré ; un tronçon absent garde groundwater.river_depth_m. Absent, la valeur uniforme (2026-11-27). Table construite par experiments/topographic-index/build_river_bed_depth.py et experiments/topographic-index/build_river_depth_table.py : hauteur au-dessus du drainage (Nobre et al. 2011) sur le réseau de PHYSITEL, ramenée au réseau du GRHQ par le rapport des longueurs de versant."),
    "groundwater.initial_depth_table": Setting("MEANDRE_NAPPE_DEPART", str, None, "Parquet (lon, lat, water_table_depth_m) de la profondeur de la nappe libre, en m, au départ d'une simulation à froid, par tronçon apparié aux coordonnées arrondies à 1e-4 degré ; le stock initial s'en déduit par S = (z_riv − z) × 1000 × Sy. Extraite d'une simulation antérieure par `python -m meandre.run.water_table_start`. Un tronçon absent garde le départ à froid ; absente, stock nul partout, soit une surface libre à z_riv, dont la nappe s'éloigne pendant toute la simulation (3,4 m en 2000, 6,9 m en 2021 sur la Montérégie, 2026-11-26)."),
    "groundwater.capillary_rise": Setting("MEANDRE_NAPPE_REMONTEE_CAPILLAIRE", str, "extraction", "Eau que la nappe libre rend au sol : « extraction » (extraction directe par les racines, rampe groundwater.extraction_fraction × ETP × (1 − z / groundwater.extinction_depth_m), comportement antérieur au 2026-11-26) ou « darcy » (remontée capillaire stationnaire de Darcy de la nappe vers le milieu de la couche 3, K (ψ₃ / d − 1) quand ψ₃ > d, ψ₃ succion de van Genuchten, d distance à la nappe de la veille, conductivité d'interface sur la courbe de la couche 3 par la règle column.interlayer_conductivity ; l'eau entre dans la couche 3 et sort de la nappe, l'extraction directe est éteinte ; demande column.retention = van_genuchten)."),
    "groundwater.percolation_ceiling": Setting("MEANDRE_PERCOLATION_PLAFOND", str, "declared", "Plafond de la percolation vers le dessous (processus « percolation » du profil de sol) : « declared » (min(q, plafond) avec le plafond déclaré du processus, ou celui de [soil.ceiling_from_drainage], 0,25 à 4 mm/j) ou « none » (plafond ignoré : le flux est celui de la loi seule, pour PERC_INTERFACE la moyenne harmonique de K(θ3) et de la conductivité du dessous, donc borné par le roc en série) (SOL-7, 2026-11-26)."),
    "groundwater.water_table_coupling": Setting("MEANDRE_NAPPE_COUPLAGE", float, 0.0, "Couplage nappe-colonne : la percolation de la couche 3 cesse quand la nappe remonte jusqu'à la base du sol ; 0, pas de couplage."),
    "groundwater.water_table_learned": Setting("MEANDRE_NAPPE_APPRISE", bool, False, "Conductance, extraction et exposant de la nappe appris (trois scalaires) ; faux, valeurs posées."),
    "routed_lakes.area_km2_default": Setting("MEANDRE_LAC_AIRE_DEFAUT", float, 1.0, "Surface d'un lac routé sans bloc lac dans troncon.trl, en km²."),
    "routed_lakes.k_default": Setting("MEANDRE_LAC_K_DEFAUT", float, 1e-4, "Coefficient de vidange k_lake d'un lac routé sans loi de tarage, et centre de la tête du champ sans ancre, en 1/s (Q = k (S/A)^beta A)."),
    "routed_lakes.k_bounds": Setting("MEANDRE_LAC_K_BORNES", tuple, (1e-6, 1e-2), "Bornes de k_lake prédit par le champ, en 1/s."),
    "routed_lakes.beta_default": Setting("MEANDRE_LAC_BETA_DEFAUT", float, 1.5, "Exposant beta de la vidange d'un lac routé sans loi de tarage, et valeur de départ de la tête du champ, sans dimension."),
    "routed_lakes.beta_bounds": Setting("MEANDRE_LAC_BETA_BORNES", tuple, (1.0, 2.5), "Bornes de l'exposant beta prédit par le champ, sans dimension."),
    "routed_lakes.dead_storage_m": Setting("MEANDRE_LAC_STOCK_MORT", float, 0.0, "Hauteur d'eau morte des lacs routés, sous laquelle rien ne sort, en mètres."),
    "drainage.class_threshold": Setting("MEANDRE_DRAINAGE_SEUIL", float, 4.5, "Classe de drainage (1 très rapide à 7 très mal drainé) au-dessus de laquelle un tronçon est mal drainé, pour drainage_select des processus déclarés ; un processus peut poser son propre drainage_threshold."),
    "phenology_constants.gdd_base_c": Setting("MEANDRE_PHENO_TBASE", float, 10.0, "Température de base des degrés-jours de la phénologie, en degrés."),
    "phenology_constants.kc_min_init": Setting("MEANDRE_PHENO_KCMIN", float, 0.3, "Valeur de départ du K_c de dormance (appris), sans dimension."),
    "phenology_constants.kc_max_factor_init": Setting("MEANDRE_PHENO_KCMAX", float, 1.0, "Valeur de départ de l'amplificateur du K_c au plateau (appris), sans dimension."),
    "phenology_constants.kc_min_bounds": Setting("MEANDRE_PHENO_KCMIN_BORNES", tuple, (0.05, 1.0), "Bornes du K_c de dormance ; la borne basse est aussi le plancher du K_c effectif."),
    "phenology_constants.kc_max_factor_bounds": Setting("MEANDRE_PHENO_KCMAX_BORNES", tuple, (0.5, 2.0), "Bornes de l'amplificateur du K_c au plateau, sans dimension."),
    "phenology_constants.senescence_start_doy": Setting("MEANDRE_PHENO_JOUR_SENESCENCE", int, 172, "Jour de l'année après lequel la longueur du jour peut déclencher la sénescence (172, solstice d'été)."),
    "phenology_constants.photoperiod_center_h": Setting("MEANDRE_PHENO_PHOTO_CENTRE", float, 12.0, "Centre du seuil de longueur du jour de la sénescence, en heures : seuil = centre + demi-plage · tanh(photo_crit)."),
    "phenology_constants.photoperiod_half_range_h": Setting("MEANDRE_PHENO_PHOTO_DEMI_PLAGE", float, 3.0, "Demi-plage du seuil de longueur du jour de la sénescence, en heures."),
    "field_constraints.log_slope": Setting("MEANDRE_CHAMP_PENTE_LOG", float, 0.3, "Pente au centre, en logarithme naturel par unité de sortie brute, des sorties log-normales du champ (K_sat, k_gw, krec, k_sub) et des bornes par tronçon."),
    "field_constraints.log_center_K_sat_1": Setting("MEANDRE_CHAMP_CENTRE_KSAT1", float, 0.5, "Valeur donnée par une sortie brute nulle pour K_sat_1, en m/j."),
    "field_constraints.log_center_K_sat_2": Setting("MEANDRE_CHAMP_CENTRE_KSAT2", float, 0.1, "Valeur donnée par une sortie brute nulle pour K_sat_2, en m/j."),
    "field_constraints.log_center_K_sat_3": Setting("MEANDRE_CHAMP_CENTRE_KSAT3", float, 0.02, "Valeur donnée par une sortie brute nulle pour K_sat_3, en m/j."),
    "field_constraints.log_center_k_gw": Setting("MEANDRE_CHAMP_CENTRE_KGW", float, 0.02, "Valeur donnée par une sortie brute nulle pour k_gw, en 1/j."),
    "field_constraints.log_center_krec": Setting("MEANDRE_CHAMP_CENTRE_KREC", float, 2e-5, "Valeur donnée par une sortie brute nulle pour krec, en m/h."),
    "field_constraints.log10_slope": Setting("MEANDRE_CHAMP_PENTE_LOG10", float, 1.0, "Pente au centre, en décades par unité de sortie brute, des sorties du champ apprises en log10 (k_vert_3, k_lat_3, c_conn_3, hillslope_factor)."),
    "field_constraints.log_center_k_vert_3": Setting("MEANDRE_CHAMP_CENTRE_KVERT3", float, 2.0e-3 / 24.0, "Valeur donnée par une sortie brute nulle pour k_vert_3, conductivité verticale sous la couche 3, en m/h (2 mm/j)."),
    "field_constraints.log_center_k_lat_3": Setting("MEANDRE_CHAMP_CENTRE_KLAT3", float, 1.0 / 24.0, "Valeur donnée par une sortie brute nulle pour k_lat_3, conductivité latérale de la couche 3, en m/h (1 m/j)."),
    "field_constraints.log_center_c_conn_3": Setting("MEANDRE_CHAMP_CENTRE_CCONN3", float, 10.0, "Valeur donnée par une sortie brute nulle pour c_conn_3, exposant de connectivité des pores de la couche 3."),
    "field_constraints.log_center_hillslope_factor": Setting("MEANDRE_CHAMP_CENTRE_FACTEUR_VERSANT", float, 100.0, "Valeur donnée par une sortie brute nulle pour hillslope_factor, multiplicateur sans dimension de K_sat qui représente la conductivité effective du versant."),
    "field_constraints.log_center_rock_layer_thickness": Setting("MEANDRE_CHAMP_CENTRE_ROC_EPAISSEUR", float, 30.0, "Valeur donnée par une sortie brute nulle pour rock_layer_thickness, épaisseur du roc fracturé sous le profil, en m ; 30 m, bas de la plage de trente à soixante mètres de l'aquifère régional de roc fracturé des rapports PACES (2026-11-28)."),
    "field_constraints.log_center_conductivity_decay_length": Setting("MEANDRE_CHAMP_CENTRE_DECROISSANCE_K", float, 1.0, "Valeur donnée par une sortie brute nulle pour conductivity_decay_length, longueur de décroissance de la conductivité de la couche 3 avec la profondeur, en m ; 1 m, ordre de l'épaisseur totale (2,4 m) où l'entraînement du profil jusqu'au roc collait le roc (R687) (2026-11-28)."),
    "field_constraints.log_center_bedrock_depth_factor": Setting("MEANDRE_CHAMP_CENTRE_ROC", float, 1.0, "Valeur donnée par une sortie brute nulle pour bedrock_depth_factor, facteur sur la profondeur du roc de la carte, sans dimension ; 1 redonne la carte (2026-11-27)."),
    "field_constraints.log_center_vsa_exponent": Setting("MEANDRE_CHAMP_CENTRE_VSA", float, 8.0, "Valeur donnée par une sortie brute nulle pour vsa_exponent, exposant b de la part ruisselée sur aire saturée (theta1/thetas1)^b, sans dimension ; 8 redonne l'exposant uniforme de la recette (2026-11-25)."),
    "field_constraints.log_center_K_aquifer": Setting("MEANDRE_CHAMP_CENTRE_KAQUIFERE", float, 10.0, "Valeur donnée par une sortie brute nulle pour K_aquifer, conductivité effective de l'aquifère de versant, en m/j ; 10 m/j redonne la loi de nappe de la recette (1,5 mm/j à 2 m de charge) pour la longueur de versant médiane du GRHQ (241 m)."),
    "field_constraints.log_center_vg_alpha_1": Setting("MEANDRE_CHAMP_CENTRE_VG_ALPHA1", float, 3.6, "Valeur donnée par une sortie brute nulle pour vg_alpha_1, alpha de van Genuchten de la couche 1, en 1/m ; 3,6, le loam de Carsel et Parrish (1988), texture de repli des priors (2026-11-30)."),
    "field_constraints.log_center_vg_n_1": Setting("MEANDRE_CHAMP_CENTRE_VG_N1", float, 1.56, "Valeur donnée par une sortie brute nulle pour vg_n_1, n de van Genuchten de la couche 1, sans dimension ; 1,56, le loam de Carsel et Parrish (1988) (2026-11-30)."),
    "field_constraints.log_center_vg_alpha_deep": Setting("MEANDRE_CHAMP_CENTRE_VG_ALPHA_PROFOND", float, 3.6, "Valeur donnée par une sortie brute nulle pour vg_alpha_deep, alpha de van Genuchten du sol profond (couches 2 et 3, tranches), en 1/m ; 3,6, le loam de Carsel et Parrish (1988) (2026-11-30)."),
    "field_constraints.log_center_vg_n_deep": Setting("MEANDRE_CHAMP_CENTRE_VG_N_PROFOND", float, 1.56, "Valeur donnée par une sortie brute nulle pour vg_n_deep, n de van Genuchten du sol profond, sans dimension ; 1,56, le loam de Carsel et Parrish (1988) (2026-11-30)."),
    "field_constraints.log_center_k_sub": Setting("MEANDRE_CHAMP_CENTRE_KSUB", float, 1.0e-3 / 24.0, "Valeur donnée par une sortie brute nulle pour k_sub, en m/h (1 mm/j)."),
    "field_constraints.literature_weight_shrink": Setting("MEANDRE_CHAMP_RETRECISSEMENT", float, 0.1, "Facteur appliqué aux poids de la couche de sortie du champ à l'initialisation par la littérature : tous les tronçons partent près des mêmes valeurs."),
    "physical_prior_weights.K_sat": Setting("MEANDRE_PRIOR_POIDS_KSAT", float, 0.3, "Poids relatif, dans le prior de la littérature ([training] w_prior), de l'écart de la moyenne du log de K_sat de chaque couche."),
    "physical_prior_weights.porosity": Setting("MEANDRE_PRIOR_POIDS_POROSITE", float, 1.0, "Poids relatif de l'écart de la porosité moyenne de chaque couche."),
    "physical_prior_weights.C_f": Setting("MEANDRE_PRIOR_POIDS_CF", float, 0.3, "Poids relatif de l'écart du facteur de fonte moyen C_f."),
    "physical_prior_weights.T_melt": Setting("MEANDRE_PRIOR_POIDS_TMELT", float, 0.5, "Poids relatif de l'écart du seuil de fonte moyen T_melt."),
    "physical_prior_weights.dT_canopee": Setting("MEANDRE_PRIOR_POIDS_DTCANOPEE", float, 0.1, "Poids relatif de l'écart des retards de canopée moyens (feuillus et conifères)."),
    "physical_prior_weights.bedrock_depth_factor": Setting("MEANDRE_PRIOR_POIDS_ROC", float, 0.3, "Poids relatif du rappel de la moyenne du logarithme du facteur de profondeur du roc vers 0 (la carte de Shangguan et al. 2017), au poids de vg_n et de C_f (2026-11-27)."),
    "physical_prior_weights.vg_n": Setting("MEANDRE_PRIOR_POIDS_VGN", float, 0.3, "Poids relatif de l'écart de vg_n moyen."),
    "physical_prior_weights.k_gw": Setting("MEANDRE_PRIOR_POIDS_KGW", float, 0.3, "Poids relatif de l'écart de la moyenne du log de k_gw."),
    "physical_prior_weights.krec": Setting("MEANDRE_PRIOR_POIDS_KREC", float, 0.3, "Poids relatif de l'écart de la moyenne du log de krec, quand krec est libre."),
    "physical_prior_weights.k_sub": Setting("MEANDRE_PRIOR_POIDS_KSUB", float, 0.3, "Poids relatif de l'écart de la moyenne du log de k_sub, quand son prior est actif."),
    "physical_prior_weights.K_c": Setting("MEANDRE_PRIOR_POIDS_KC", float, 0.2, "Poids relatif de l'écart du K_c moyen."),
    "priors.safety_porosity": Setting("MEANDRE_PRIOR_GARDE_POROSITE", tuple, (0.05, 0.75), "Plancher et plafond de sécurité de la porosité des couches 2 et 3 sous prior, sans dimension."),
    "priors.safety_porosity_1": Setting("MEANDRE_PRIOR_GARDE_POROSITE1", tuple, (0.05, 0.95), "Plancher et plafond de sécurité de la porosité de la couche 1 sous prior (horizon organique possible), sans dimension."),
    "priors.safety_theta_fc_frac": Setting("MEANDRE_PRIOR_GARDE_CC", tuple, (0.10, 0.98), "Plancher et plafond de sécurité de la capacité au champ sous prior, en fraction de la porosité."),
    "priors.safety_theta_wp_frac": Setting("MEANDRE_PRIOR_GARDE_PF", tuple, (0.05, 0.95), "Plancher et plafond de sécurité du point de flétrissement sous prior, en fraction de la capacité au champ."),
    "priors.safety_K_sat": Setting("MEANDRE_PRIOR_GARDE_KSAT", tuple, (1e-5, 500.0), "Plancher et plafond de sécurité d'une conductivité sous prior, en m/j."),
    "priors.safety_k_sub": Setting("MEANDRE_PRIOR_GARDE_KSUB", tuple, (2e-6, 2e-3), "Plancher et plafond de sécurité du plafond de percolation sous prior, en m/h (0,048 à 48 mm/j, les bornes du champ)."),
    "priors.safety_Z2": Setting("MEANDRE_PRIOR_GARDE_Z2", tuple, (0.02, 5.0), "Plancher et plafond de sécurité de l'épaisseur de la couche 2 sous prior, en mètres."),
    "priors.safety_Z3": Setting("MEANDRE_PRIOR_GARDE_Z3", tuple, (0.05, 10.0), "Plancher et plafond de sécurité de l'épaisseur de la couche 3 sous prior, en mètres."),
    "loss_terms.kge_std_floor": Setting("MEANDRE_PERTE_PLANCHER_KGE", float, 1e-3, "Plancher des écarts-types du KGE, en fraction du débit moyen de la station."),
    "loss_terms.low_flow_quantile": Setting("MEANDRE_PERTE_ETIAGE_QUANTILE", float, 0.3, "Quantile du débit observé sous lequel un jour compte comme jour d'étiage (w_low_flow)."),
    "loss_terms.low_flow_eps_m3s": Setting("MEANDRE_PERTE_ETIAGE_EPS", float, 1e-3, "Décalage ajouté au débit avant le logarithme du terme d'étiage, en m³/s."),
    "loss_terms.summer_months": Setting("MEANDRE_PERTE_ETE_MOIS", tuple, (6, 7, 8, 9), "Mois de la saison d'étiage du terme des minimums d'été (w_summer_min), juin à septembre comme le Q2-7 du rapport."),
    "loss_terms.summer_min_window_days": Setting("MEANDRE_PERTE_ETE_FENETRE", int, 7, "Durée en jours de la moyenne mobile dont le terme w_summer_min prend le minimum de chaque été."),
    "loss_terms.summer_min_obs_share": Setting("MEANDRE_PERTE_ETE_PART_OBS", float, 0.9, "Part minimale des jours d'un été observés pour qu'il compte dans le terme w_summer_min."),
    "loss_terms.fdc_low_quantiles": Setting("MEANDRE_PERTE_FDC_QUANTILES", tuple, (0.2, 0.5), "Quantiles bas et de référence du soutien d'étiage (w_fdc_low), rapport Q(bas)/Q(référence)."),
    "loss_terms.log_offset_m3s": Setting("MEANDRE_PERTE_LOG_DECALAGE", float, 1.0, "Décalage ajouté au débit avant le logarithme de l'écart quadratique en log (w_log_mse), en m³/s."),
    "loss_terms.et_window_days": Setting("MEANDRE_PERTE_ET_FENETRE", int, 8, "Fenêtre, en jours, de la moyenne glissante de l'ET simulée comparée aux composites MOD16 de 8 jours."),
    "loss_terms.min_station_obs": Setting("MEANDRE_PERTE_MIN_OBS", int, 30, "Nombre minimal d'observations, historique compris, pour qu'une station entre dans la perte d'un bloc."),
    "loss_terms.flat_min_days": Setting("MEANDRE_PERTE_PLAT_MIN_JOURS", int, 20, "Nombre minimal de jours des mois ciblés dans le bloc pour que le terme de platitude (w_flat) compte une station."),
    "loss_terms.peak_quantile": Setting("MEANDRE_PERTE_PICS_QUANTILE", float, 0.75, "Quantile du débit observé d'entraînement qui fixe le seuil des pics de chaque station (w_peak, w_peak_ratio)."),
    "loss_terms.station_stats_min_obs": Setting("MEANDRE_PERTE_STATS_MIN_OBS", int, 100, "Nombre d'observations d'entraînement qu'une station doit dépasser pour recevoir sa variance et son seuil de pics ; sinon variance 1 et aucun seuil."),
    "trainer.lr_mult_water_table": Setting("MEANDRE_LR_MULT_NAPPE", float, 20.0, "Multiplicateur du taux des scalaires de la nappe apprise."),
    "trainer.lr_mult_phenology": Setting("MEANDRE_LR_MULT_PHENOLOGIE", float, 100.0, "Multiplicateur du taux des seuils de la phénologie (degrés-jours, longueur du jour)."),
    # -- Diagnostics du gradient, jamais dans un modèle livré ----------------------------
    "debug.detach_dtc": Setting("MEANDRE_DTC_DETACHE", bool, False, "Détache le pas de temps adaptatif du sol ; valeur simulée identique."),
    "debug.detach_cascade": Setting("MEANDRE_CASCADE_DETACHE", bool, False, "Détache la cascade de saturation du sol, pour mesurer sa part dans le gradient."),
    "debug.zero_padding": Setting("MEANDRE_REMBOURRAGE_NUL", bool, False, "Poids nuls pour les colonnes d'entrée ajoutées à un réseau chargé : le modèle chargé reste identique."),
    "debug.kge_trace": Setting("MEANDRE_DEBUG_KGE", bool, False, "Trace de contrôle du terme KGE de la perte."),
    "debug.nan_level": Setting("MEANDRE_DEBUG_NAN", str, "0", "Recherche des valeurs non numériques : 1 nomme l'opération de la passe arrière, 2 pose le mode anomalie (lent)."),
    "debug.grad": Setting("MEANDRE_DEBUG_GRAD", bool, False, "Norme du gradient de chaque terme sur les trois premiers blocs."),
    "debug.grad_stop": Setting("MEANDRE_DEBUG_GRAD_STOP", bool, False, "Arrêt après les trois blocs de debug.grad."),
    "debug.detach_day": Setting("MEANDRE_DETACHE_JOUR", str, "", "Détache l'état de la colonne aux jours listés."),
}

# Sections lues par le pilote lui-même et transmises au modèle : `configure` ne les lit pas,
# et la valeur transmise prime sur l'alias d'environnement, qui ne sert qu'en son absence.
PILOT_SECTIONS = frozenset({"phenology"})
# Clés d'une section du pilote que le pilote ne lit pas et que le paquet lit par `get` : elles se
# résolvent depuis le fichier comme les autres réglages.
PACKAGE_KEYS_IN_PILOT_SECTIONS = frozenset({"phenology.crop_params", "phenology.crop_classes"})

_configured: dict[str, object] = {}


def _parse(key: str, raw: str):
    """Convertit une valeur lue dans l'environnement, et refuse ce qui est ambigu."""
    kind = SCHEMA[key].kind
    if kind is bool:
        if raw not in ("0", "1"):
            raise ValueError(f"réglage {key} ({SCHEMA[key].env}) : '{raw}' n'est ni 0 ni 1")
        return raw == "1"
    if kind is str:
        return raw
    if raw == "":
        return SCHEMA[key].default
    if kind is tuple:
        return tuple(float(x) for x in raw.split(","))
    if kind is list:
        # Liste de noms : séparés par des virgules dans l'environnement, rendue en tuple.
        return tuple(x.strip() for x in raw.split(",") if x.strip())
    return kind(raw)


def _from_file(key: str, value):
    kind = SCHEMA[key].kind
    if kind is str:
        # Texte, comme une variable d'environnement : vrai et faux s'écrivent 1 et 0.
        return ("1" if value else "0") if isinstance(value, bool) else str(value)
    if kind is bool and not isinstance(value, bool):
        raise ValueError(f"réglage {key} : {value!r} n'est pas un booléen")
    if kind is tuple:
        return tuple(float(x) for x in value)
    if kind is list:
        if isinstance(value, str) or not all(isinstance(x, str) for x in value):
            raise ValueError(f"réglage {key} : {value!r} n'est pas une liste de noms")
        return tuple(value)
    return kind(value) if kind in (int, float) else value


def configure(sections: dict | None) -> list[str]:
    """Résout tous les réglages à partir du fichier de configuration chargé.

    `sections` est le document TOML entier : chaque réglage y est cherché dans la section
    qui porte le début de sa clé. Retourne les clés prises dans le fichier. Une clé d'une
    section déclarée ici, absente de SCHEMA, arrête tout : elle ne serait lue par personne.
    """
    sections = sections or {}
    for name in {k.split(".")[0] for k in SCHEMA} - PILOT_SECTIONS:
        for key in (sections.get(name) or {}):
            if f"{name}.{key}" not in SCHEMA:
                raise ValueError(f"réglage inconnu [{name}] {key} : aucune entrée de SCHEMA ne le déclare")
    from_file = []
    _configured.clear()
    for key, s in SCHEMA.items():
        section, name = key.split(".", 1)
        raw = os.environ.get(s.env)
        # Une section du pilote ([phenology]) est lue par le pilote lui-même, sauf les clés que
        # seul le paquet lit (PACKAGE_KEYS_IN_PILOT_SECTIONS) : les sauter faisait ignorer en
        # silence `[phenology] crop_params` du fichier (corrigé le 2026-11-11).
        if section in PILOT_SECTIONS and key not in PACKAGE_KEYS_IN_PILOT_SECTIONS:
            continue
        if raw is not None:
            _configured[key] = _parse(key, raw)
        elif name in (sections.get(section) or {}):
            _configured[key] = _from_file(key, sections[section][name])
            from_file.append(key)
        else:
            _configured[key] = s.default
    return from_file


def get(key: str):
    """Valeur d'un réglage : résolue par `configure`, sinon alias d'environnement, sinon défaut."""
    if key in _configured:
        return _configured[key]
    s = SCHEMA[key]
    raw = os.environ.get(s.env)
    return _parse(key, raw) if raw is not None else s.default


def override(key: str, value, force: bool = False) -> None:
    """Fixe un réglage en cours d'exécution, sauf si son alias d'environnement est posé.

    `force` passe outre l'environnement, pour un réglage que le pilote calcule toujours lui-même.

    Pour un pilote qui décide d'un réglage après avoir lu son fichier, par exemple des poids
    nuls pour des colonnes d'entrée qu'il vient d'ajouter. L'environnement garde la priorité.
    """
    if force or os.environ.get(SCHEMA[key].env) is None:
        _configured[key] = value


def raw(key: str, default=None):
    """Valeur d'un réglage de type texte, ou `default` s'il n'est posé nulle part.

    Remplace `os.environ.get(alias, default)` mot pour mot dans le pilote : la valeur arrive
    sous la même forme, si bien que les tests existants (`== "1"`, `float(...)`) ne changent pas.
    """
    v = get(key)
    return default if v is None else v


def snapshot() -> dict[str, object]:
    """Valeurs en vigueur qui s'écartent du défaut, pour la recette du point de reprise."""
    out = {}
    for key, s in SCHEMA.items():
        v = get(key)
        if v != s.default:
            out[key] = v
    return out
