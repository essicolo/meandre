# Plan du vendredi 4 décembre, 18 h, au lundi 7 décembre, 5 h

Approuvé par Essi le 4 décembre à 18 h. À relire toutes les heures, avec AGENTS.md (principe premier, « Avant de lancer une simulation longue »), le skill `physique` et l'index du registre.

But d'Essi : un modèle viable pour tout le Québec, physiquement sensé, qui découple l'étiage de la crue, et un cycle de développement plus court. Pas de réglage territoire par territoire, pas de nouvelle piste de physique hors de ce que l'étape 2 désigne.

1. Vendredi soir : grille élargie au Saint-Laurent sud-ouest routé (rétention profonde, écoulement latéral, lit, conductivités), jugée sur la vitesse des décrues d'été, l'étiage d'été, les pointes et le volume.
2. Samedi matin, décision : si une zone rend les trois grandeurs, le blocage est dans l'apprentissage ; sinon il manque une pièce de physique sur les décrues.
3. Samedi : selon le cas, critère de sélection et vitesse d'apprentissage du champ, ou pièce manquante avec son banc qui échoue d'abord.
4. Dimanche : province seulement si l'étape 3 gagne sur les trois territoires. Sinon le modèle à trois couches du 21 novembre est la version 1 de lundi.
5. En parallèle : version 1 avec ses quantiles et sa page de diagnostics.

Contraintes : tests courts sur Ubuntu ou le poste, jamais de passe avant en file sur Narval ; trois lignes avant chaque lancement ; toujours comparer au modèle à trois couches ; 2019-2021 sert à choisir, 2022-2024 à juger une seule fois.

## Journal

- 18 h 10 : Ubuntu nettoyé (126 Go, liste dans `~/Documents/git/meandre-ubuntu/supprimes-2026-12-04.txt`), carte libre.
- 4 déc. 18 h 30 à 21 h 15 : grille g0 à g2 sur le Saint-Laurent sud-ouest ; levier dominant vg_n_deep, puis K_sat_3. Prémisse de la conductivité décroissante réfutée sans simuler ; écoulement sous le lit écrit (d433a8b).
- 4 déc. 21 h 15 : écoulement sous le lit, KGE 0,65 → 0,70 à poids figés. Session arrêtée de 21 h 30 au 5 déc. 11 h 50, carte libre.
- 5 déc. 12 h à 13 h : conductivité décroissante (d19cb98), Gaspésie et Montérégie ; entraînement Ubuntu de huit époques avec la pièce. Poste en veille jusqu'au 6 déc. 18 h.
- 6 déc. 18 h 30 : pièce réfutée dans la perte (registre R717), étiage d'été trop soutenu. Narval : les six tranches battent la version 1 sur la perte dans les trois territoires, KGE médian plus bas. Étape 4 : la province à six tranches ne peut pas s'entraîner d'ici lundi (Narval fermé faute d'authentification, Ubuntu 1 h 40 par époque pour un seul territoire) ; la version 1 de lundi est le modèle à trois couches. Étape 5 en cours.
- 6 déc. 19 h à 20 h 30 : évapotranspiration d'été bornée par la demande (la sortie manquante n'est pas une ETR) ; grille de 96 jeux avec l'écoulement sous le lit et 24 jeux de conductivité décroissante courte : aucun sous le témoin. Étape 2 tranchée : le blocage est dans l'apprentissage. Page de diagnostics de la version 1 publiée (https://claude.ai/artifact/7TcrfVapKTrBr1ghoCRGG7).
- 6 déc. 20 h 40 : nuit sur Ubuntu, Gaspésie et Montérégie entraînées avec la pente de la sortie du lit × 5 (meilleure variante au Saint-Laurent sud-ouest), mêmes départs et réglages que Narval 11483604 ; question : la variante vaut-elle pour la recette provinciale.
- 6 déc. 20 h 38 : la Montérégie avait été lancée deux fois (premier ssh expiré), les deux écrivant au même journal ; les deux arrêtées et relancées une seule fois, Gaspésie intacte. Une époque prend environ deux heures à deux entraînements sur la carte : cinq époques environ d'ici lundi 8 h, à comparer aux mêmes époques de Narval.
- 6 déc. 22 h 45 : première époque avec la pente de la sortie du lit × 5. Perte de validation 2019-2021 en Gaspésie 1,1785 contre 0,9362 sur Narval sans la pente, même départ et mêmes réglages ; en Montérégie 2,0135 contre 1,4295. Le forçage d'Ubuntu est identique à celui du poste, et un entraînement d'Ubuntu du 4 décembre sans la pente donnait 0,9596 en Gaspésie à la première époque : l'écart vient de la pente. Une deuxième époque dira si l'écart se referme.

## Bilan pour lundi

- Version 1 : le modèle à trois couches du 21 novembre, avec sa tête de quantiles. Sur 2022-2024 et 143 stations, KGE médian 0,74 ; rapports médians simulé sur observé de 0,90 pour le volume, 0,95 pour les pointes, 1,01 pour l'étiage d'été, 0,84 pour les hauts débits d'été et 0,86 pour les bas débits d'hiver. 42 stations sur 143 sont justes à 25 % près à la fois sur les pointes et sur l'étiage. L'intervalle à 90 % contient 87,6 % des débits observés (78 % en crue, 92 % à l'étiage d'été, 91 % en hiver). Page : https://claude.ai/artifact/7TcrfVapKTrBr1ghoCRGG7.
- Ce que la fin de semaine a tranché : aucune physique essayée en facteurs uniformes ne bat le témoin à six tranches sur la perte 2019-2021 du Saint-Laurent sud-ouest (156 jeux, témoin 1,262, meilleur 1,273). Ni l'écoulement sous le lit (Hooghoudt), ni la conductivité décroissante avec la profondeur ne passent : les deux améliorent le KGE et dégradent l'étiage d'été dans les trois territoires. L'évapotranspiration d'été est déjà bornée par la demande (0,93 à 0,97 de l'ETP) ; ce n'est pas elle qui manque. L'entraînement, lui, bat le témoin : le blocage est dans l'apprentissage, pas dans une pièce manquante.
- Pourquoi pas la province à six tranches lundi : Narval est fermé faute d'authentification, et Ubuntu met environ deux heures par époque pour un seul territoire.
- Pente de la sortie du lit × 5 : verdict à inscrire ici à la fin des entraînements de la nuit.
- Suite proposée : entraîner la province à six tranches sur Narval dès qu'il rouvre, avec ou sans la pente du lit selon le verdict, et la comparer à la version 1 station par station sur 2022-2024.
