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
- 6 déc. 22 h : première époque avec la pente de la sortie du lit × 5. Perte de validation 2019-2021 en Gaspésie 1,1785 contre 0,9362 sur Narval sans la pente, même départ et mêmes réglages ; en Montérégie 2,0135 contre 1,4295. Le forçage d'Ubuntu est identique à celui du poste, et un entraînement d'Ubuntu du 4 décembre sans la pente donnait 0,9596 en Gaspésie à la première époque : l'écart vient de la pente. Une deuxième époque dira si l'écart se referme.

- 7 déc. 0 h à 8 h 30 : poste en veille. La pente × 5 déplaçait le départ (Gaspésie, perte sans entraînement 0,959 → 1,650 ; Montérégie 1,514 → 2,464) ; correctif de remise à l'échelle au chargement (fb744d8, 5cbfa67), contrôle retrouvé à 0,9586. Les entraînements de la nuit, partis du départ déplacé, ont été arrêtés à 8 h 30 et leurs journaux supprimés.
- 7 déc. 8 h 45 : Essi reprend la main. Le modèle du 21 novembre est trop empirique pour être un modèle physique et n'est pas la version ; un réglage d'optimisation comme la pente d'une sortie est légitime ; on juge sur la perte, pas sur le KGE. Perte reconditionnée par décision d'Essi (registre R719, ee16e7d) ; la perte de validation ignorait cinq termes déclarables, corrigé.
- 7 déc. 9 h 15 : les passes de la grille en Montérégie n'ont plus de débit simulé à partir du 17 octobre 2019, dans les douze jeux et aux mêmes stations ; la perte de la grille ignorait ces jours, donc les chiffres de la Montérégie de la fin de semaine ne portent que sur janvier à mi-octobre 2019. Passes sans entraînement du modèle à six tranches, un seul jeu, perte reconditionnée, en cours.

- 7 déc. 10 h : référence sur la perte reconditionnée sans entraînement (registre R720) : six tranches 2,104 contre 1,766 au Saint-Laurent sud-ouest, 1,834 contre 1,542 en Gaspésie, 2,104 contre 2,223 en Montérégie pour le modèle du 21 novembre ; étiage d'été trop soutenu. Consigne reçue par Essi : livrer le Saint-Laurent sud-ouest en priorité, mais par un bon modèle provincial. Entraînement à six tranches sur la nouvelle perte, Gaspésie et Saint-Laurent sud-ouest, Ubuntu, lancé à 10 h 03.

## Bilan pour lundi (révisé le 7 décembre)

- Le modèle à trois couches du 21 novembre n'est pas la version : il est trop empirique pour servir aux analyses de sensibilité (Essi). Ses diagnostics restent une référence empirique : sur 2022-2024 et 143 stations, KGE médian 0,74, intervalle à 90 % contenant 87,6 % des débits observés. Page : https://claude.ai/artifact/7TcrfVapKTrBr1ghoCRGG7.
- La direction est le sol à six tranches, jugé sur la perte reconditionnée (sept termes au premier ordre, poids 1). Sa référence sans entraînement dans les trois territoires est en cours de calcul.
- Ce que la fin de semaine a tranché, au Saint-Laurent sud-ouest et en Gaspésie : aucune physique essayée en facteurs uniformes ne bat le témoin à six tranches ; l'écoulement sous le lit et la conductivité décroissante gonflent l'étiage d'été ; l'évapotranspiration d'été est déjà bornée par la demande. Ces jugements portaient sur l'ancienne perte, sans l'écart quadratique ni les variations journalières. Les chiffres de la Montérégie ne valent pas (débit simulé manquant après le 17 octobre 2019).
- Pente de la sortie du lit × 5 : réglage d'optimisation légitime ; il déplaçait le départ, corrigé ; son effet sur l'apprentissage n'est pas jugé.
- Narval est fermé faute d'authentification ; la province à six tranches attend sa réouverture.
