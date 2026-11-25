# Plan de la nuit du 25 au 26 novembre 2026

Consigne d'Essi : le meilleur modèle meandre possible pour le 26 au matin, crue et étiage découplés, physique d'abord, paramètres interprétables. Ce plan fixe d'avance tout ce qui tourne et la décision que chaque résultat commande. Rien ne se lance hors de ce plan sans l'avis favorable d'un agent relecteur indépendant, qui reçoit la proposition, `AGENTS.md`, la section « Avant de lancer quoi que ce soit » du skill de physique et le registre.

## Point de départ

Modèle du 21 novembre, carte de fonte à mi-chemin, cycle diurne, sorties implicites du sol : perte 2022-2024 de 0,937, à l'optimum de sa perte (R668). Contre le GRU jugé sur stations jamais vues : meilleur en perte (0,937 contre 1,028) et en étiage (terme 0,452 contre 0,589) ; moins bon sur la réponse au lendemain d'une pluie (0,65 contre 0,75, observé 0,83) et la corrélation journalière (0,84 contre 0,90). Calendrier de la crue sans biais sur 2001-2024 (écart médian nul).

## Ce qui tourne

Deux entraînements de zéro sur Narval, 16 époques, graine 7, gradient assaini, années 2008 et 2011 en sélection hors du gradient :

1. Témoin propre (`-nuit-propre-1125`) : la recette du 20 novembre telle quelle. Question : appris avec un gradient sain, ce modèle bat-il 0,937 ?
2. Exposant d'aire contributive appris par tronçon (`-nuit-vsa-1125`) : la valeur 8 codée en dur dans la recette est remplacée par une sortie du champ spatial, apprise par tronçon depuis les attributs ; 8 n'est plus que la valeur de départ. Question : cet apprentissage améliore-t-il la réponse aux pluies et la perte par rapport au témoin ?

Arrêtés le 25 au soir parce qu'ils testaient des valeurs fixées à la main sur un modèle déjà à l'optimum de sa perte : les bancs de routage (Ubuntu) et de la Montérégie (poste), et la troisième tâche de Narval (célérité 1 m/s au lieu de 0,7).

Valeurs encore codées en dur dans les deux entraînements, à remplacer par une grandeur apprise ou tirée de la physique après la présentation : la célérité du routage (0,7 m/s), la part et la hauteur mobilisable des lacs hors réseau, les bornes des sorties du champ.

## Évaluation des points de reprise de Narval

Toutes les deux époques, le meilleur point de chaque tâche est copié sur Ubuntu et évalué par une passe à poids figés de 5 minutes, carte de fonte à mi-chemin et cycle diurne imposés comme pour le modèle figé, puis par `.data/tableau_crue_etiage_1125.py` et un écart apparié de KGE par station. Une tâche dont la validation 2019-2021 reste au-dessus de 1,10 après 8 époques est arrêtée.

## Décision du matin

Le modèle retenu est la tâche dont la perte 2022-2024 est la plus basse, à condition qu'elle passe sous 0,937, que l'écart apparié médian de KGE soit positif et qu'aucune classe de bassins (part agricole, eau libre) ne recule de plus de 0,01 de perte. Sinon, le modèle du 21 novembre reste le modèle présenté. Si le modèle du 21 novembre est gardé, sa tête de quantiles existe déjà (86 % des observations dans l'intervalle 5-95 %). Si un modèle de la nuit est retenu, sa tête de quantiles est entraînée aussitôt sur Ubuntu, physique gelée (12 puis 24 époques, environ 2 h 30), comme pour tout modèle figé.

## Limites connues du plan

Seize époques et une seule graine : le modèle figé en avait eu 32, et l'écart entre graines vaut environ 0,01 de perte ; un écart plus petit entre les deux tâches ne conclut rien. Si la connexion à Narval tombe pendant la nuit, les entraînements continuent mais leur évaluation attend la reconnexion.

## Ce qui ne tourne pas

Aucune analyse de sensibilité, aucun scénario, aucun pli, aucun GRU, aucun affinage du modèle figé (R668). Aucun entraînement d'une pièce dont la passe à poids figés borne le gain sous 0,01.
