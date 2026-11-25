# Plan de la nuit du 25 au 26 novembre 2026

Consigne d'Essi : le meilleur modèle meandre possible pour le 26 au matin, crue et étiage découplés, physique d'abord, paramètres interprétables. Ce plan fixe d'avance tout ce qui tourne et la décision que chaque résultat commande. Rien ne se lance hors de ce plan sans l'avis favorable d'un agent relecteur indépendant, qui reçoit la proposition, `AGENTS.md`, la section « Avant de lancer quoi que ce soit » du skill de physique et le registre.

## Point de départ

Modèle du 21 novembre, carte de fonte à mi-chemin, cycle diurne, sorties implicites du sol : perte 2022-2024 de 0,937, à l'optimum de sa perte (R668). Contre le GRU jugé sur stations jamais vues : meilleur en perte (0,937 contre 1,028) et en étiage (terme 0,452 contre 0,589) ; moins bon sur la réponse au lendemain d'une pluie (0,65 contre 0,75, observé 0,83) et la corrélation journalière (0,84 contre 0,90). Calendrier de la crue sans biais sur 2001-2024 (écart médian nul).

## Ce qui tourne

1. Narval, lot 10611716, trois entraînements de zéro, 16 époques, graine 7, gradient assaini, années 2008 et 2011 en sélection hors du gradient : témoin propre (`-nuit-propre-1125`) ; exposant d'aire contributive par tronçon (`-nuit-vsa-1125`) ; le même avec une célérité de routage de 1 m/s (`-nuit-vsa-c1-1125`). Question : un modèle appris avec un gradient sain, avec ou sans ces deux pièces, bat-il 0,937 ?
2. Ubuntu, banc du routage plus rapide (temps de parcours × 0,7, 0,5, 0,35, et × 0,5 avec l'exposant 6), province, poids figés. Question : le routage étale-t-il la réponse au lendemain des pluies ? Décision : si × 0,5 rend la réponse sans dégrader la perte de plus de 0,01, la troisième tâche de Narval est la favorite ; sinon elle est écartée au matin.
3. Poste, banc de la Montérégie 2001-2007 (exposant 4 et 6, routage × 0,5, part des lacs réduite). Même question sur les bassins agricoles ; complète le point 2, ne décide rien seul.

## Évaluation des points de reprise de Narval

Toutes les deux époques, le meilleur point de chaque tâche est copié sur Ubuntu et évalué par une passe à poids figés de 5 minutes, carte de fonte à mi-chemin et cycle diurne imposés comme pour le modèle figé, puis par `.data/tableau_crue_etiage_1125.py` et un écart apparié de KGE par station. Une tâche dont la validation 2019-2021 reste au-dessus de 1,10 après 8 époques est arrêtée.

## Décision du matin

Le modèle retenu est la tâche dont la perte 2022-2024 est la plus basse, à condition qu'elle passe sous 0,937, que l'écart apparié médian de KGE soit positif et qu'aucune classe de bassins (part agricole, eau libre) ne recule de plus de 0,01 de perte. Sinon, le modèle du 21 novembre reste le modèle présenté. La tête de quantiles existante est évaluée sur le modèle retenu (5 minutes) ; si sa couverture 5-95 % reste entre 0,85 et 0,92, elle est gardée.

## Ce qui ne tourne pas

Aucune analyse de sensibilité, aucun scénario, aucun pli, aucun GRU, aucun affinage du modèle figé (R668). Aucun entraînement d'une pièce dont la passe à poids figés borne le gain sous 0,01.
