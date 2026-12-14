---
name: physique
description: Modifier, ajouter ou juger un processus physique de meandre (neige, gel, sol, évaporation, nappe, milieux humides, lacs, routage) ou un paramètre appris qui le pilote. OBLIGATOIRE avant d'écrire du code dans meandre/hydrotel, meandre/vertical, meandre/routing ou les sorties du champ spatial, et avant de proposer ou de lancer un entraînement, une passe avant ou toute simulation. Impose la pertinence du test (prémisse vérifiée sur les données déjà enregistrées, décision qui en dépend), équation et unités, recherche au registre, banc qui échoue d'abord, réglage déclaré, jugement sur la grandeur physique, puis verifier.py.
---

# Physique de meandre

## Pourquoi ce skill existe

meandre doit être un modèle à base physique : c'est l'engagement du projet, et la condition des études de sensibilité et des scénarios. La revue du 2026-11-18 a montré qu'il ne l'était plus. Le routage était un réservoir linéaire sans translation, la couche 3 et la nappe se vidaient par des constantes uniformes sur la province, et l'écoulement latéral était en m²/h employé comme m/h. K_c multipliait aussi l'évaporation des lacs, et le gel divergeait au-delà d'une diffusivité que le champ atteignait. Chacun de ces défauts avait passé des entraînements jugés sur la perte. La même journée, un correctif de routage présenté comme « K = longueur / célérité » ne lisait aucune longueur, et son banc passait sur des tronçons de 86,4 km parcourus en un jour exactement.

La perte dit si l'hydrogramme ressemble à l'observé. Elle ne dit pas si la physique est juste : un paramètre appris compense n'importe quelle loi fausse. Ce skill fixe l'ordre des épreuves pour qu'une pièce soit jugée sur ce qu'elle prétend représenter, en minutes, avant tout entraînement.

## Avant de lancer quoi que ce soit : le test est-il pertinent ?

La plupart des tests lancés à la hâte ne répondent à rien. Une simulation, même de quatre minutes, ne part qu'une fois ces quatre lignes écrites, dans le message à Essi :

1. **La question ouverte**, en une phrase, sur le modèle tel qu'il est aujourd'hui. « Voir ce que ça donne » n'est pas une question.
2. **La prémisse, et la preuve qu'elle tient.** Tout test suppose un fait (« les cultures évaporent trop après la récolte », « un réservoir amortit les étés »). Ce fait se vérifie d'abord sur ce qui est déjà enregistré : séries de débit des passes précédentes, champs appris, forçage, registre. Tant qu'un calcul sans simulation peut encore réfuter la prémisse, c'est lui qui part, pas le test. Chercher activement le contre-exemple : le défaut existe-t-il sur toutes les années, sur les jours mesurés et pas seulement reconstitués, et un modèle sans cette physique (le GRU témoin jugé sur des stations jamais vues) a-t-il le même défaut ? S'il l'a, la cause est dans les données, pas dans la pièce.
3. **La décision qui en dépend**, pour chaque issue possible. Si toutes les issues mènent à la même suite, le test est inutile.
4. **Le coût, et le test moins cher écarté.** Durée, machine, et pourquoi aucun calcul plus court ne répond.

Trois familles ne se lancent jamais sur un modèle en chantier, parce qu'elles mesurent ses défauts et non le bassin : analyse de sensibilité, scénarios de climat ou d'usage, validation croisée par plis. Elles appartiennent à la fin du projet. Occuper une carte n'est pas un motif : une machine inactive vaut mieux qu'un calcul sans question.

Un test dont la prémisse tombe en cours de route s'arrête tout de suite, et le dire.

Exemples du 2026-11-25, à ne pas refaire. Un essai sur la sénescence des cultures a été lancé pour expliquer un déficit des bassins agricoles ; le biais calculé année par année, dix secondes sur des séries déjà là, montrait que ce déficit n'existait pas avant 2023. Un essai sur les réservoirs a été lancé pour expliquer l'amortissement des étés ; l'élasticité du GRU témoin, calculée après coup, montrait qu'un modèle sans réservoir amortit autant. Dans les deux cas la vérification gratuite est venue après le lancement. À l'inverse, l'essai sur la vidange des lacs hors réseau est parti d'un constat fait avant : les séries d'une variante sans lacs, déjà calculées, rendaient la réponse observée aux pluies.

## La procédure, pour chaque pièce

1. **L'équation et ses unités.** Écrire la formule telle que codée, avec fichier:ligne, puis ses dimensions terme à terme et le pas de temps. Un flux de versant est par mètre de largeur tant qu'il n'est pas divisé par une longueur ; un taux explicite Δt·k au-delà de 1 dépasse sa cible et au-delà de 2 diverge ; un facteur qui multiplie une température en °C la rappelle vers 0 °C. Si les dimensions ne tombent pas juste, la pièce est fausse, quel que soit son effet sur la perte.
2. **Le registre.** Lire `experiments/registre_index.md` en entier (une ligne par entrée), puis les entrées du mécanisme dans `experiments/registre_hypotheses.md`, et `experiments/chantiers_a_venir.md`. Écrire en une phrase ce qui est établi, réfuté ou ouvert, et ce qui a changé depuis. Exemple : les drains de Hooghoudt ont échoué en octobre parce que leur débit était borné par la conductivité apprise de la couche 2 (R342 à R347) ; les reproposer sans ce constat refait l'épreuve.
3. **Le banc, avant le correctif.** Un test de `tests/`, en secondes, qui isole la pièce et la compare à une référence connue : solution analytique (diffusion, réservoir linéaire, récession de Boussinesq), impulsion sur une géométrie connue, bilan de masse fermé, inégalité physique (ETR ≤ ETP, température entre la veille et l'air), continuité (deux blocs = simulation continue). Les longueurs, pentes et conductivités du banc sont celles du territoire, pas des valeurs qui rendent la réponse triviale. Le banc doit ÉCHOUER sur le code actuel quand il corrige un défaut ; le lancer avant et noter l'échec.
4. **Le réglage déclaré.** Le correctif entre par une clé de `meandre/utils/settings.py`, en anglais, dont le défaut redonne le modèle figé au bit près. Aucune constante en dur : une borne ou un repli s'écrit dans le schéma des réglages ou dans la recette.
5. **Le jugement physique, en passe avant.** Sur le modèle figé, zéro époque, quatre minutes : la grandeur que la pièce représente (temps d'arrivée d'une impulsion, pente des décrues en temps sec, recharge, température du sol à 1 m, ETR sur ETP, réponse d'une station à un prélèvement), ou un calcul direct sur le champ (temps de vidange τ par tronçon, retard par tronçon). Comparer à `references/ordres-de-grandeur.md` et aux observations indépendantes du débit (puits, neige, MODIS en forme). La perte 2022-2024 se lit ensuite, avec le témoin rejoué sur le même code et les mêmes données.
6. **Le registre et le commit.** Une entrée avec le chiffre, la grandeur, la période, la population, et le statut (établi, réfuté, ouvert). Régénérer l'index par `python experiments/registre_index.py` (il refuse un numéro en double). Mettre à jour `references/defauts-connus.md`. Commit séparé par pièce.

## Ce qui est interdit

- Entraîner pour découvrir l'effet d'une pièce. Un entraînement ne sert qu'à la dernière question, une fois toutes les pièces passées par leur banc : l'optimiseur atteint-il ce que la physique réparée permet. Écrire d'abord, en une phrase, ce qu'aucun test rapide ne dit.
- Lancer un long test dont on ne connaît pas assez bien l'issue. Règle d'Essi (2026-12-14) : privilégier des tests rapides et distribués, plusieurs petits tests en parallèle plutôt qu'un seul long. Même « l'optimiseur quitte-t-il cette borne » se pose d'abord à une sonde de gradient sur le point de reprise, puis à un affinage lu après une ou deux époques. Le crochet `.agents/hooks/garde_long.py` refuse tout entraînement de plus de deux époques et tout ensemble tant qu'Essi n'a pas choisi « Lancer le calcul long » dans une question AskUserQuestion ; une autonomie accordée n'est pas cette approbation (AGENTS.md, principe premier).
- Juger une pièce sur la perte seule, ou conclure d'un effet à poids figés qu'une pièce est fausse : un modèle co-adapté à l'ancienne loi perd d'abord à toute loi nouvelle. Le jugement physique de l'étape 5 tranche, pas l'écart de perte.
- Laisser un paramètre appris compenser une loi fausse. Un paramètre doit avoir un sens mesurable et des bornes tirées de la littérature ou des données ; s'il n'en a pas, le dire.
- Calibrer une constante par territoire. Chercher la cause physique.

## La vérification

Avant de commettre une pièce : `python .agents/skills/physique/verifier.py`. Le script compare la branche à `origin/nettoyage` et signale un réglage nouveau sans test qui le nomme, une forme nouvelle du catalogue du sol sans test, et un fichier de physique modifié sans entrée nouvelle au registre. Chaque constat se corrige ou s'assume par écrit dans le message de commit.

## Références

- `references/defauts-connus.md` : défauts de la revue du 2026-11-18 et leur statut, par composante.
- `references/ordres-de-grandeur.md` : plages physiques admissibles pour juger une valeur apprise ou simulée.
