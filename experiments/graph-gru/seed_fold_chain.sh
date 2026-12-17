#!/bin/bash
# Chaîne probabiliste de l'ensemble de graines et de plis, après seed_fold_ensemble.py (et seed_fold_province.py pour la source province) : assemblage, tête des stations vues sur la moyenne des graines, tête des stations jamais vues sur la moyenne hors pli (appliquée aussi à chaque graine), jugement des ensembles de graines, séries cohérentes des stations vues, séries de tronçon non jaugé, et pour la source province évaluation déterministe 2022-2024 contre les six membres d'Hydrotel.
# Usage : seed_fold_chain.sh recette.toml sortie-ensemble training|province racine-amont racine-quebec
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
RECIPE=$1; ROOT=$2; SOURCE=$3; A=$4; Q=$5
PY=${PY:-python}
D=$ROOT/assemblage-$SOURCE
CONFIG=$ROOT/all-s0.toml
if [ "$SOURCE" = training ]; then
  HEAD=$HERE/head-season-fold-2001-2021.toml; COHERENT=$HERE/coherent-series-2021.toml; UNGAUGED=$HERE/ungauged-series-2021.toml; JUDGE=$HERE/seed-ensemble-judge.toml; SPAN=2001-2021
else
  HEAD=$HERE/head-season-2001-2024.toml; COHERENT=$HERE/coherent-series.toml; UNGAUGED=$HERE/ungauged-series-2024.toml; JUDGE=$HERE/ensemble-judge.toml; SPAN=2001-2024
fi
$PY $HERE/seed_fold_assemble.py $RECIPE $ROOT > $ROOT/assemblage-$SOURCE.log 2>&1 || exit 1
mkdir -p $D/vues $D/jamais-vues $D/series-vues $D/series-non-jaugees
$PY $HERE/seasonal_quantile_head.py $CONFIG $HEAD $D/full-mean.npz $D/vues --mode seen --data-root $A --apply $D/full-mean.npz > $D/vues/tete.log 2>&1
OOF=$(ls $D/oof-s*.npz)
$PY $HERE/seasonal_quantile_head.py $CONFIG $HEAD $D/full-mean.npz $D/jamais-vues --mode unseen --cross-fold $D/oof-mean.npz $D/all-held.csv --data-root $A --apply $D/oof-mean.npz $OOF > $D/jamais-vues/tete.log 2>&1
$PY $HERE/ensemble_judge.py $JUDGE $D/ensemble-full.npz $D/full-mean.npz $D/jugement-graines-vues.csv > $D/jugement-graines-vues.log 2>&1
$PY $HERE/ensemble_judge.py $JUDGE $D/ensemble-oof.npz $D/oof-mean.npz $D/jugement-graines-jamais-vues.csv > $D/jugement-graines-jamais-vues.log 2>&1
GAUGED=$D/vues/stations-quantiles-seen-season-$SPAN.npz
$PY $HERE/coherent_series.py $COHERENT $GAUGED $A $D/series-vues > $D/series-vues/series.log 2>&1
FOLDS="$D/jamais-vues/stations-quantiles-unseen-season-$SPAN-oof-mean.npz"
for f in $OOF; do FOLDS="$FOLDS $D/jamais-vues/stations-quantiles-unseen-season-$SPAN-$(basename $f .npz).npz"; done
$PY $HERE/ungauged_series.py $UNGAUGED $GAUGED $ROOT/plis.csv $A $D/series-non-jaugees $FOLDS > $D/series-non-jaugees/non-jauge.log 2>&1
if [ "$SOURCE" = province ]; then
  $PY $HERE/ensemble_evaluation.py $CONFIG $D/evaluation-2022-2024 --start 2022-01-01 --end 2024-12-31 --series moyenne_vues=$D/full-mean.npz moyenne_jamais_vues=$D/oof-mean.npz --data-root $Q > $D/evaluation-2022-2024.log 2>&1
fi
echo fini > $D/fini.txt
