#!/usr/bin/env bash
# Passes courtes a poids figes en grille : une tache par ligne d'un fichier de taches, chaque tache charge le domaine provincial
# une fois et simule en memoire toutes les variantes d'un fichier (banc sur debits reels, `bench.real_variants`) (2026-11-25).
#
#   sbatch --account=<compte> --array=0-<n-1> banc_reel.sbatch <fichier de taches>
#
# Chaque ligne : recette TOML, point de reprise, fichier des variantes, dossier de sortie, puis des affectations VAR=valeur.
# Dans une ligne, {DERIVES} designe les tables auxiliaires copiees sur le disque du noeud et {PROJET} l'espace du projet.
# Environ 5 min de chargement et 4 min par variante ; une heure suffit a une dizaine de variantes. Demande reduite le 2026-11-25 (4 coeurs, 40 Go : la passe provinciale tient dans les 32 Go d Ubuntu), pour passer plus vite dans la file.
#SBATCH --job-name=meandre-banc-reel
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=40000M
#SBATCH --gres=gpu:1
#SBATCH --output=%x-%A_%a.out
set -euo pipefail
TACHES_F=${1:?fichier de taches}
RACINE=${MEANDRE_RACINE:-$HOME/meandre}
if [ -z "${PROJET:-}" ]; then
  for _c in "$HOME"/projects/*/"$USER"; do
    [ -d "$_c/meandre/donnees" ] && PROJET="$_c" && break
  done
fi
TRAVAIL=${TRAVAIL:-$HOME/scratch}
mkdir -p "$TRAVAIL/meandre/journaux"

mapfile -t LIGNES < <(grep -vE '^\s*(#|$)' "$TACHES_F")
read -r CONFIG POINT VARIANTES SORTIE RESTE <<< "${LIGNES[$SLURM_ARRAY_TASK_ID]}"
exec > "$TRAVAIL/meandre/journaux/banc-reel-$(basename "$VARIANTES" .toml)-$SLURM_ARRAY_JOB_ID.log" 2>&1
echo "tache $SLURM_ARRAY_TASK_ID : $CONFIG $POINT $VARIANTES -> $SORTIE ; code $(git -C "$RACINE" rev-parse --short HEAD)"

module purge && module load StdEnv/2023 gcc arrow mpi4py python/3.11 scipy-stack
source "$HOME/venv-meandre/bin/activate"

LOCAL=$SLURM_TMPDIR/donnees
D=$PROJET/meandre/donnees
mkdir -p "$LOCAL/quebec/cache" "$LOCAL/derives/auxiliaires"
cp "$D"/quebec/*.duckdb "$D"/quebec/forcing-*-casr-brut*.nc "$D"/quebec/*.parquet "$LOCAL/quebec/"
cp "$D"/quebec/cache/forcage-*casr-brut*.npy "$LOCAL/quebec/cache/" 2>/dev/null || true
cp -r "$D"/derives/auxiliaires/. "$LOCAL/derives/auxiliaires/"
export MEANDRE_DATA="$LOCAL" MEANDRE_DERIVES="$LOCAL/derives" MEANDRE_PLATEFORMES="$PROJET/meandre/plateformes"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$TRAVAIL/meandre/cache-inductor"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"

POINT=${POINT//\{PROJET\}/$PROJET}
SORTIE=${SORTIE//\{TRAVAIL\}/$TRAVAIL}
RESTE=${RESTE//\{PROJET\}/$PROJET}
mkdir -p "$SORTIE"
CODE=$SLURM_TMPDIR/code
cp -r "$RACINE" "$CODE"
cd "$CODE"
env PYTHONIOENCODING=utf-8 ETL_FORCE=1 MEANDRE_DIAG_CPU=1 MEANDRE_BANC_REEL="$VARIANTES" MEANDRE_BANC_SORTIE="$SORTIE" $RESTE python -u -m meandre run "$CONFIG" --region quebec --epochs 0 --seed 7 --tag=-banc-reel --warm-from "$POINT"
ls -la "$SORTIE"
echo "fin $(date)"
