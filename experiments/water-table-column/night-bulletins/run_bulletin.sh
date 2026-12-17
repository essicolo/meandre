#!/bin/bash
# Bulletin des bras donnés ($@), stations jamais vues et calage complet, copié sous bulletin-<bras>.csv et .log.
cd /root/code7/experiments/water-table-column
tag=$(echo "$@" | tr ' ' '-')
PYTHONPATH=/root/code7 PYTHONIOENCODING=utf-8 timeout 1500 python -W ignore /root/bulletin.py /root/data/bassins-quebec-v2-siigsol.npz /root/out 20 "$@" > /root/out/bulletin-$tag.log 2>&1
cp /root/out/bulletin-it0020.csv /root/out/bulletin-$tag.csv
sed -n '/^bras/,$p' /root/out/bulletin-$tag.log
