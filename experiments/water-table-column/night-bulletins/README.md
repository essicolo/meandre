# Bulletins de la nuit du 8 au 9 décembre 2026

Scripts qui produisent les tableaux de `.data/colonne-nappe/nuit-1208/rapport-0700.md`, tels qu'ils ont tourné sur le pod de calcul. Les chemins y sont ceux du pod (`/root/out`, `/root/data`) ou d'Ubuntu ; les sorties sont sur Ubuntu dans `/home/essi/meandre-data/colonne-nappe/nuit-1208/pod-final`.

- `bulletin.py` (lancé par `run_bulletin.sh`) : stations jamais vues réunies des trois plis puis calage complet ; perte par terme, orages par classe, temps de vidange, puits, part saturée, évapotranspiration.
- `validation_loss.py` : perte des stations jamais vues aux itérations 10 et 20.
- `seasonal_ratios.py` : volumes par saison, crue annuelle et minimums sur 7 jours, simulé sur observé.
- `withdrawal_gain.py` : gain de perte d'un même modèle simulé avec puis sans prélèvements, par classe de pompage d'été.
- `summer_decay.py` : constante de décroissance du débit d'été par temps sec, par composante.
- `finite_stations.py` : nombre de stations à perte finie.
