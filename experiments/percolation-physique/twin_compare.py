"""Banc jumeau : les valeurs apprises de K_v, K_h et c retrouvent-elles les vraies, tronçon par tronçon ?

Lit les sorties du champ écrites par MEANDRE_DUMP_CHAMPS pour la vérité, le départ et l'apprentissage.
Pour chaque paramètre, en log10 : corrélation entre appris et vrai, écart médian, part des tronçons à
moins d'un facteur deux, comparés à l'écart du départ. Puis la compensation : si les erreurs de K_v
et de c sont fortement corrélées entre tronçons, le débit ne sépare pas les deux.

    python experiments/percolation-physique/twin_compare.py champs-verite.npz champs-appris.npz 0.000833333 0.00125 30
"""
import sys

import numpy as np

NAMES = ("k_vert_3", "k_lat_3", "c_conn_3")


def main(truth_path, learned_path, centers):
    t, a = np.load(truth_path), np.load(learned_path)
    errors = {}
    for n in NAMES:
        lt, la = np.log10(t[n]), np.log10(a[n])
        e = la - lt
        errors[n] = e
        within = float(np.mean(np.abs(e) < np.log10(2.0)))
        start = np.median(np.abs(lt - np.log10(centers[n])))
        print(f"{n:9s} corrélation des log10 {np.corrcoef(lt, la)[0, 1]:+.2f} | écart médian appris - vrai {np.median(e):+.2f} décade, "
              f"|écart| médian {np.median(np.abs(e)):.2f} (départ {start:.2f}) | à moins d'un facteur 2 : {100 * within:.0f} % des tronçons | "
              f"vrai médian {np.median(t[n]):.3g}, appris médian {np.median(a[n]):.3g}")
    print(f"compensation : corrélation des erreurs K_v et c {np.corrcoef(errors['k_vert_3'], errors['c_conn_3'])[0, 1]:+.2f}, "
          f"K_h et c {np.corrcoef(errors['k_lat_3'], errors['c_conn_3'])[0, 1]:+.2f}, K_v et K_h {np.corrcoef(errors['k_vert_3'], errors['k_lat_3'])[0, 1]:+.2f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], dict(zip(NAMES, (float(x) for x in sys.argv[3:6]))))
