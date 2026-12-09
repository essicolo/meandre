"""Stations jamais vues : combien ont une perte finie sur tous les termes, combien sur aucun, par bras."""
import csv
import math
base = "/home/essi/meandre-data/colonne-nappe/nuit-1208/pod-final"
for arm in ["c9", "c9s11", "c9s12", "matin_siigsol", "conjoint", "c8", "v7"]:
    rows = []
    for k in (0, 1, 2):
        with open(f"{base}/{arm}_{k}/validation-it0020.csv") as f:
            r = csv.reader(f)
            head = next(r)
            for line in r:
                d = dict(zip(head, line))
                if d["ecartee"] == "True":
                    rows.append(d)
    terms = [h for h in head if h not in ("", "ecartee")]
    def fin(d, t):
        x = float(d[t])
        return math.isfinite(x)
    all_f = sum(all(fin(d, t) for t in terms) for d in rows)
    none_f = sum(not any(fin(d, t) for t in terms) for d in rows)
    per = {t: sum(fin(d, t) for d in rows) for t in terms}
    print(arm, len(rows), "toutes finies", all_f, "aucune finie", none_f, per)
