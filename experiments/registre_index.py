"""Index du registre des hypothèses : une ligne par entrée, lisible en entier par n'importe quel agent.

Le registre (`registre_hypotheses.md`) dépasse le mégaoctet : aucun agent ne le lit en entier, tous le
fouillent par mots-clés et ratent ce qui est formulé autrement. L'index donne pour chaque entrée son
numéro, sa date, son statut, sa composante et son titre court ; on lit l'index, puis l'entrée.
Le script signale aussi les numéros en double et les entrées sans statut.

    python experiments/registre_index.py          # écrit experiments/registre_index.md
Code de sortie : nombre de numéros en double.
"""
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REGISTER = HERE / "registre_hypotheses.md"
INDEX = HERE / "registre_index.md"
STATUSES = ("RÉFUTÉ", "CADUC", "ÉTABLI", "MESURÉ", "OUVERT", "RETIRÉ", "PARTIEL", "SUSPENDU", "CONFIRMÉ")
# Composante : premier groupe dont un mot apparaît dans le titre (ordre = priorité).
COMPONENTS = (
    ("routage", ("routage", "muskingum", "célérité", "temps de transfert", "temps de parcours", "lac", "barrage")),
    ("neige-gel", ("neige", "fonte", "manteau", "gel", "rankinen", "neisim", "canswe", "swe")),
    ("évaporation", ("évapo", "etp", "etr", "k_c", "phénolog", "mod16", "penman", "interception")),
    ("nappe", ("nappe", "souterrain", "recharge", "puits", "récession", "spill_gw", "débordement", "aquifère")),
    ("sol", ("sol", "couche", "conductivité", "k_sat", "porosité", "drain", "percolation", "hypodermique", "versant", "darcy", "texture", "ruissellement")),
    ("perte", ("perte", "kge", "étiage", "pbias", "terme", "poids")),
    ("champ", ("champ", "nerf", "sortie", "graine", "attribut", "paramètre")),
    ("données", ("forçage", "casr", "données", "station", "prélèvement", "grace", "base duckdb")),
)


MONTHS = {m: i + 1 for i, m in enumerate(("janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre"))}


def component(title: str) -> str:
    low = title.lower()
    for name, words in COMPONENTS:
        # Un mot du groupe en début de mot : « lac » trouve « lacs », pas « place ».
        if any(re.search(r"(?<![\w])" + re.escape(w), low) for w in words):
            return name
    return "autre"


def entry_date(text: str) -> str:
    iso = re.search(r"\((\d{4}-\d{2}-\d{2})", text)
    if iso:
        return iso.group(1)
    written = re.search(r"\((\d{1,2}) (\w+) (\d{4})\)", text)
    if written and written.group(2) in MONTHS:
        return f"{written.group(3)}-{MONTHS[written.group(2)]:02d}-{int(written.group(1)):02d}"
    return ""


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    entries = []
    for line in REGISTER.read_text(encoding="utf-8").splitlines():
        m = re.match(r"## (R\d+)\s*[—–-]\s*(.*)", line)
        if not m:
            continue
        number, rest = m.groups()
        status = next((s for s in STATUSES if s in rest.upper()), "")
        title = re.split(r"\s\(\d{4}-\d{2}-\d{2}|\s\(\d{1,2} \w+ \d{4}\)|\s—\s|\s:\s", rest)[0].strip()
        title = title if len(title) <= 160 else title[:157] + "..."
        entries.append((number, entry_date(rest), status, component(rest), title))
    counts = Counter(e[0] for e in entries)
    duplicates = sorted((n for n, c in counts.items() if c > 1), key=lambda n: int(n[1:]))
    missing = [e[0] for e in entries if not e[2]]
    out = ["# Index du registre des hypothèses", "", f"Généré par `experiments/registre_index.py` à partir de `registre_hypotheses.md` ; ne pas éditer à la main. {len(entries)} entrées. Une ligne : numéro, date, statut, composante, titre court. Lire l'entrée complète dans le registre avant de la citer.", ""]
    out += [f"- {n} | {d} | {s or 'sans statut'} | {c} | {t}" for n, d, s, c, t in sorted(entries, key=lambda e: int(e[0][1:]))]
    INDEX.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"{len(entries)} entrées, index écrit dans {INDEX.name}")
    print(f"sans statut : {len(missing)}")
    for n in duplicates:
        print(f"numéro en double : {n}")
    return len(duplicates)


if __name__ == "__main__":
    sys.exit(main())
