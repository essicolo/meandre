"""Vérification mécanique d'un document (qmd, md) avant livraison.

    python .agents/skills/redaction/verifier.py .reports/quebec/rapport_provincial.qmd [...]

Chaque constat cite le fichier, la ligne et le passage. Le script ne corrige rien : il
rend visible ce que la relecture laisse passer. Un document est livrable quand il ne reste
que des constats assumés, un par un.
"""
import io
import re
import sys
from collections import Counter

# Mots qui n'apportent aucun fait. La phrase se relit sans eux.
REMPLISSAGE = ["c'est-à-dire", "autrement dit", "en d'autres termes", "il est important", "il convient", "notons que", "on notera", "il faut noter", "force est de", "comme mentionné", "comme indiqué", "en somme", "au fond", "en réalité", "précisément", "justement", "à proprement parler", "il s'agit", "rappelons", "effectivement", "véritablement", "il est à noter", "on peut voir", "on constate", "on remarque"]
# Emphase : l'ampleur est portée par le chiffre, pas par l'adjectif.
EMPHASE = ["considérable", "spectaculaire", "s'effondre", "s'effondrent", "crucial", "cruciale", "majeur", "majeure", "fortement", "drastique", "vraie épreuve", "honnête", "remarquable", "notoirement", "énorme", "immense", "très "]
# Vocabulaire interne du projet, incompréhensible hors des conversations.
INTERNE = ["tenu de côté", "champion", "gen1", "gen-1", "recette", "ancrage", "kge_med", "dette 6", "-hyb", "socle", "flotte", "bras ", "banc de la tête"]
# Noms de fonctions qui ne disent pas ce qu'elles font.
NOMS_VAGUES = {"montrer", "carte", "faire", "traiter", "gerer", "run", "go", "process", "handle", "do", "calc", "f", "g", "fn", "helper", "util"}

SEUIL_MOTS_PHRASE = 30
SEUIL_MOTS_SECTION = 600
SEUIL_LIGNES_COMMENTAIRE = 2


def decouper(texte):
    """Sépare prose, blocs de code et front-matter en gardant les numéros de ligne."""
    lignes = texte.splitlines()
    zones = []
    etat = "prose"
    i = 0
    if lignes and lignes[0].strip() == "---":
        j = 1
        while j < len(lignes) and lignes[j].strip() != "---":
            j += 1
        i = j + 1
    while i < len(lignes):
        l = lignes[i]
        if etat == "prose" and l.startswith("```"):
            etat = "code" if "{python}" in l or "{r}" in l else "bloc"
            debut = i + 1
        elif etat != "prose" and l.startswith("```"):
            zones.append((etat, debut, lignes[debut:i]))
            etat = "prose"
        elif etat == "prose":
            zones.append(("prose", i + 1, [l]))
        i += 1
    return zones


def constats_prose(chemin, zones):
    out = []
    prose = [(n, l) for z, n, ls in zones if z == "prose" for l in ls]
    # Titres en forme de question, gras et italique, mots vides, emphase, interne.
    for n, l in prose:
        s = l.strip()
        if s.startswith("#") and s.rstrip().endswith("?"):
            out.append((n, "titre en question", s))
        if re.search(r"\*\*[^*]+\*\*", s) and not s.startswith("#|"):
            out.append((n, "gras dans la prose", s[:100]))
        if re.search(r"(?<![\w*])\*[^*\s][^*]*\*(?![\w*])", s) and not s.startswith("!"):
            out.append((n, "italique dans la prose", s[:100]))
        if "—" in s or "–" in s:
            out.append((n, "tiret cadratin ou demi-cadratin", s[:100]))
        bas = s.lower()
        for m in REMPLISSAGE:
            if re.search(r"(?<![\w'’])" + re.escape(m) + r"(?!\w)", bas):
                out.append((n, f"remplissage « {m} »", s[:120]))
        for m in EMPHASE:
            if m in bas:
                out.append((n, f"emphase « {m.strip()} »", s[:120]))
        for m in INTERNE:
            if m in bas:
                out.append((n, f"vocabulaire interne « {m.strip()} »", s[:120]))
    # Phrases trop longues, hors équations et légendes d'images.
    for n, l in prose:
        s = l.strip()
        if not s or s.startswith(("#", "!", "$", "|", ":::", "<")):
            continue
        for p in re.split(r"(?<=[.!?])\s+", s):
            k = len(p.split())
            if k > SEUIL_MOTS_PHRASE:
                out.append((n, f"phrase de {k} mots", p[:120]))
    # Répétitions : un segment de six mots qui revient est un fait dit deux fois.
    texte = " ".join(l for _, l in prose if not l.strip().startswith("#")).lower()
    mots = re.findall(r"[\w'’-]+", texte)
    six = Counter(" ".join(mots[i:i + 6]) for i in range(len(mots) - 5))
    for seg, k in six.most_common():
        if k < 2:
            break
        if any(w in seg for w in ("de la", "de l", "et de", "sur la", "dans la")) and k < 3:
            continue
        out.append((0, f"segment répété {k} fois", seg))
    # Longueur par section.
    sections, titre, compte, debut = [], "(préambule)", 0, 0
    for n, l in prose:
        if l.startswith("#"):
            sections.append((debut, titre, compte))
            titre, compte, debut = l.strip(), 0, n
        else:
            compte += len(l.split())
    sections.append((debut, titre, compte))
    for n, t, c in sections:
        if c > SEUIL_MOTS_SECTION:
            out.append((n, f"section de {c} mots", t))
    return out


def constats_code(chemin, zones):
    out = []
    for z, debut, ls in zones:
        if z != "code":
            continue
        serie = []
        for k, l in enumerate(ls):
            n = debut + k + 1
            s = l.strip()
            m = re.match(r"def\s+(\w+)\s*\(", s)
            if m and (m.group(1) in NOMS_VAGUES or len(m.group(1)) < 4):
                out.append((n, "nom de fonction vague", s))
            if s.startswith("#") and not s.startswith("#|"):
                serie.append((n, s))
                if re.match(r"#\s*[\"']?\w+[\"']?\s*,", s) or re.match(r"#\s*\w+\s*=", s) or re.match(r"#\s*(import|from|return|print|for|if)\b", s):
                    out.append((n, "code commenté laissé en place", s[:100]))
                if re.search(r"\b[A-ZÉÈÀ]{3,}\b\s+\b[A-ZÉÈÀ]{3,}\b", s):
                    out.append((n, "majuscules dans un commentaire", s[:100]))
            else:
                if len(serie) > SEUIL_LIGNES_COMMENTAIRE:
                    out.append((serie[0][0], f"bloc de {len(serie)} lignes de commentaire", serie[0][1][:100]))
                serie = []
        if len(serie) > SEUIL_LIGNES_COMMENTAIRE:
            out.append((serie[0][0], f"bloc de {len(serie)} lignes de commentaire", serie[0][1][:100]))
    return out


def main(chemins):
    total = 0
    for chemin in chemins:
        texte = io.open(chemin, encoding="utf-8").read()
        zones = decouper(texte)
        constats = constats_prose(chemin, zones) + constats_code(chemin, zones)
        constats.sort()
        familles = Counter(c[1].split(" «")[0].split(" de ")[0] for c in constats)
        print(f"\n{chemin} : {len(constats)} constats")
        for f, k in familles.most_common():
            print(f"  {k:4d}  {f}")
        for n, quoi, ou in constats:
            print(f"  {chemin}:{n}  {quoi}  |  {ou}")
        total += len(constats)
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
