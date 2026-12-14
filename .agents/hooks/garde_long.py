"""Garde : refuse le lancement d'un calcul long tant qu'Essi ne l'a pas approuvé dans la conversation.

Règle d'Essi, répétée des dizaines de fois (AGENTS.md, principe premier ; 2026-12-14) : privilégier des tests rapides et distribués ; les longs tests mènent à des culs-de-sac, sauf si on sait assez bien ce qui en sortira.

Est long : un entraînement de plus de deux époques (train_graph.py, python -m meandre run, pilot.py), un ensemble de graines ou de plis (seed_fold_ensemble.py), sauf test de coût (--max-batches, trainer.max_blocks, MEANDRE_BLOCS_MAX). Le crochet lit la commande et les scripts locaux qu'elle nomme (.sh), y compris la copie locale d'un script lancé sur Ubuntu par ssh (même nom de fichier dans les dossiers de travail de la session).

Seule sortie : une réponse d'Essi à AskUserQuestion qui choisit l'option « Lancer le calcul long », dans les 60 dernières entrées de la conversation. Le crochet n'empêche aucun test court.

Déclaré dans `.claude/settings.json` (non suivi) : PreToolUse, matcher Bash|PowerShell, commande python "$CLAUDE_PROJECT_DIR/.agents/hooks/garde_long.py".
"""
import json
import re
import sys
from pathlib import Path

APPROVAL = "Lancer le calcul long"
WINDOW = 60
SHORT = re.compile(r"--max-batches|max_blocks|MEANDRE_BLOCS_MAX")
EPOCHS = re.compile(r"(?:--epochs[ =]|ETL_EPOCHS=)(\d+)")
RUNNER = r"(?:python[0-9.]*(?:\.exe)?|\$\{?PY\}?)\s+(?:-\S+\s+)*\S*"  # un interpréteur devant le script : un grep ou un message de commit qui nomme le script ne lance rien
TRAINERS = re.compile(RUNNER + r"(?:train_graph|pilot)\.py\b|-m\s+meandre\s+run\b")
ENSEMBLE = re.compile(RUNNER + r"seed_fold_ensemble\.py\b")
SEARCH_DIRS = [Path.home() / "AppData/Local/Temp/claude", Path(__file__).resolve().parents[2] / ".data"]


def local_path(token: str) -> Path | None:
    token = token.strip().strip("'\";&|()")
    m = re.match(r"^/([a-zA-Z])/(.*)$", token)
    if m:
        token = f"{m.group(1)}:/{m.group(2)}"
    p = Path(token)
    if p.is_file():
        return p
    name = Path(token).name
    if not name.endswith(".sh"):
        return None
    found = []
    for base in SEARCH_DIRS:
        if base.is_dir():
            found += [q for q in base.rglob(name) if q.is_file()]
    return max(found, key=lambda q: q.stat().st_mtime) if found else None


def long_reason(text: str) -> str | None:
    """Rend la raison si le texte lance un calcul long, sinon None."""
    for line in text.splitlines():
        line = line.split("#", 1)[0] if not line.lstrip().startswith("#") else ""
        if not line.strip() or SHORT.search(line):
            continue
        if ENSEMBLE.search(line):
            return "ensemble de graines ou de plis (seed_fold_ensemble.py)"
        if TRAINERS.search(line):
            m = EPOCHS.search(line)
            if m is None:
                return "entraînement sans nombre d'époques (celui de la configuration)"
            if int(m.group(1)) > 2:
                return f"entraînement de {m.group(1)} époques"
    return None


def approved(transcript: str) -> bool:
    """Vrai si une des WINDOW dernières entrées est une réponse à AskUserQuestion qui choisit APPROVAL."""
    try:
        lines = Path(transcript).read_text(encoding="utf-8", errors="replace").splitlines()[-WINDOW:]
    except OSError:
        return False
    ask_ids = set()
    for raw in lines:
        try:
            entry = json.loads(raw)
        except json.JSONDecodeError:
            continue
        content = (entry.get("message") or {}).get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "tool_use" and part.get("name") == "AskUserQuestion":
                ask_ids.add(part.get("id"))
            if part.get("type") == "tool_result" and part.get("tool_use_id") in ask_ids and APPROVAL in json.dumps(part.get("content"), ensure_ascii=False):
                return True
    return False


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # sous Windows, la sortie serait en cp1252 et les accents du message illisibles
    data = json.load(sys.stdin)
    command = data.get("tool_input", {}).get("command", "") or ""
    texts = [command]
    for token in re.findall(r"(\S+\.sh)\b", command):
        p = local_path(token)
        if p is not None:
            try:
                texts.append(p.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                pass
    reason = long_reason("\n".join(texts))
    if reason is None or approved(data.get("transcript_path", "")):
        return
    message = (
        f"Garde du projet : calcul long détecté ({reason}). Règle d'Essi : privilégier des tests rapides et distribués ; un long test mène à un cul-de-sac sauf si on sait assez bien ce qui en sortira. "
        "Avant tout calcul long : (1) écrire le test de minutes qui répond à la place (sonde de gradient sur le point de reprise, passe à poids figés, banc, affinage lu après une ou deux époques, test de coût --max-batches) et le lancer, sur plusieurs machines en parallèle s'il y a plusieurs variantes ; "
        f"(2) si un calcul long reste nécessaire, le proposer à Essi par AskUserQuestion avec sa durée mesurée, ce qu'on sait déjà qu'il en sortira et la décision qui en dépend, avec une option intitulée exactement « {APPROVAL} ». Ne jamais contourner ce crochet."
    )
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": message}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
