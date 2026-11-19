"""Vérification mécanique d'une pièce de physique avant son commit (skill « physique »).

Compare l'arbre de travail à une référence git (par défaut origin/nettoyage) et signale :
  1. un réglage nouveau de meandre/utils/settings.py qu'aucun test ne nomme ;
  2. une forme nouvelle du catalogue du sol (meandre/vertical/soil_processes.py, FORMS) qu'aucun test ne nomme ;
  3. un fichier de physique modifié sans entrée nouvelle au registre des hypothèses.

Usage : python .agents/skills/physique/verifier.py [référence]
Code de sortie : nombre de constats (0 si rien à signaler).
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PHYSICS = ("meandre/hydrotel/", "meandre/vertical/", "meandre/routing/", "meandre/spatial/field_network.py", "meandre/model.py")
REGISTER = "experiments/registre_hypotheses.md"


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True).stdout


def added_lines(reference: str, path: str) -> list[str]:
    diff = git("diff", reference, "--", path)
    return [line[1:] for line in diff.splitlines() if line.startswith("+") and not line.startswith("+++")]


def tests_text() -> str:
    return "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in (ROOT / "tests").rglob("*.py"))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    reference = sys.argv[1] if len(sys.argv) > 1 else "origin/nettoyage"
    tests = tests_text()
    findings = []

    for line in added_lines(reference, "meandre/utils/settings.py"):
        match = re.match(r'\s*"([a-z_]+\.[a-z0-9_]+)": Setting\("([A-Z0-9_]+)"', line)
        if match and match.group(1) not in tests and match.group(2) not in tests:
            findings.append(f"réglage sans test qui le nomme : {match.group(1)} ({match.group(2)})")

    for line in added_lines(reference, "meandre/vertical/soil_processes.py"):
        match = re.match(r'\s*"([A-Z_0-9]+)": \(', line)
        if match and match.group(1) not in tests:
            findings.append(f"forme du catalogue du sol sans test qui la nomme : {match.group(1)}")

    changed = [p for p in git("diff", "--name-only", reference).splitlines() if p.startswith(PHYSICS)]
    if changed and not any(line.startswith("## R") for line in added_lines(reference, REGISTER)):
        findings.append("physique modifiée sans entrée nouvelle au registre : " + ", ".join(changed))

    for finding in findings:
        print(finding)
    print(f"{len(findings)} constat(s) contre {reference}")
    return len(findings)


if __name__ == "__main__":
    sys.exit(main())
