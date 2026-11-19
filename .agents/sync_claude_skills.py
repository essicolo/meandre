"""Recopie les skills du projet (.agents/skills, lus par Codex et les autres agents) dans .claude/skills, seul dossier que Claude Code découvre.

.agents/skills est la source ; .claude/ est ignoré par git, la copie se régénère. Lancer après toute modification d'un skill :
    python .agents/sync_claude_skills.py
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / ".agents" / "skills"
TARGET = ROOT / ".claude" / "skills"

for skill in sorted(p for p in SOURCE.iterdir() if (p / "SKILL.md").exists()):
    destination = TARGET / skill.name
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(skill, destination, ignore=shutil.ignore_patterns("__pycache__"))
    print(f"{skill.name} -> {destination.relative_to(ROOT)}")
