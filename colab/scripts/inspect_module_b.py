from pathlib import Path

file = Path("/content/solar_scout_workspace/project/module_b/geo_verifier_model.py")
lines = file.read_text(encoding="utf-8").splitlines()

keywords = (
    "def train_and_export_verifier",
    "def main",
    "if __name__",
    "argparse",
    "output",
    "export",
    "save",
    "models/",
    ".json",
)

for i, line in enumerate(lines):
    if any(word in line.lower() for word in keywords):
        start = max(0, i - 2)
        end = min(len(lines), i + 5)
        print(f"\n--- Lines {start + 1}-{end} ---")
        for j in range(start, end):
            print(f"{j + 1}: {lines[j]}")