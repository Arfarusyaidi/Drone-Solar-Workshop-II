from pathlib import Path
import zipfile

archive_path = Path("/content/solar_scout_project.zip")
workspace = Path("/content/solar_scout_workspace")
project = workspace / "project"

if not archive_path.is_file():
    raise FileNotFoundError(f"Archive not found: {archive_path}")

project.mkdir(parents=True, exist_ok=True)

required = ["module_a", "module_b", "module_c", "module_d"]

if not all((project / name).is_dir() for name in required):
    print("Extracting Solar Scout project...")
    with zipfile.ZipFile(archive_path) as z:
        z.extractall(project)

print("\nProject verification:")
for name in required:
    folder = project / name
    print(f"{name}: {'FOUND' if folder.is_dir() else 'MISSING'}")

if not all((project / name).is_dir() for name in required):
    raise RuntimeError("One or more module folders are missing.")

print("\nModule B files:")
for path in sorted((project / "module_b").iterdir()):
    print(" -", path.name)

print("\nModule B training entry point:",
      (project / "module_b" / "geo_verifier_model.py").is_file())