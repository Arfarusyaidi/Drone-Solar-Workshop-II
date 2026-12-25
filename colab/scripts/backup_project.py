from pathlib import Path
import shutil

drive = Path("/content/drive/MyDrive/SolarScoutAI")
archive = Path("/content/solar_scout_project.zip")

if not (drive / "experiments").is_dir():
    raise RuntimeError("Google Drive is not mounted correctly.")

if not archive.is_file():
    raise FileNotFoundError(archive)

destination = drive / "exports" / "solar_scout_project.zip"
destination.parent.mkdir(parents=True, exist_ok=True)

shutil.copy2(archive, destination)

print("Project archive backed up successfully.")
print("Location:", destination)
print("Size:", round(destination.stat().st_size / 1048576, 2), "MB")