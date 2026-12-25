from pathlib import Path

DRIVE_SUBFOLDERS = ["datasets", "experiments", "models", "logs", "exports"]


def verify_drive(drive_root: Path = Path("/content/drive/MyDrive")) -> Path:
    if not drive_root.exists():
        raise RuntimeError("Google Drive is not mounted.")

    workspace = drive_root / "SolarScoutAI"
    workspace.mkdir(parents=True, exist_ok=True)

    for folder in DRIVE_SUBFOLDERS:
        (workspace / folder).mkdir(exist_ok=True)
    return workspace


def main() -> int:
    workspace = verify_drive()
    print("Google Drive mounted successfully.")
    print("Solar Scout storage:", workspace)
    for item in sorted(workspace.iterdir()):
        print(" -", item.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
