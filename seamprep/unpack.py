import hashlib
import shutil
import tempfile
import zipfile
from pathlib import Path

CHECKPOINTS = Path(__file__).resolve().parent / "checkpoints"
SHA256 = "39e8719d94ea76999d1476d3cdb97241c61b4d5b6f8937ed5831b9671ad516c0"


def unpack(root):
    target = root / "night" / "model.safetensors"
    if not (target.parent / "config.json").is_file():
        raise SystemExit("Missing checkpoints/night/config.json. Restore it from the project.")
    if target.exists():
        with target.open("rb") as model:
            if hashlib.file_digest(model, "sha256").hexdigest() != SHA256:
                raise SystemExit(f"Different weights already exist at {target}. Move them aside first.")
        print(f"Already unpacked and verified: {target}")
        return

    parts = [root / "archive" / f"night.zip.{i:03}" for i in range(1, 29)]
    for part in parts:
        if not part.is_file():
            raise SystemExit(f"Missing archive part: {part}")

    with tempfile.TemporaryDirectory(dir=root) as tmp:
        model = Path(tmp) / target.name
        with tempfile.TemporaryFile(dir=tmp) as joined:
            for part in parts:
                with part.open("rb") as src:
                    shutil.copyfileobj(src, joined, 1024 * 1024)
            digest = hashlib.sha256()
            with zipfile.ZipFile(joined) as archive, archive.open(target.name) as src, model.open("wb") as dst:
                while chunk := src.read(1024 * 1024):
                    digest.update(chunk)
                    dst.write(chunk)
        if digest.hexdigest() != SHA256:
            raise SystemExit("Weight verification failed. Restore the archive parts and try again.")
        model.rename(target)
    print(f"Unpacked and verified: {target}")


if __name__ == "__main__":
    unpack(CHECKPOINTS)
