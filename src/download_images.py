import shutil
from collections import Counter
from pathlib import Path

import kagglehub

from src.config import IMAGES_RAW, KAGGLE_IMAGES_DATASET, IMAGE_EXTENSIONS


def download_images(force: bool = False) -> Path:
    """Descarga el dataset de imágenes y lo copia a data/raw/images/."""
    if IMAGES_RAW.exists() and any(IMAGES_RAW.rglob("*")) and not force:
        print(f"Las imágenes ya existen en {IMAGES_RAW}. Omito la descarga.")
        return IMAGES_RAW

    print("Descargando imágenes desde Kaggle (puede tardar unos minutos)...")
    path = Path(kagglehub.dataset_download(KAGGLE_IMAGES_DATASET))
    print(f"Descargado en la caché de kagglehub: {path}")

    if IMAGES_RAW.exists():
        shutil.rmtree(IMAGES_RAW)
    shutil.copytree(path, IMAGES_RAW)

    print(f"Copiado a: {IMAGES_RAW}")
    return IMAGES_RAW


def inspect_images(root: Path = IMAGES_RAW) -> None:
    """Muestra la estructura y cuántas imágenes hay por carpeta."""
    files = [f for f in root.rglob("*") if f.suffix.lower() in IMAGE_EXTENSIONS]
    print(f"\nTotal de imágenes: {len(files)}")

    # Recuento por carpeta relativa al directorio raíz
    per_folder = Counter(str(f.parent.relative_to(root)) for f in files)
    print("\nImágenes por carpeta:")
    for folder, n in sorted(per_folder.items()):
        print(f"  {folder:60s} {n:6d}")

    # Formatos presentes
    print("\nFormatos:", dict(Counter(f.suffix.lower() for f in files)))

    # Tamaño de ejemplo
    if files:
        try:
            from PIL import Image
            with Image.open(files[0]) as img:
                print(f"\nEjemplo: {files[0].name} -> tamaño {img.size}, modo {img.mode}")
        except ImportError:
            print("\nInstala pillow para ver el tamaño de las imágenes: pip install pillow")


if __name__ == "__main__":
    download_images()
    inspect_images()