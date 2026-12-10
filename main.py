import argparse

from src.download_images import download_images, inspect_images
from src.filter_images import run_filter
from src.validate_images import run_validation


def run(apply: bool = False, recompute: bool = False, validate: bool = True) -> None:
    print("=== DESCARGA DE IMÁGENES ===")
    download_images()
    inspect_images()

    print("\n=== FILTRADO DE IMÁGENES ===")
    df = run_filter(apply=apply, recompute=recompute)

    if validate:
        print()
        run_validation(df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true",
                        help="copia las imágenes válidas a data/interim/images_valid")
    parser.add_argument("--recompute", action="store_true",
                        help="recalcula las características de las imágenes (lento)")
    parser.add_argument("--no-validate", action="store_true",
                        help="omite las comprobaciones de src/validate_images.py")
    args = parser.parse_args()
    run(apply=args.apply, recompute=args.recompute, validate=not args.no_validate)
