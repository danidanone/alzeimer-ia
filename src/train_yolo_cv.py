"""Preparación y entrenamiento reproducible de YOLO para clasificación de MRI.

El flujo evita que el test influya en la elección del modelo:

1. Se reserva un 30 % estratificado como ``test`` final.
2. El 70 % restante se divide con StratifiedKFold (5 folds por defecto).
3. Cada fold contiene sus carpetas ``train/<clase>`` y ``val/<clase>``, que
   es el formato de clasificación que espera Ultralytics YOLO.

Las imágenes no se duplican: en Windows se crean enlaces duros al dataset
limpio. Si el sistema de archivos no los admite, se copian y el script lo
indica al terminar.

Uso:
    python -m src.train_yolo_cv --prepare-only
    python -m src.train_yolo_cv --train --epochs 30 --batch 16
    python -m src.train_yolo_cv --evaluate-test models/ruta/al/best.pt

El comando ``--train`` informa de la validación cruzada; no toca el test
reservado. Evalúalo una sola vez, cuando hayas fijado el modelo final.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import (
    IMAGE_EXTENSIONS,
    IMAGES_VALID,
    N_SPLITS,
    RANDOM_STATE,
    TEST_SIZE,
    YOLO_DATA_DIR,
    YOLO_MODEL,
    YOLO_REPORTS_DIR,
)


def build_index(images_dir: Path = IMAGES_VALID) -> pd.DataFrame:
    """Devuelve una fila por MRI limpia con su clase y ruta relativa."""
    if not images_dir.exists():
        raise FileNotFoundError(
            f"No existe el dataset limpio: {images_dir}. Ejecuta antes `python main.py --apply`."
        )

    # Kaggle entrega este dataset bajo ``combined_images``. Conservamos la
    # compatibilidad con un directorio que contenga directamente las clases.
    class_root = images_dir / "combined_images"
    if not class_root.is_dir():
        class_root = images_dir

    rows: list[dict[str, str]] = []
    for class_dir in sorted(path for path in class_root.iterdir() if path.is_dir()):
        for image in sorted(class_dir.rglob("*")):
            if image.is_file() and image.suffix.lower() in IMAGE_EXTENSIONS:
                rows.append({
                    "source": str(image.resolve()),
                    "relative_path": image.relative_to(class_root).as_posix(),
                    "label": class_dir.name,
                })

    if not rows:
        raise ValueError(f"No se encontraron imágenes en {images_dir}.")
    return pd.DataFrame(rows)


def make_split_manifest(index: pd.DataFrame, test_size: float, n_splits: int,
                        random_state: int) -> pd.DataFrame:
    """Asigna test estratificado y folds estratificados solo al desarrollo."""
    if not 0 < test_size < 1:
        raise ValueError("test_size debe estar entre 0 y 1.")

    labels = index["label"]
    _, test_indices = train_test_split(
        index.index, test_size=test_size, stratify=labels, random_state=random_state,
    )
    manifest = index.copy()
    manifest["partition"] = "development"
    manifest.loc[test_indices, "partition"] = "test"
    manifest["fold"] = pd.NA

    development = manifest[manifest["partition"] == "development"]
    smallest_class = int(development["label"].value_counts().min())
    if smallest_class < n_splits:
        raise ValueError(
            f"La clase menos frecuente del desarrollo tiene {smallest_class} imágenes; "
            f"no permite {n_splits} folds estratificados."
        )

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for fold, (_, validation_positions) in enumerate(
        splitter.split(development, development["label"]), start=1
    ):
        validation_indices = development.index.take(validation_positions)
        manifest.loc[validation_indices, "fold"] = fold

    return manifest


def _link_or_copy(source: Path, destination: Path) -> bool:
    """Crea un enlace duro y devuelve True; usa copia como alternativa."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
        return True
    except OSError:
        shutil.copy2(source, destination)
        return False


def materialize_splits(manifest: pd.DataFrame, output_dir: Path, n_splits: int,
                       overwrite: bool = False) -> dict[str, int]:
    """Materializa el formato de carpetas que espera YOLO sin tocar el origen."""
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"Ya existe {output_dir}. Usa --overwrite para regenerar los splits."
            )
        shutil.rmtree(output_dir)

    stats = {"hardlinks": 0, "copies": 0}
    metadata_dir = output_dir / "metadata"
    metadata_dir.mkdir(parents=True)
    manifest.to_csv(metadata_dir / "split_manifest.csv", index=False)

    # Test queda fuera de todos los folds y solo se usa para la evaluación final.
    # Ultralytics exige una carpeta ``train`` aunque se valide con split="test";
    # esta vista del desarrollo solo declara las clases y nunca se usa para
    # ajustar ni para calcular la métrica de test.
    for row in manifest[manifest["partition"] == "test"].itertuples(index=False):
        destination = output_dir / "holdout" / "test" / row.label / Path(row.relative_path).name
        stats["hardlinks" if _link_or_copy(Path(row.source), destination) else "copies"] += 1

    development = manifest[manifest["partition"] == "development"]
    for row in development.itertuples(index=False):
        destination = output_dir / "holdout" / "train" / row.label / Path(row.relative_path).name
        stats["hardlinks" if _link_or_copy(Path(row.source), destination) else "copies"] += 1

    for fold in range(1, n_splits + 1):
        fold_dir = output_dir / "folds" / f"fold_{fold:02d}"
        validation = development[development["fold"] == fold]
        training = development[development["fold"] != fold]
        for split_name, split_rows in (("train", training), ("val", validation)):
            for row in split_rows.itertuples(index=False):
                destination = fold_dir / split_name / row.label / Path(row.relative_path).name
                stats["hardlinks" if _link_or_copy(Path(row.source), destination) else "copies"] += 1

    summary = (
        manifest.groupby(["partition", "label"], as_index=False)
        .size().rename(columns={"size": "images"})
    )
    summary.to_csv(metadata_dir / "class_distribution.csv", index=False)
    return stats


def prepare_splits(output_dir: Path = YOLO_DATA_DIR, test_size: float = TEST_SIZE,
                   n_splits: int = N_SPLITS, random_state: int = RANDOM_STATE,
                   overwrite: bool = False) -> pd.DataFrame:
    """Construye índice, manifiesto y estructura de carpetas para YOLO."""
    index = build_index()
    manifest = make_split_manifest(index, test_size, n_splits, random_state)
    stats = materialize_splits(manifest, output_dir, n_splits, overwrite)
    distribution = manifest.groupby(["partition", "label"]).size().unstack(fill_value=0)
    print("\nDistribución estratificada:")
    print(distribution.to_string())
    print(f"\nSplits creados en: {output_dir}")
    print(f"Enlaces duros: {stats['hardlinks']} | Copias de reserva: {stats['copies']}")
    return manifest


def prepare_final_dataset(data_dir: Path = YOLO_DATA_DIR) -> None:
    """Crea train/val como vistas del mismo 70 % para el ajuste final fijo."""
    manifest_path = data_dir / "metadata" / "split_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"No existe el manifiesto de splits: {manifest_path}")
    manifest = pd.read_csv(manifest_path)
    development = manifest[manifest["partition"].eq("development")]
    for split_name in ("train", "val"):
        for row in development.itertuples(index=False):
            destination = data_dir / "final" / split_name / row.label / Path(row.relative_path).name
            if not destination.exists():
                _link_or_copy(Path(row.source), destination)


def _metrics_dict(metrics: Any) -> dict[str, float]:
    """Convierte las métricas de Ultralytics a valores serializables."""
    values = getattr(metrics, "results_dict", {}) or {}
    result: dict[str, float] = {}
    for key, value in values.items():
        try:
            result[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    if not result and hasattr(metrics, "top1"):
        result["metrics/accuracy_top1"] = float(metrics.top1)
    return result


def train_cross_validation(data_dir: Path, model_name: str, epochs: int, imgsz: int,
                           batch: int, device: str | None, n_splits: int) -> pd.DataFrame:
    """Entrena una instancia nueva de YOLO por fold y guarda sus métricas."""
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise SystemExit("Falta ultralytics. Ejecuta `pip install -r requirements.txt`.") from error

    YOLO_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for fold in range(1, n_splits + 1):
        fold_dir = data_dir / "folds" / f"fold_{fold:02d}"
        if not fold_dir.exists():
            raise FileNotFoundError(f"No existe {fold_dir}. Ejecuta primero --prepare-only.")
        print(f"\n=== Fold {fold}/{n_splits} ===")
        model = YOLO(model_name)
        train_args: dict[str, Any] = {
            "data": str(fold_dir), "epochs": epochs, "imgsz": imgsz, "batch": batch,
            "project": str(YOLO_REPORTS_DIR / "runs"), "name": f"fold_{fold:02d}",
            "exist_ok": False, "seed": RANDOM_STATE + fold,
        }
        if device:
            train_args["device"] = device
        model.train(**train_args)
        best = YOLO_REPORTS_DIR / "runs" / f"fold_{fold:02d}" / "weights" / "best.pt"
        metrics = YOLO(str(best)).val(data=str(fold_dir), split="val", imgsz=imgsz, batch=batch)
        rows.append({"fold": fold, "checkpoint": str(best), **_metrics_dict(metrics)})

    results = pd.DataFrame(rows)
    results.to_csv(YOLO_REPORTS_DIR / "cross_validation_metrics.csv", index=False)
    numeric = results.select_dtypes(include="number").drop(columns="fold", errors="ignore")
    if not numeric.empty:
        print("\nMedia y desviación estándar de validación:")
        print(pd.DataFrame({"mean": numeric.mean(), "std": numeric.std(ddof=1)}).round(4).to_string())
    return results


def evaluate_holdout(checkpoint: Path, data_dir: Path, imgsz: int, batch: int,
                     device: str | None) -> dict[str, float]:
    """Evalúa una vez un checkpoint fijado sobre el 30 % reservado."""
    if not checkpoint.is_file():
        raise FileNotFoundError(f"No existe el checkpoint: {checkpoint}")
    holdout_dir = data_dir / "holdout"
    if not holdout_dir.exists():
        raise FileNotFoundError("No existe el holdout. Ejecuta primero --prepare-only.")
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise SystemExit("Falta ultralytics. Ejecuta `pip install -r requirements.txt`.") from error

    args: dict[str, Any] = {"data": str(holdout_dir), "split": "test", "imgsz": imgsz, "batch": batch}
    if device:
        args["device"] = device
    metrics = YOLO(str(checkpoint)).val(**args)
    result = _metrics_dict(metrics)
    YOLO_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (YOLO_REPORTS_DIR / "holdout_metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
    return result


def train_final_model(data_dir: Path, model_name: str, epochs: int, imgsz: int,
                      batch: int, device: str | None) -> Path:
    """Entrena con todo el desarrollo; el holdout no participa en el ajuste."""
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise SystemExit("Falta ultralytics. Ejecuta `pip install -r requirements.txt`.") from error

    final_data = data_dir / "final"
    prepare_final_dataset(data_dir)
    train_dir = final_data / "train"
    val_dir = final_data / "val"
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise FileNotFoundError(f"No existe el dataset final de desarrollo: {final_data}")

    # Ultralytics necesita una carpeta val durante el entrenamiento. Aquí val
    # es una segunda vista del propio desarrollo solo para seguimiento; el
    # checkpoint final se toma de last.pt con épocas fijas, sin elegirlo por
    # métricas y sin consultar el holdout hasta terminar.
    model = YOLO(model_name)
    train_args: dict[str, Any] = {
        "data": str(final_data), "epochs": epochs, "imgsz": imgsz, "batch": batch,
        "project": str(YOLO_REPORTS_DIR / "runs"), "name": "final_model",
        "exist_ok": True, "seed": RANDOM_STATE, "val": True,
    }
    if device:
        train_args["device"] = device
    model.train(**train_args)
    checkpoint = YOLO_REPORTS_DIR / "runs" / "final_model" / "weights" / "last.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"No se generó el checkpoint final: {checkpoint}")
    print(f"\nCheckpoint final (última época): {checkpoint}")
    return checkpoint


def analyze_cv_classes(data_dir: Path, runs_dir: Path, output_dir: Path,
                       device: str | None, n_splits: int) -> None:
    """Calcula métricas por clase sobre la validación propia de cada fold."""
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise SystemExit("Falta ultralytics. Ejecuta `pip install -r requirements.txt`.") from error

    manifest_path = data_dir / "metadata" / "split_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"No existe el manifiesto de splits: {manifest_path}")
    manifest = pd.read_csv(manifest_path)
    classes = sorted(manifest["label"].unique().tolist())
    class_to_id = {name: index for index, name in enumerate(classes)}
    summary_rows: list[dict[str, Any]] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    for fold in range(1, n_splits + 1):
        run_name = f"fold_{fold:02d}-2" if fold in (1, 2) else f"fold_{fold:02d}"
        checkpoint = runs_dir / run_name / "weights" / "best.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"No existe el checkpoint completo esperado: {checkpoint}")

        validation = manifest[
            manifest["partition"].eq("development") & manifest["fold"].eq(fold)
        ]
        y_true: list[int] = []
        y_pred: list[int] = []
        model = YOLO(str(checkpoint))
        rows = list(validation.itertuples(index=False))
        predictions = model.predict(
            source=[row.source for row in rows], device=device or "cpu", imgsz=224,
            batch=32, stream=True, verbose=False,
        )
        for row, result in zip(rows, predictions):
            y_true.append(class_to_id[row.label])
            y_pred.append(int(result.probs.top1))

        matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
        report = classification_report(
            y_true, y_pred, labels=list(range(len(classes))), target_names=classes,
            output_dict=True, zero_division=0,
        )
        fold_dir = output_dir / run_name
        fold_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(matrix, index=classes, columns=classes).to_csv(
            fold_dir / "confusion_matrix.csv", index_label="actual"
        )
        per_class_rows = {name: values for name, values in report.items() if isinstance(values, dict)}
        per_class = pd.DataFrame.from_dict(per_class_rows, orient="index")
        per_class.loc["accuracy", "precision"] = report["accuracy"]
        per_class.to_csv(fold_dir / "classification_report.csv", index_label="class")
        for class_name in classes:
            summary_rows.append({
                "fold": fold, "run": run_name, "class": class_name,
                "support": int(report[class_name]["support"]),
                "precision": report[class_name]["precision"],
                "recall": report[class_name]["recall"],
                "f1_score": report[class_name]["f1-score"],
            })
        print(f"Fold {fold}: exactitud {sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true):.4f}")

    detailed = pd.DataFrame(summary_rows)
    detailed.to_csv(output_dir / "per_class_metrics_by_fold.csv", index=False)
    aggregate = detailed.groupby("class")[["precision", "recall", "f1_score"]].agg(["mean", "std"])
    aggregate.to_csv(output_dir / "per_class_metrics_summary.csv")
    print("\nResumen por clase (media ± desviación entre folds):")
    print(aggregate.round(4).to_string())
    print(f"\nInformes y matrices guardados en: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true", help="solo crea los splits")
    parser.add_argument("--train", action="store_true", help="entrena los folds de validación cruzada")
    parser.add_argument("--evaluate-test", type=Path, metavar="CHECKPOINT",
                        help="evalúa una sola vez este checkpoint sobre el 30 %% reservado")
    parser.add_argument("--analyze-cv", action="store_true",
                        help="calcula matriz de confusión y métricas por clase en los 5 folds")
    parser.add_argument("--train-final", action="store_true",
                        help="entrena el modelo final con todo el 70 %% de desarrollo")
    parser.add_argument("--overwrite", action="store_true", help="regenera los splits existentes")
    parser.add_argument("--folds", type=int, default=N_SPLITS)
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument("--model", default=YOLO_MODEL)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="p. ej. 0 para GPU o cpu")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.folds < 2:
        raise SystemExit("--folds debe ser al menos 2.")

    # Entrenar o evaluar reutiliza los splits ya creados. Solo se regeneran
    # explícitamente con --prepare-only --overwrite, para no alterar por
    # accidente el experimento reproducible que ya se está ejecutando.
    must_prepare = args.prepare_only or (
        not YOLO_DATA_DIR.exists() and not args.evaluate_test and not args.train_final
    )
    if must_prepare:
        prepare_splits(
            test_size=args.test_size, n_splits=args.folds, overwrite=args.overwrite,
        )
    elif args.overwrite:
        prepare_splits(
            test_size=args.test_size, n_splits=args.folds, overwrite=True,
        )
    if args.train:
        train_cross_validation(
            YOLO_DATA_DIR, args.model, args.epochs, args.imgsz, args.batch, args.device, args.folds,
        )
    if args.train_final:
        final_checkpoint = train_final_model(
            YOLO_DATA_DIR, args.model, args.epochs, args.imgsz, args.batch, args.device,
        )
        evaluate_holdout(final_checkpoint, YOLO_DATA_DIR, args.imgsz, args.batch, args.device)
    if args.evaluate_test:
        evaluate_holdout(args.evaluate_test, YOLO_DATA_DIR, args.imgsz, args.batch, args.device)
    if args.analyze_cv:
        analyze_cv_classes(
            YOLO_DATA_DIR, YOLO_REPORTS_DIR / "runs", YOLO_REPORTS_DIR / "class_analysis",
            args.device, args.folds,
        )
