# Alzeimer IA

Proyecto experimental de clasificación de imágenes cerebrales en cuatro categorías del dataset de Alzheimer.

## Resultado

El modelo YOLO26n-cls final obtuvo **94,32 % de exactitud top-1** en el test reservado (1.920 imágenes).

En validación cruzada de cinco folds obtuvo un **90,36 % ± 0,58**.

**Aviso sobre los datos:** los folds y el test se separaron a nivel de imagen. El dataset contiene imágenes aumentadas y no ofrece identificadores fiables de paciente, así que los resultados no demuestran generalización a pacientes nuevos y puede existir fuga entre imágenes relacionadas.

![Matriz de confusión del test reservado](docs/assets/test_confusion_matrix.png)

Informe detallado: [docs/informe_resultados.md](docs/informe_resultados.md).

Pesos del modelo final: [artifacts/yolo26n-cls-final.pt](artifacts/yolo26n-cls-final.pt).

## Preparación y entrenamiento

Requiere Python y acceso a Kaggle para descargar el dataset. Ejecuta desde la raíz del proyecto:

```bash
pip install -r requirements.txt
python main.py --apply
python -m src.train_yolo_cv --prepare-only
python -m src.train_yolo_cv --train --epochs 30 --batch 16
python -m src.train_yolo_cv --analyze-cv
python -m src.train_yolo_cv --train-final
```

`--train-final` entrena con todo el 70 % de desarrollo y evalúa el 30 % reservado una sola vez. Los datos descargados y las ejecuciones de entrenamiento se guardan localmente y no se suben al repositorio.

## Licencia

Este proyecto y los pesos YOLO entrenados se publican bajo [GNU AGPL-3.0](LICENSE), coherente con la licencia de Ultralytics YOLO. El dataset se rige por los términos indicados por su [autor en Kaggle](https://www.kaggle.com/datasets/aryansinghal10/alzheimers-multiclass-dataset-equal-and-augmented); sus imágenes no se redistribuyen aquí.
