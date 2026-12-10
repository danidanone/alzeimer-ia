# Informe de resultados: clasificación de Alzheimer con YOLO

**Fecha:** 10 de diciembre de 2026

**Proyecto:** clasificación de imágenes cerebrales en cuatro categorías

**Modelo:** YOLO26n-cls, inicializado con pesos preentrenados de Ultralytics

## Resumen

Se preparó un flujo de clasificación con cuatro clases: `MildDemented`, `ModerateDemented`, `NonDemented` y `VeryMildDemented`. La evaluación cruzada estratificada de cinco folds se usó para observar la variación entre particiones del conjunto de desarrollo. Después se entrenó un modelo final con todo ese conjunto y se evaluó una sola vez en el 30 % reservado.

La exactitud top-1 del modelo final en el test reservado fue **94,32 %** (1.920 imágenes). El top-5 fue 100 %; como hay cuatro clases, top-1 es la medida más útil para interpretar este resultado.

## Datos y particiones

- **Fuente:** [Alzheimer's Multiclass Dataset (Equal and Augmented), Kaggle](https://www.kaggle.com/datasets/aryansinghal10/alzheimers-multiclass-dataset-equal-and-augmented).
- **Imágenes usadas:** 6.400, distribuidas en cuatro clases.
- **Test reservado:** 30 % (1.920 imágenes), separado antes de la validación cruzada y del entrenamiento final.
- **Desarrollo:** 70 % (4.480 imágenes).
- **Validación cruzada:** Stratified K-Fold de cinco folds sobre desarrollo. En cada fold se entrenó con 3.584 imágenes y se validó con 896.
- **Modelo final:** entrenado con las 4.480 imágenes de desarrollo durante 30 épocas.

La separación estratificó por clase a nivel de imagen. El dataset de origen contiene imágenes aumentadas y no se dispone de identificadores fiables de paciente para agrupar por sujeto. Por ello, no se puede descartar que imágenes relacionadas o variantes aumentadas queden en particiones distintas. El test mide el rendimiento sobre esta partición de imágenes; no demuestra generalización a pacientes nuevos.

## Procedimiento de entrenamiento

- Arquitectura: `yolo26n-cls.pt` (clasificación, cuatro clases).
- Tamaño de entrada: 224 × 224 píxeles.
- Batch: 16.
- Épocas: 30.
- Semilla del entrenamiento final: 42.
- Dispositivo: NVIDIA GeForce RTX 5060 Laptop GPU.
- Validación cruzada: cinco modelos independientes; semillas 43 a 47.
- Checkpoint final evaluado: [yolo26n-cls-final.pt](../artifacts/yolo26n-cls-final.pt), correspondiente a `last.pt` de la época 30.

Durante el entrenamiento final, Ultralytics mantuvo una carpeta `val` para registrar métricas de desarrollo. Esa carpeta contenía una segunda vista del conjunto de desarrollo, no el test reservado. Se utilizó el checkpoint de la última época fijada, sin elegirlo según el test. El test se consultó al terminar el entrenamiento.

## Resultados

### Validación cruzada en desarrollo

| Fold | Exactitud top-1 |
| ---: | ---: |
| 1 | 89,62 % |
| 2 | 90,74 % |
| 3 | 90,85 % |
| 4 | 89,84 % |
| 5 | 90,74 % |
| **Media ± desviación estándar muestral** | **90,36 % ± 0,58 puntos** |

La exactitud de cada fold se obtuvo del campo `accuracy` de su informe de clasificación. Para los folds 1 y 2 se conservaron los resultados de las ejecuciones repetidas al normalizar los nombres de sus carpetas a `fold_01` y `fold_02`.

| Clase | Precisión media CV | Recall medio CV | F1 medio CV |
| --- | ---: | ---: | ---: |
| MildDemented | 91,95 % | 87,24 % | 89,44 % |
| ModerateDemented | 98,00 % | 93,33 % | 95,27 % |
| NonDemented | 92,85 % | 92,46 % | 92,64 % |
| VeryMildDemented | 86,28 % | 88,52 % | 87,35 % |

Estas métricas por clase son promedios de los cinco folds de desarrollo; **no** son métricas por clase del test reservado.

### Evaluación final en el test reservado

| Métrica | Resultado |
| --- | ---: |
| Exactitud top-1 | **94,32 %** |
| Exactitud top-5 | 100,00 % |

La matriz de confusión siguiente procede de la única evaluación del checkpoint final sobre el test reservado:

![Matriz de confusión del test reservado](assets/test_confusion_matrix.png)

![Matriz de confusión normalizada del test reservado](assets/test_confusion_matrix_normalized.png)

## Conclusiones y límites

El modelo final obtuvo 94,32 % de exactitud top-1 en el test reservado de este experimento. Aunque los folds tienen resultados parecidos, todos se separaron a nivel de imagen. La posible presencia de imágenes aumentadas o relacionadas a ambos lados de la partición puede elevar la exactitud respecto a una evaluación con pacientes completamente independientes.

Este proyecto es experimental y educativo. Las etiquetas son categorías del dataset y la salida del modelo no constituye un diagnóstico ni debe usarse para tomar decisiones clínicas. Para evaluar generalización clínica haría falta un conjunto externo con pacientes identificados de forma anónima y particiones agrupadas por paciente.

## Reproducibilidad

El código y la configuración del proyecto están en el repositorio. Los datos no se incluyen; deben obtenerse desde la fuente y prepararse con el pipeline del proyecto. El checkpoint publicado se encuentra en `artifacts/yolo26n-cls-final.pt`. El archivo de pesos de partida `yolo26n-cls.pt` tampoco se incluye; Ultralytics lo descarga al entrenar si es necesario.
