# Alzeimer IA

Proyecto experimental de clasificación de imágenes cerebrales en cuatro categorías del dataset de Alzheimer.

## Resultado del experimento

El modelo YOLO26n-cls final obtuvo **94,32 % de exactitud top-1** en un test reservado de 1.920 imágenes. El informe describe el reparto de datos, la validación cruzada, los resultados y sus limitaciones:

- [Informe de resultados](docs/informe_resultados.md)
- [Pesos del modelo final](artifacts/yolo26n-cls-final.pt)

Los datos de imágenes no se distribuyen en este repositorio. La fuente del dataset está enlazada en el informe. El modelo es experimental y no sirve para diagnosticar ni para tomar decisiones clínicas.
