from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# --- Carpetas del proyecto ---
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
YOLO_DATA_DIR = DATA_PROCESSED / "yolo_cls"
YOLO_REPORTS_DIR = REPORTS_DIR / "yolo_cv"

# --- Dataset de imágenes MRI ---
KAGGLE_IMAGES_DATASET = "aryansinghal10/alzheimers-multiclass-dataset-equal-and-augmented"
IMAGES_RAW = DATA_RAW / "images"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# --- Filtrado de imágenes (src/filter_images.py) ---
IMAGES_VALID = DATA_INTERIM / "images_valid"     # aquí se copian solo las originales válidas
FILTER_REPORTS = REPORTS_DIR / "image_filter"    # CSV, caché de características y hojas de muestras

THUMB_SIZE = 48              # lado de la miniatura usada para duplicados y orientación
N_WORKERS = None             # None = todos los núcleos

# Umbrales: el script imprime un resumen de cada medida; ajústalos mirando tus datos
COLOR_DIFF_MAX = 1.0         # dif. media entre canales RGB (0-255). Por encima => imagen coloreada
BORDER_BRIGHT_MAX = 110      # mediana del marco exterior (0-255). Por encima => fondo claro => negativo
BACKGROUND_MAX = 10          # mediana del marco exterior. Las originales tienen fondo negro (~0)
CANONICAL_SIZE = (208, 176)  # (alto, ancho) de las originales; None = tomar el mayoritario (no sirve aquí)
MIN_SIZE_SHARE = 0.05        # sin CANONICAL_SIZE: tamaños con menos del 5 % se consideran raros
MAX_TILT_DEG = 8.0           # inclinación máxima del eje principal del cerebro (grados)
MIN_ECCENTRICITY = 0.25      # por debajo el cerebro es casi redondo y el ángulo no es fiable
ORIENT_MARGIN = 0.05         # ventaja mínima de una orientación girada sobre la normal
DUP_CANDIDATE_CORR = 0.985   # 1ª pasada (miniaturas): correlación mínima para que una pareja sea candidata
DUP_CORRELATION = 0.998      # 2ª pasada (resolución completa): por encima => copia real. Cortes distintos
                             # del mismo cerebro dan ~0.97-0.99; las copias dan ~1.0 (hueco en 0.995-0.999)
AUG_NAME_PATTERN = r"aug|flip|rotat|invert|copy"   # solo desempata entre duplicadas, nunca descarta
AUG_DISCARD_PATTERN = r"(?:^|/)aug_"   # SÍ descarta: este dataset nombra "aug_<nº>_<original>" a sus aumentadas.
                                     # None = no filtrar por nombre

# --- Validación (src/validate_images.py) ---
# Nº de imágenes por clase del dataset original (6.400 en total): referencia para comprobar el filtrado
EXPECTED_PER_CLASS = {"MildDemented": 896, "ModerateDemented": 64, "NonDemented": 3200, "VeryMildDemented": 2240}

# --- General ---
RANDOM_STATE = 42

# --- Entrenamiento YOLO de clasificación (src/train_yolo_cv.py) ---
# El 30 % se reserva como test final; los 5 folds se generan exclusivamente
# dentro del 70 % de desarrollo.
TEST_SIZE = 0.30
N_SPLITS = 5
YOLO_MODEL = "yolo26n-cls.pt"
