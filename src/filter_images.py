"""
Filtrado de imágenes MRI: deja solo las originales y válidas.

Motivos de descarte (se asigna el primero que se cumpla, en este orden):
  corrupta          no se puede abrir
  coloreada         tiene color (mapas de color, tintes); las MRI deben ser en gris
  invertida         negativo: fondo claro en lugar de oscuro
  fondo_alterado    el fondo no es negro (brillo/contraste editados, rotaciones con relleno)
  tam_raro          resolución distinta a la del grueso del dataset
  rotada            el eje principal del cerebro está inclinado (típico de data augmentation)
  orientacion_rara  boca abajo o girada 90º respecto a la plantilla media del dataset
  nombre_aumentada  el nombre del archivo marca que es aumentada (p. ej. 'aug_9891_mildDem644.jpg')
  duplicada         copia casi idéntica de otra a resolución completa (incluye versiones volteadas
                    o con otro brillo). Cortes distintos del MISMO cerebro NO cuentan como copia.

Uso:
    python -m src.filter_images             # analiza y genera informe; no copia nada
    python -m src.filter_images --apply     # además copia las válidas a data/interim/images_valid
    python -m src.filter_images --recompute # fuerza recalcular las características (lento)

Los umbrales están en src/config.py. Las características se guardan en caché, así que
ajustar umbrales y volver a ejecutar tarda segundos.
"""
from __future__ import annotations

import argparse
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.config import (
    AUG_DISCARD_PATTERN, AUG_NAME_PATTERN, BACKGROUND_MAX, BORDER_BRIGHT_MAX, CANONICAL_SIZE,
    COLOR_DIFF_MAX, DUP_CANDIDATE_CORR, DUP_CORRELATION, FILTER_REPORTS, IMAGE_EXTENSIONS, IMAGES_RAW, IMAGES_VALID, MAX_TILT_DEG,
    MIN_ECCENTRICITY, MIN_SIZE_SHARE, N_WORKERS, ORIENT_MARGIN, RANDOM_STATE, THUMB_SIZE,
)

try:
    from tqdm import tqdm
except ImportError:  # tqdm es opcional
    def tqdm(it, **_):
        return it

REASONS = ["corrupta", "coloreada", "invertida", "fondo_alterado", "tam_raro",
           "rotada", "orientacion_rara", "nombre_aumentada", "duplicada"]


# ----------------------------------------------------------------------------
# 1. Características por imagen
# ----------------------------------------------------------------------------
def _analyze_one(job: tuple[str, str]) -> tuple[dict, np.ndarray]:
    rel, path = job
    s = THUMB_SIZE
    row = {"ruta_rel": rel, "corrupta": False, "error": ""}
    try:
        with Image.open(path) as img:
            img.load()
            row["modo"] = img.mode
            row["ancho"], row["alto"] = img.size
            rgb = np.asarray(img.convert("RGB"), dtype=np.int16)
            thumb = np.asarray(img.convert("L").resize((s, s), Image.BILINEAR),
                               dtype=np.uint8).ravel()
    except Exception as e:  # imagen rota o formato no soportado
        row.update(corrupta=True, error=str(e)[:80])
        return row, np.zeros(s * s, np.uint8)

    # Color: diferencia media entre canales (0 en una imagen realmente en gris)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    row["dif_color"] = float((np.abs(r - g).mean() + np.abs(g - b).mean()
                              + np.abs(r - b).mean()) / 3)

    # Fondo vs centro: en una MRI normal el marco exterior es oscuro
    gris = rgb.mean(axis=2).astype(np.float32)
    h, w = gris.shape
    k = max(2, int(0.06 * min(h, w)))
    borde = np.concatenate([gris[:k].ravel(), gris[-k:].ravel(),
                            gris[k:-k, :k].ravel(), gris[k:-k, -k:].ravel()])
    centro = gris[h // 3: 2 * h // 3, w // 3: 2 * w // 3]
    row["borde_med"] = float(np.median(borde))
    row["centro_med"] = float(np.median(centro))
    row["brillo"] = float(gris.mean())

    # Inclinación del eje principal del cerebro (momentos de la máscara)
    mask = gris > max(15.0, 0.15 * float(gris.max()))
    row["frac_cerebro"] = float(mask.mean())
    tilt, ecc = np.nan, np.nan
    ys, xs = np.nonzero(mask)
    if len(xs) > 100:
        x, y = xs - xs.mean(), ys - ys.mean()
        mu20, mu02, mu11 = (x * x).mean(), (y * y).mean(), (x * y).mean()
        d = np.hypot((mu20 - mu02) / 2, mu11)
        l1, l2 = (mu20 + mu02) / 2 + d, (mu20 + mu02) / 2 - d
        theta = np.degrees(0.5 * np.arctan2(2 * mu11, mu20 - mu02))
        tilt = abs((theta + 45) % 90 - 45)          # distancia al múltiplo de 90º más cercano
        ecc = float(np.sqrt(max(0.0, 1 - l2 / l1))) if l1 > 0 else 0.0
    row["tilt"], row["excentricidad"] = float(tilt), float(ecc)
    return row, thumb


def compute_features(recompute: bool = False) -> tuple[pd.DataFrame, np.ndarray]:
    FILTER_REPORTS.mkdir(parents=True, exist_ok=True)
    f_csv, f_npy = FILTER_REPORTS / "features.csv", FILTER_REPORTS / "thumbs.npy"
    if f_csv.exists() and f_npy.exists() and not recompute:
        print("Reutilizo las características en caché (usa --recompute para rehacerlas).")
        return pd.read_csv(f_csv), np.load(f_npy)

    files = sorted(p for p in IMAGES_RAW.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not files:
        raise SystemExit(f"No hay imágenes en {IMAGES_RAW}")
    jobs = [(p.relative_to(IMAGES_RAW).as_posix(), str(p)) for p in files]
    print(f"Analizando {len(jobs)} imágenes...")
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        results = list(tqdm(ex.map(_analyze_one, jobs, chunksize=64), total=len(jobs)))

    df = pd.DataFrame([r for r, _ in results])
    thumbs = np.stack([t for _, t in results])
    df["clase"] = [Path(r).parent.name for r in df["ruta_rel"]]
    df.to_csv(f_csv, index=False)
    np.save(f_npy, thumbs)
    return df, thumbs


# ----------------------------------------------------------------------------
# 2. Reglas simples
# ----------------------------------------------------------------------------
def apply_simple_rules(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["corrupta"] = df["corrupta"].astype(bool)
    df["coloreada"] = df["dif_color"] > COLOR_DIFF_MAX
    df["invertida"] = (df["borde_med"] > BORDER_BRIGHT_MAX) | (df["borde_med"] > df["centro_med"])
    df["fondo_alterado"] = df["borde_med"] > BACKGROUND_MAX

    size = df["alto"].astype("Int64").astype(str) + "x" + df["ancho"].astype("Int64").astype(str)
    if CANONICAL_SIZE:
        df["tam_raro"] = size != f"{CANONICAL_SIZE[0]}x{CANONICAL_SIZE[1]}"
    else:
        df["tam_raro"] = size.map(size.value_counts(normalize=True)) < MIN_SIZE_SHARE
    df["tam_raro"] &= ~df["corrupta"]

    df["rotada"] = (df["tilt"] > MAX_TILT_DEG) & (df["excentricidad"] > MIN_ECCENTRICITY)

    # El dataset marca en el nombre sus imágenes aumentadas ("aug_<nº>_<original>"): señal explícita
    # que atrapa las aumentadas que ninguna medida detecta (pequeños giros, zoom, desplazamientos...).
    if AUG_DISCARD_PATTERN:
        df["nombre_aumentada"] = df["ruta_rel"].str.contains(AUG_DISCARD_PATTERN, case=False, regex=True)
    else:
        df["nombre_aumentada"] = False
    return df


# ----------------------------------------------------------------------------
# 3. Orientación frente a una plantilla media (detecta boca abajo / girada 90º)
# ----------------------------------------------------------------------------
def _normalize(x: np.ndarray) -> np.ndarray:
    """Filas centradas y de norma 1: el producto escalar es la correlación de Pearson."""
    x = x.astype(np.float32)
    x -= x.mean(axis=1, keepdims=True)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-6
    return x


def check_orientation(df: pd.DataFrame, thumbs: np.ndarray) -> pd.DataFrame:
    s = THUMB_SIZE
    df["corr_plantilla"] = 0.0
    df["orientacion"] = "normal"
    base = ~df[["corrupta", "coloreada", "invertida", "fondo_alterado", "tam_raro", "rotada",
                  "nombre_aumentada"]].any(axis=1).to_numpy()
    if base.sum() < 50:
        print("Pocas imágenes limpias para construir la plantilla: omito la comprobación de orientación.")
        df["orientacion_rara"] = False
        return df

    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(np.flatnonzero(base), size=min(5000, int(base.sum())), replace=False)
    tpl = np.median(thumbs[idx].astype(np.float32), axis=0).reshape(s, s)   # mediana: robusta a minorías
    variants = {"normal": tpl, "boca_abajo": tpl[::-1, :],
                "rot90": np.rot90(tpl, 1), "rot270": np.rot90(tpl, 3)}
    T = _normalize(np.stack([v.ravel() for v in variants.values()]))
    C = _normalize(thumbs) @ T.T                         # (n, 4) correlaciones
    names = np.array(list(variants))
    best = C.argmax(axis=1)
    margin = C.max(axis=1) - C[:, 0]

    df["corr_plantilla"] = C[:, 0]
    df["orientacion"] = np.where((best != 0) & (margin > ORIENT_MARGIN), names[best], "normal")
    df["orientacion_rara"] = df["orientacion"] != "normal"
    return df


# ----------------------------------------------------------------------------
# 4. Duplicados: copias reales (no cortes distintos del mismo cerebro)
# ----------------------------------------------------------------------------
# Dos pasadas:
#   1ª (miniaturas 48x48, barata): busca parejas candidatas con correlación > DUP_CANDIDATE_CORR.
#      A esa resolución dos cortes contiguos del mismo cerebro son casi indistinguibles, así que
#      aquí solo se preseleccionan.
#   2ª (resolución completa): una copia real (idéntica, volteada o con otro brillo) da correlación
#      ~1.0; un corte vecino del mismo cerebro se queda en ~0.97-0.99. Solo se marca como duplicada
#      si supera DUP_CORRELATION.
def _gray_u8(rel: str) -> np.ndarray:
    with Image.open(IMAGES_RAW / rel) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


def _full_res_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson a resolución completa; mejor de: igual, espejo izquierda-derecha, espejo arriba-abajo."""
    if a.shape != b.shape:
        return float("nan")
    a = a.astype(np.float32).ravel()
    a -= a.mean()
    na = float(np.linalg.norm(a)) + 1e-6
    best = -1.0
    for v in (b, b[:, ::-1], b[::-1, :]):
        v = v.astype(np.float32).ravel()
        v -= v.mean()
        best = max(best, float(a @ v) / (na * (float(np.linalg.norm(v)) + 1e-6)))
    return best


def find_duplicates(df: pd.DataFrame, thumbs: np.ndarray) -> pd.DataFrame:
    s = THUMB_SIZE
    df["duplicada"], df["duplicado_de"], df["duplicado_corr"] = False, "", np.nan
    cand = np.flatnonzero(~df[REASONS[:-1]].any(axis=1).to_numpy())   # todo salvo "duplicada"
    n = len(cand)
    if n < 2:
        return df

    # --- 1ª pasada: parejas candidatas con miniaturas ---
    Z = _normalize(thumbs[cand])
    A = Z.reshape(n, s, s)
    pairs: set[tuple[int, int]] = set()
    CH = 512
    # variante 0: igual; 1: espejo izquierda-derecha; 2: espejo arriba-abajo
    for mode in range(3):
        V = Z if mode == 0 else np.ascontiguousarray(
            A[:, :, ::-1] if mode == 1 else A[:, ::-1, :]).reshape(n, -1)
        for i0 in range(0, n, CH):
            S = Z[i0:i0 + CH] @ V[i0:].T                       # solo triángulo superior
            r, c = np.nonzero(S > DUP_CANDIDATE_CORR)
            keep = c > r
            pairs.update(zip((r[keep] + i0).tolist(), (c[keep] + i0).tolist()))
        del V
    if not pairs:
        return df

    # --- 2ª pasada: verificación a resolución completa ---
    sub = df.iloc[cand]
    rel = sub["ruta_rel"].to_numpy()
    pair_list = sorted(pairs)
    needed = sorted({k for p in pair_list for k in p})
    print(f"Duplicados: {len(pair_list)} parejas candidatas (miniaturas); "
          f"verificando a resolución completa ({len(needed)} imágenes)...")
    with ThreadPoolExecutor() as ex:                            # PIL libera el GIL al decodificar
        imgs = dict(zip(needed, ex.map(lambda k: _gray_u8(str(rel[k])), needed)))
    corr_full = np.array([_full_res_corr(imgs[a], imgs[b]) for a, b in pair_list])
    del imgs

    bins = [-1, .95, .98, .99, .995, .998, .999, 1.0001]
    print("Correlación a resolución completa de las parejas candidatas "
          f"(umbral de copia = {DUP_CORRELATION}):")
    print(pd.cut(pd.Series(corr_full), bins).value_counts().sort_index().to_string())

    adj: dict[int, list[int]] = defaultdict(list)
    pair_corr: dict[tuple[int, int], float] = {}
    for (a, b), c in zip(pair_list, corr_full):
        if c > DUP_CORRELATION:
            adj[a].append(b)
            adj[b].append(a)
            pair_corr[(a, b)] = pair_corr[(b, a)] = float(c)

    # Se conserva una imagen por grupo, sin encadenar: un "líder" elimina solo a sus vecinos directos.
    # Dentro de un grupo no hay señal fiable para saber cuál es "la original", así que el desempate
    # es determinista: primero nombre/carpeta sin pinta de aumentada, luego orden alfabético.
    aug_name = sub["ruta_rel"].str.contains(AUG_NAME_PATTERN, case=False, regex=True).to_numpy()
    order = np.lexsort((sub["ruta_rel"].to_numpy(), aug_name))
    removed = np.zeros(n, bool)
    dup_of = np.full(n, -1)
    dup_corr = np.full(n, np.nan)
    for i in order:
        if removed[i]:
            continue
        for j in adj.get(i, ()):
            if not removed[j]:
                removed[j], dup_of[j], dup_corr[j] = True, i, pair_corr[(i, j)]

    idx = df.index[cand[removed]]
    df.loc[idx, "duplicada"] = True
    df.loc[idx, "duplicado_de"] = [rel[k] for k in dup_of[removed]]
    df.loc[idx, "duplicado_corr"] = dup_corr[removed]
    return df


# ----------------------------------------------------------------------------
# 5. Veredicto, informe y copia
# ----------------------------------------------------------------------------
def assign_reason(df: pd.DataFrame) -> pd.DataFrame:
    df["motivo"] = "valida"
    for r in reversed(REASONS):                 # el primero de la lista tiene prioridad
        df.loc[df[r].astype(bool), "motivo"] = r
    df["valida"] = df["motivo"] == "valida"
    return df


def contact_sheet(rels, out: Path, cols: int = 8, cell: int = 128) -> None:
    rels = list(rels)
    if not rels:
        return
    rows = -(-len(rels) // cols)
    sheet = Image.new("RGB", (cols * cell, rows * cell), (40, 40, 40))
    for k, rel in enumerate(rels):
        try:
            with Image.open(IMAGES_RAW / rel) as im:
                im = im.convert("RGB")
                im.thumbnail((cell - 4, cell - 4))
                sheet.paste(im, ((k % cols) * cell + 2, (k // cols) * cell + 2))
        except Exception:
            pass
    sheet.save(out, quality=90)


def write_samples(df: pd.DataFrame, n: int = 32) -> None:
    rng = np.random.default_rng(RANDOM_STATE)
    for motivo in ["valida"] + REASONS[1:]:
        sub = df[df["motivo"] == motivo]
        if sub.empty:
            continue
        sub = sub.iloc[rng.permutation(len(sub))[:n]]
        if motivo == "duplicada":   # pares: izquierda = descartada, derecha = conservada
            rels = [x for pair in zip(sub["ruta_rel"], sub["duplicado_de"]) for x in pair]
        else:
            rels = sub["ruta_rel"]
        contact_sheet(rels, FILTER_REPORTS / f"muestras_{motivo}.jpg")


def print_summary(df: pd.DataFrame) -> None:
    print("\n=== RESUMEN DEL FILTRADO ===")
    print(df["motivo"].value_counts().to_string())
    t = pd.DataFrame({"total": df.groupby("clase").size(),
                      "validas": df[df["valida"]].groupby("clase").size()}).fillna(0).astype(int)
    print("\nPor clase (comprueba que no queda muy desbalanceado):")
    print(t.to_string())


def run_filter(apply: bool = False, recompute: bool = False) -> pd.DataFrame:
    df, thumbs = compute_features(recompute)

    cols = ["dif_color", "borde_med", "centro_med", "tilt", "excentricidad"]
    print("\nDistribución de las medidas (para ajustar umbrales en src/config.py):")
    print(df[cols].describe(percentiles=[.01, .05, .5, .95, .99]).round(2).to_string())
    print("\nTamaños más frecuentes (alto x ancho):")
    print((df["alto"].astype("Int64").astype(str) + "x" + df["ancho"].astype("Int64").astype(str))
          .value_counts().head(5).to_string())

    df = apply_simple_rules(df)
    df = check_orientation(df, thumbs)
    df = find_duplicates(df, thumbs)
    df = assign_reason(df)

    df.to_csv(FILTER_REPORTS / "resultado.csv", index=False)
    write_samples(df)
    print_summary(df)
    print(f"\nInforme: {FILTER_REPORTS / 'resultado.csv'}")
    print(f"Hojas de muestras (revísalas a ojo): {FILTER_REPORTS}/muestras_*.jpg")

    if apply:
        if IMAGES_VALID.exists():
            shutil.rmtree(IMAGES_VALID)
        for rel in df.loc[df["valida"], "ruta_rel"]:
            dst = IMAGES_VALID / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(IMAGES_RAW / rel, dst)
        print(f"Copiadas {int(df['valida'].sum())} imágenes válidas a {IMAGES_VALID}")
    else:
        print("\nModo simulación: no se ha copiado nada. Revisa las muestras y ejecuta con --apply.")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--recompute", action="store_true")
    a = ap.parse_args()
    run_filter(apply=a.apply, recompute=a.recompute)