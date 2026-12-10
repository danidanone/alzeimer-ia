"""
Validación del filtrado de imágenes: comprueba que el dataset limpio es el que esperas.

Lee reports/image_filter/resultado.csv (lo genera src/filter_images.py) y hace cuatro comprobaciones:
  1. Conteo         ¿las válidas por clase coinciden con el dataset original?
  2. Duplicadas     ¿lo marcado como duplicada son copias reales (correlación ~1) y no cortes
                    distintos del mismo cerebro (~0.97-0.99)? Se recalcula a resolución completa
                    con código independiente del filtro.
  3. Nombres        el prefijo "aug_" del nombre marca las aumentadas: ¿se cuela alguna como válida?
                    ¿se ha descartado alguna imagen con nombre de original?
  4. Sospechosas    válidas de Mild/Moderate con medidas fuera del rango de Non/VeryMild (orientativo).

Uso:
    python -m src.validate_images            # tras ejecutar el filtrado
También se ejecuta automáticamente desde main.py (omitir con --no-validate).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image

from src.config import EXPECTED_PER_CLASS, FILTER_REPORTS, IMAGES_RAW
from src.filter_images import contact_sheet

AUG_PREFIX = r"(?:^|/)aug_"        # así nombra este dataset a sus imágenes aumentadas
CLASES_REF = ["NonDemented", "VeryMildDemented"]
CLASES_SOSP = ["MildDemented", "ModerateDemented"]
MEDIDAS = ["tilt", "excentricidad", "brillo", "frac_cerebro",
           "borde_med", "centro_med", "dif_color", "corr_plantilla"]


def _read_results() -> pd.DataFrame:
    path = FILTER_REPORTS / "resultado.csv"
    if not path.exists():
        raise SystemExit(f"No existe {path}. Ejecuta antes el filtrado (python main.py).")
    return pd.read_csv(path, low_memory=False)


# ----------------------------------------------------------------------------
# 1. Conteo por clase
# ----------------------------------------------------------------------------
def check_counts(df: pd.DataFrame) -> bool:
    print("\n[1] Válidas por clase frente al dataset original")
    t = pd.DataFrame({"validas": df[df["valida"].astype(bool)].groupby("clase").size(),
                      "esperadas": pd.Series(EXPECTED_PER_CLASS)}).fillna(0).astype(int)
    t["diferencia"] = t["validas"] - t["esperadas"]
    t.loc["TOTAL"] = t.sum()
    print(t.to_string())
    ok = bool((t["diferencia"] == 0).all())
    print("OK: coincide con el dataset original." if ok else
          "REVISAR: no coincide. Sobran (+) = aumentadas que se cuelan; faltan (-) = originales descartadas.")
    return ok


# ----------------------------------------------------------------------------
# 2. Duplicadas: copias reales o cortes distintos del mismo cerebro
# ----------------------------------------------------------------------------
def _gris(rel: str) -> np.ndarray:
    with Image.open(IMAGES_RAW / rel) as im:
        return np.asarray(im.convert("L"), dtype=np.float32)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))


def _mejor_corr(rel_a: str, rel_b: str) -> float:
    a, b = _gris(rel_a), _gris(rel_b)
    if a.shape != b.shape:
        return float("nan")
    return max(_corr(a, b), _corr(a, b[:, ::-1]), _corr(a, b[::-1, :]))   # igual, espejo LR, espejo UD


def check_duplicates(df: pd.DataFrame) -> bool:
    print("\n[2] Duplicadas: ¿copias reales o cortes distintos del mismo cerebro?")
    dup = df[df["motivo"] == "duplicada"].reset_index(drop=True)
    if dup.empty:
        print("No hay duplicadas (todas las copias ya se descartaron por otro motivo).")
        return True
    dup["corr_completa"] = [_mejor_corr(a, b) for a, b in zip(dup["ruta_rel"], dup["duplicado_de"])]
    print(f"Correlación a resolución completa en {len(dup)} parejas (copias reales ≈ 1.0; "
          "cortes vecinos del mismo cerebro ≈ 0.97-0.99):")
    bins = [-1, .90, .95, .98, .99, .995, .999, 1.0001]
    print(pd.cut(dup["corr_completa"], bins).value_counts().sort_index().to_string())
    peor = float(dup["corr_completa"].min())
    peores = dup.nsmallest(16, "corr_completa")
    rels = [x for par in zip(peores["ruta_rel"], peores["duplicado_de"]) for x in par]
    out = FILTER_REPORTS / "validacion_duplicadas_menos_parecidas.jpg"
    contact_sheet(rels, out)
    print(f"Parejas menos parecidas (izquierda descartada, derecha conservada): {out}")
    ok = peor >= 0.995
    print("OK: todas las duplicadas son copias reales." if ok else
          f"REVISAR: la pareja menos parecida tiene correlación {peor:.4f}; mira la hoja.")
    return ok


# ----------------------------------------------------------------------------
# 3. Nombres: prefijo "aug_"
# ----------------------------------------------------------------------------
def check_names(df: pd.DataFrame) -> bool:
    print("\n[3] Nombre de archivo ('aug_' = aumentada según el dataset) frente al veredicto")
    df = df.assign(nombre_aug=df["ruta_rel"].str.contains(AUG_PREFIX, case=False, regex=True),
                   valida=df["valida"].astype(bool))
    print(pd.crosstab(df["motivo"], df["nombre_aug"], margins=True).to_string())

    n_aug_validas = int((df["valida"] & df["nombre_aug"]).sum())
    perdidas = df[~df["nombre_aug"] & ~df["valida"]]
    print(f"\nVálidas con 'aug_' en el nombre (debería ser 0): {n_aug_validas}")
    print(f"Descartadas SIN 'aug_' en el nombre: {len(perdidas)}")
    if len(perdidas):
        print(perdidas["motivo"].value_counts().to_string())
        perdidas.to_csv(FILTER_REPORTS / "validacion_descartadas_sin_aug.csv", index=False)
        out = FILTER_REPORTS / "validacion_descartadas_sin_aug.jpg"
        contact_sheet(perdidas["ruta_rel"].head(64), out)
        print(f"Lista: {FILTER_REPORTS / 'validacion_descartadas_sin_aug.csv'} | hoja (primeras 64): {out}")
        print("(Pueden ser originales descartadas por error o aumentadas sin prefijo: míralas a ojo.)")
    ok = n_aug_validas == 0
    print("OK: ninguna aumentada por nombre entre las válidas." if ok else
          "REVISAR: hay aumentadas entre las válidas; ¿está activo AUG_DISCARD_PATTERN en config.py?")
    return ok


# ----------------------------------------------------------------------------
# 4. Sospechosas: medidas fuera del rango de las originales verificadas
# ----------------------------------------------------------------------------
def check_suspects(df: pd.DataFrame) -> None:
    print("\n[4] Válidas de Mild/Moderate con medidas fuera del rango de Non/VeryMild (orientativo)")
    ok = df[df["valida"].astype(bool)]
    ref, sus = ok[ok["clase"].isin(CLASES_REF)], ok[ok["clase"].isin(CLASES_SOSP)]
    if ref.empty or sus.empty:
        print("Faltan imágenes de referencia o a revisar: omito esta comprobación.")
        return
    lo, hi = ref[MEDIDAS].quantile(0.001), ref[MEDIDAS].quantile(0.999)
    fuera = (sus[MEDIDAS] < lo) | (sus[MEDIDAS] > hi)
    print(pd.DataFrame({"ref_min": ref[MEDIDAS].min(), "ref_p0.1": lo, "ref_p99.9": hi,
                        "ref_max": ref[MEDIDAS].max(), "mild/moderate_fuera": fuera.sum()})
          .round(3).to_string())
    sosp = sus[fuera.any(axis=1)].copy()
    sosp["medidas_fuera"] = fuera[fuera.any(axis=1)].apply(lambda r: ",".join(r.index[r]), axis=1)
    print(f"\nCon alguna medida fuera de rango: {len(sosp)} de {len(sus)}")
    print("Ojo: una enfermedad más avanzada (más atrofia) también cambia estas medidas, así que "
          "fuera de rango no implica aumentada. Úsalo solo como pista.")
    if len(sosp):
        sosp.to_csv(FILTER_REPORTS / "validacion_sospechosas.csv", index=False)
        out = FILTER_REPORTS / "validacion_sospechosas.jpg"
        contact_sheet(sosp["ruta_rel"].head(64), out)
        print(f"Lista: {FILTER_REPORTS / 'validacion_sospechosas.csv'} | hoja (primeras 64): {out}")


# ----------------------------------------------------------------------------
def run_validation(df: pd.DataFrame | None = None) -> bool:
    print("=== VALIDACIÓN DEL FILTRADO ===")
    FILTER_REPORTS.mkdir(parents=True, exist_ok=True)
    df = _read_results() if df is None else df
    resultados = [check_counts(df), check_duplicates(df), check_names(df)]
    check_suspects(df)
    todo_ok = all(resultados)
    print("\n" + ("VALIDACIÓN SUPERADA: el dataset limpio es consistente." if todo_ok else
                  "VALIDACIÓN CON AVISOS: revisa los puntos marcados como REVISAR."))
    return todo_ok


if __name__ == "__main__":
    run_validation()
