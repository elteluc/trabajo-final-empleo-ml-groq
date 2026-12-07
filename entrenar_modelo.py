"""
Entrenamiento del modelo - Economía / Empleo (datos.gob.mx)

Uso:
    python entrenar_modelo.py datos/movilidad_laboral.csv --objetivo-suma colocados --nulos-cero --excluir cve_estado
    python entrenar_modelo.py datos/archivo.csv --objetivo NOMBRE_COLUMNA --excluir col1 col2

- Objetivo numérico  -> se convierte en dos clases (Alto / Bajo) usando la mediana.
- Objetivo de texto  -> se usa tal cual.
- Sin --objetivo     -> solo muestra las columnas.

Genera: modelo.pkl  y  meta.json  (los usa app.py)
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

MAX_CATEGORIAS = 40
MIN_FEATURES = 4
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def leer_csv(ruta):
    for enc in ("utf-8-sig", "utf-8", "latin-1", "cp1252"):
        try:
            return pd.read_csv(ruta, sep=None, engine="python", encoding=enc)
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
    sys.exit("No pude leer el CSV. Ábrelo en Excel y guárdalo como CSV UTF-8.")


def limpiar(df):
    df = df.copy()
    df.columns = [str(c).strip().replace(" ", "_") for c in df.columns]
    df = df.dropna(axis=1, how="all").drop_duplicates()
    df = df.loc[:, df.isna().mean() < 0.5]
    df = df.loc[:, [c for c in df.columns if df[c].nunique() < len(df) * 0.95 or df[c].dtype.kind in "fi"]]
    for c in df.columns:
        if df[c].dtype == object:
            limpio = df[c].astype(str).str.replace(",", "", regex=False).str.strip()
            conv = pd.to_numeric(limpio, errors="coerce")
            if conv.notna().mean() > 0.9:
                df[c] = conv
    return df


def construir_objetivo(df, col):
    y = df[col]
    if y.dtype.kind in "fi" and y.nunique() > 10:
        corte = float(y.median())
        etiqueta = np.where(y > corte, "Alto", "Bajo")
        desc = f"'{col}' Alto si es mayor a {corte:,.2f} (mediana), Bajo en otro caso"
        return pd.Series(etiqueta, index=df.index), desc, corte
    return y.astype(str), f"clases de la columna '{col}'", None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--objetivo", help="columna que quieres predecir")
    ap.add_argument("--excluir", nargs="*", default=[], help="columnas que NO deben usarse como entrada")
    ap.add_argument("--objetivo-suma", help="prefijo: suma todas las columnas que empiecen así y úsala como objetivo")
    ap.add_argument("--nulos-cero", action="store_true", help="rellena con 0 los vacíos de las columnas numéricas")
    a = ap.parse_args()

    df = leer_csv(a.csv)
    if a.nulos_cero:
        nums = df.select_dtypes("number").columns
        df[nums] = df[nums].fillna(0)
    df = limpiar(df)
    print(f"\nFilas: {len(df):,} | Columnas: {len(df.columns)}\n")
    print(df.dtypes.to_string(), "\n")

    if a.objetivo_suma:
        partes = [c for c in df.columns if c.startswith(a.objetivo_suma)]
        a.objetivo = f"{a.objetivo_suma}total"
        df[a.objetivo] = df[partes].sum(axis=1)
        a.excluir = list(a.excluir) + partes
        print(f"Objetivo creado: {a.objetivo} = suma de {partes}\n")

    if not a.objetivo:
        print("Elige una columna objetivo y vuelve a correr con --objetivo NOMBRE")
        return
    if a.objetivo not in df.columns:
        sys.exit(f"'{a.objetivo}' no existe. Columnas: {list(df.columns)}")

    df = df.dropna(subset=[a.objetivo])
    y, desc_objetivo, corte = construir_objetivo(df, a.objetivo)
    X = df.drop(columns=[a.objetivo] + [c for c in a.excluir if c in df.columns])

    X = X[[c for c in X.columns if X[c].dtype.kind in "fi" or X[c].nunique() <= MAX_CATEGORIAS]]
    if X.shape[1] < MIN_FEATURES:
        sys.exit(f"Solo quedaron {X.shape[1]} variables de entrada; se necesitan al menos {MIN_FEATURES}.")

    if df[a.objetivo].dtype.kind in "fi":
        for c in X.select_dtypes("number").columns:
            r = abs(df[c].corr(df[a.objetivo]))
            if r > 0.9:
                print(f"AVISO: '{c}' se parece demasiado al objetivo (corr={r:.2f}). Considera --excluir {c}")

    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    X[cat] = X[cat].astype(str)

    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]), cat),
    ])

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    candidatos = {
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "RandomForest profundo": RandomForestClassifier(n_estimators=500, min_samples_leaf=1, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
    }
    mejor, mejor_acc, mejor_nombre = None, -1, ""
    for nombre, clf in candidatos.items():
        pipe = Pipeline([("prep", prep), ("clf", clf)]).fit(X_tr, y_tr)
        acc = accuracy_score(y_te, pipe.predict(X_te))
        print(f"{nombre}: accuracy = {acc:.3f}")
        if acc > mejor_acc:
            mejor, mejor_acc, mejor_nombre = pipe, acc, nombre

    print(f"\nMejor modelo: {mejor_nombre} ({mejor_acc:.1%})")
    print(classification_report(y_te, mejor.predict(X_te)))
    if mejor_acc < 0.80:
        print("AVISO: accuracy < 80%. Prueba otro objetivo, otro --excluir o más limpieza.")

    campos = []
    for c in num:
        campos.append({"nombre": c, "tipo": "num", "min": float(X[c].min()), "max": float(X[c].max()),
                       "mediana": float(X[c].median())})
    for c in cat:
        vals = X[c].value_counts().index.tolist()
        campos.append({"nombre": c, "tipo": "cat", "opciones": sorted(vals), "moda": vals[0]})

    nombres = num + cat
    imp = dict(zip(nombres, getattr(mejor.named_steps["clf"], "feature_importances_", [0] * len(nombres))))
    meta = {
        "objetivo": a.objetivo,
        "descripcion_objetivo": desc_objetivo,
        "corte": corte,
        "clases": [str(c) for c in mejor.classes_],
        "accuracy": round(float(mejor_acc), 4),
        "modelo": mejor_nombre,
        "n_filas": int(len(df)),
        "campos": campos,
        "importancias": {k: float(v) for k, v in sorted(imp.items(), key=lambda t: -t[1])},
    }
    joblib.dump(mejor, "modelo.pkl")
    with open("meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("\nListo: modelo.pkl y meta.json guardados.")


if __name__ == "__main__":
    main()
