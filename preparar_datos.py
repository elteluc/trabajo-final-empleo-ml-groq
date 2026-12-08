"""
Prepara tablas compactas para el buscador de empleo.
Fuente: STPS (datos.gob.mx) - Indicadores estratégicos e indicadores clave (ENOE/INEGI).

Uso:  python preparar_datos.py
Lee  : datos_fuente/*.csv      Escribe: datos_app/*.csv y datos_app/fuentes.json
"""
import json
import os
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SRC, OUT = "datos_fuente", "."
os.makedirs(OUT, exist_ok=True)

EDADES = ["15 a 24 años", "25 a 44 años", "45 a 64 años"]
PUNTO = {"Menos de 1 s.m.": 0.5, "1 salario mínimo": 1, "Más de 1 hasta 2 s.m.": 1.5,
         "Más de 2 hasta 3 s.m.": 2.5, "Más de 3 hasta 5 s.m.": 4, "Más de 5 hasta 10 s.m.": 7,
         "Más de 10 s.m.": 12}
ALTO3 = ["Más de 3 hasta 5 s.m.", "Más de 5 hasta 10 s.m.", "Más de 10 s.m."]
ALTO5 = ["Más de 5 hasta 10 s.m.", "Más de 10 s.m."]
NOMBRES = {"Queretaro": "Querétaro", "México": "Estado de México"}


def leer(nombre):
    df = pd.read_csv(f"{SRC}/{nombre}")
    col = "entidad_federativa"
    df[col] = df[col].replace(NOMBRES)
    df = df[~df[col].str.lower().isin(["nacional", "información no disponible"])]
    return df.rename(columns={col: "entidad"})


def ultimos_periodos(df, n=4):
    ps = sorted(df["periodo"].unique())[-n:]
    return df[df["periodo"].isin(ps)].copy(), ps


def etiqueta(p):
    p = str(int(p))
    return f"{p[:4]} T{(int(p[4:6]) - 1) // 3 + 1}"


def niveles(df):
    """Agrega las combinaciones sexo=Todos y grupo_edad=Todas."""
    d = df[df["sexo"].isin(["Hombre", "Mujer"])].copy()
    t = d.copy()
    t["sexo"] = "Todos"
    d2 = pd.concat([d, t])
    todas = d2.copy()
    todas["grupo_edad"] = "Todas"
    return pd.concat([d2[d2["grupo_edad"].isin(EDADES)], todas])


# ---------- ingresos ----------
n, per_ing = ultimos_periodos(leer("poblacion-ocupada-nivel-ingresos.csv"))
n = n[n["posicion_ocupacion"].isin(PUNTO)]
n = niveles(n)
n["punto"] = n["posicion_ocupacion"].map(PUNTO) * n["numero_personas"]
n["alto2"] = n["numero_personas"].where(n["posicion_ocupacion"].isin(["Más de 2 hasta 3 s.m."] + ALTO3), 0)
n["alto3"] = n["numero_personas"].where(n["posicion_ocupacion"].isin(ALTO3), 0)
n["alto5"] = n["numero_personas"].where(n["posicion_ocupacion"].isin(ALTO5), 0)
g = n.groupby(["entidad", "sexo", "grupo_edad"], as_index=False)[["numero_personas", "punto", "alto2", "alto3", "alto5"]].sum()
g["indice_sm"] = g["punto"] / g["numero_personas"]
g["pct_mas_2sm"] = 100 * g["alto2"] / g["numero_personas"]
g["pct_mas_3sm"] = 100 * g["alto3"] / g["numero_personas"]
g["pct_mas_5sm"] = 100 * g["alto5"] / g["numero_personas"]
g = g[["entidad", "sexo", "grupo_edad", "indice_sm", "pct_mas_2sm", "pct_mas_3sm", "pct_mas_5sm"]]

# ---------- formalidad ----------
f, _ = ultimos_periodos(leer("poblacion-ocupada-condicion-informalidad-jun26.csv"))
f = niveles(f)
f = f.pivot_table(index=["entidad", "sexo", "grupo_edad"], columns="condicion_informalidad",
                  values="numero_personas", aggfunc="sum", fill_value=0).reset_index()
f["ocupados"] = (f["Formal"] + f["Informal"]) / 4  # promedio por trimestre
f["pct_formal"] = 100 * f["Formal"] / (f["Formal"] + f["Informal"])
perfil = g.merge(f[["entidad", "sexo", "grupo_edad", "ocupados", "pct_formal"]],
                 on=["entidad", "sexo", "grupo_edad"], how="inner").round(2)
perfil.to_csv(f"{OUT}/app_perfil_estados.csv", index=False, encoding="utf-8")

# ---------- sectores ----------
a, per_sec = ultimos_periodos(leer("poblacion-ocupada-actividad-economica.csv"))
a = a[a["actividad_economica"] != "No Especificado"]
a = niveles(a)
s = a.groupby(["entidad", "sexo", "grupo_edad", "actividad_economica"], as_index=False)["numero_personas"].sum()
tot = s.groupby(["entidad", "sexo", "grupo_edad"])["numero_personas"].transform("sum")
s["pct_sector"] = 100 * s["numero_personas"] / tot
nac = s.groupby(["sexo", "grupo_edad", "actividad_economica"], as_index=False)["numero_personas"].sum()
nac["pct_nacional"] = 100 * nac["numero_personas"] / nac.groupby(["sexo", "grupo_edad"])["numero_personas"].transform("sum")
s = s.merge(nac[["sexo", "grupo_edad", "actividad_economica", "pct_nacional"]],
            on=["sexo", "grupo_edad", "actividad_economica"])
s["especializacion"] = s["pct_sector"] / s["pct_nacional"]
s = s.rename(columns={"actividad_economica": "sector", "numero_personas": "personas"})
s["personas"] = s["personas"] / 4  # promedio por trimestre
s = s.round(2)
s.to_csv(f"{OUT}/app_sectores.csv", index=False, encoding="utf-8")

# ---------- desocupación ----------
t = pd.read_csv(f"{SRC}/Tasa-desocupacion-2025.csv")
t["entidad"] = t["entidad_federativa"].replace(NOMBRES)
t = t[~t["entidad"].str.lower().eq("nacional")]
t["clave"] = t["periodo"] * 10 + t["trimestre"]
claves = sorted(t["clave"].unique())[-4:]
t = t[t["clave"].isin(claves)].copy()
t["sexo"] = t["sexo"].map({"Hombres": "Hombre", "Mujeres": "Mujer"})
d = t.groupby(["entidad", "sexo"], as_index=False)[["poblacion_desocupada_abierta", "poblacion_economicamente_activa"]].sum()
dt = d.groupby("entidad", as_index=False)[["poblacion_desocupada_abierta", "poblacion_economicamente_activa"]].sum()
dt["sexo"] = "Todos"
d = pd.concat([d, dt])
d["tasa_desocupacion"] = (100 * d["poblacion_desocupada_abierta"] / d["poblacion_economicamente_activa"]).round(2)
d[["entidad", "sexo", "tasa_desocupacion"]].to_csv(f"{OUT}/app_desocupacion.csv", index=False, encoding="utf-8")

c = claves[-1]
fuentes = {
    "ingresos_formalidad_sectores": f"{etiqueta(per_ing[0])} a {etiqueta(per_ing[-1])}",
    "desocupacion": f"{claves[0] // 10} T{claves[0] % 10} a {c // 10} T{c % 10}",
}
with open(f"{OUT}/app_fuentes.json", "w", encoding="utf-8") as fh:
    json.dump(fuentes, fh, ensure_ascii=False, indent=2)

print("perfil_estados:", perfil.shape, "| sectores:", s.shape, "| desocupacion:", d.shape)
print(fuentes)
print(perfil[(perfil.sexo == "Todos") & (perfil.grupo_edad == "Todas")].sort_values("indice_sm", ascending=False).head(6).to_string(index=False))
