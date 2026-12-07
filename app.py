"""App Streamlit: Predicción de empleo (datos.gob.mx) + recomendaciones con Groq API."""
import json
import os

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Empleo en México · ML + Groq", page_icon="💼", layout="wide")


@st.cache_resource
def cargar():
    modelo = joblib.load("modelo.pkl")
    with open("meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    return modelo, meta


modelo, meta = cargar()


def bonito(txt):
    """Nombre legible: sin guiones bajos y con la ñ en año."""
    return str(txt).replace("colocadostotal", "colocados total").replace("anio", "año").replace("_", " ")


PREFERIDOS = ["llama-3.3-70b", "llama-3.1-70b", "gpt-oss-120b", "qwen", "llama-3.1-8b", "gpt-oss-20b"]
EXCLUIR = ["whisper", "guard", "tts", "playai", "distil", "vision", "embed"]


def obtener_clave():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY")


@st.cache_data(ttl=3600, show_spinner=False)
def modelo_groq_activo(clave):
    from groq import Groq
    ids = [m.id for m in Groq(api_key=clave).models.list().data
           if getattr(m, "active", True) and not any(x in m.id.lower() for x in EXCLUIR)]
    for p in PREFERIDOS:
        for i in ids:
            if p in i.lower():
                return i
    return ids[0]


def recomendar(clave, entradas, pred, probs):
    from groq import Groq
    nombre = modelo_groq_activo(clave)
    datos = "\n".join(f"- {bonito(k)}: {v}" for k, v in entradas.items())
    prompt = (
        "Eres un analista de política laboral en México. Un modelo de machine learning entrenado con "
        "datos abiertos de datos.gob.mx (categoría Economía, tema empleo: Programa de Apoyo al Empleo, "
        "Movilidad laboral, STPS) analizó este escenario:\n"
        f"{datos}\n\nObjetivo del modelo: {bonito(meta['descripcion_objetivo'])}.\n"
        f"Predicción: {pred} (probabilidades: {probs}).\n\n"
        "Responde en español, breve y concreto, con estas secciones:\n"
        "1) Interpretación del resultado (2 líneas).\n"
        "2) Tres recomendaciones estratégicas para autoridades o empresas.\n"
        "3) Impacto social esperado en trabajadores y familias.\n"
        "4) Una advertencia sobre las limitaciones del modelo."
    )
    r = Groq(api_key=clave).chat.completions.create(
        model=nombre, temperature=0.4, max_tokens=700,
        messages=[{"role": "user", "content": prompt}],
    )
    return nombre, r.choices[0].message.content


st.title("💼 Predicción de colocación laboral en México")
st.caption("Datos abiertos de datos.gob.mx · Categoría Economía · scikit-learn + Groq API")

st.sidebar.header("Escenario a evaluar")
entradas = {}
for c in meta["campos"]:
    if c["tipo"] == "num":
        lo, hi, med = c["min"], c["max"], c["mediana"]
        if hi == lo:
            hi = lo + 1
        if float(lo).is_integer() and float(hi).is_integer():
            entradas[c["nombre"]] = st.sidebar.slider(bonito(c["nombre"]), int(lo), int(hi), int(round(med)))
        else:
            entradas[c["nombre"]] = st.sidebar.slider(bonito(c["nombre"]), float(lo), float(hi), float(med))
    else:
        idx = c["opciones"].index(c["moda"])
        entradas[c["nombre"]] = st.sidebar.selectbox(bonito(c["nombre"]), c["opciones"], index=idx)

fila = pd.DataFrame([entradas])
pred = str(modelo.predict(fila)[0])
proba = modelo.predict_proba(fila)[0]
probs = {str(k): round(float(v), 3) for k, v in zip(modelo.classes_, proba)}

c1, c2, c3 = st.columns(3)
c1.metric("Predicción", pred)
c2.metric("Confianza", f"{max(proba):.1%}")
c3.metric("Precisión del modelo", f"{meta['accuracy']:.1%}")
st.caption(f"Qué predice: {bonito(meta['descripcion_objetivo'])} · Modelo: {meta['modelo']} · {meta['n_filas']:,} registros")

g1, g2 = st.columns(2)
with g1:
    st.subheader("Probabilidad por clase")
    st.bar_chart(pd.Series(probs, name="probabilidad"))
with g2:
    st.subheader("Variables que más influyen")
    st.bar_chart(pd.Series({bonito(k): v for k, v in meta["importancias"].items()}).head(8))

st.divider()
st.subheader("🤖 Recomendaciones estratégicas e impacto social (Groq)")
clave = obtener_clave()
if not clave:
    st.warning("Falta GROQ_API_KEY en st.secrets (o variable de entorno).")
elif st.button("Generar recomendación", type="primary"):
    with st.spinner("Consultando Groq..."):
        try:
            nombre, texto = recomendar(clave, entradas, pred, probs)
            st.markdown(texto)
            st.caption(f"Modelo de Groq usado: {nombre}")
        except Exception as e:
            st.error(f"No se pudo consultar Groq: {e}")
