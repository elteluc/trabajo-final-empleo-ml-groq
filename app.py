"""App Streamlit: buscador de empleo con datos abiertos (STPS / INEGI, datos.gob.mx) + modelo ML + Groq."""
import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from empresas import afinidad, buscar_empresas, enlace_empresa, enlaces

st.set_page_config(page_title="Empleo en México · ML + Groq", page_icon="💼", layout="wide")

# ---------------------------------------------------------------- datos
@st.cache_resource
def cargar_modelo():
    with open("meta.json", encoding="utf-8") as f:
        return joblib.load("modelo.pkl"), json.load(f)


@st.cache_data
def cargar_datos():
    with open("app_fuentes.json", encoding="utf-8") as f:
        fuentes = json.load(f)
    return (pd.read_csv("app_perfil_estados.csv"), pd.read_csv("app_sectores.csv"),
            pd.read_csv("app_desocupacion.csv"), fuentes)


def bonito(txt):
    """Nombre legible: sin guiones bajos y con la ñ en año."""
    return str(txt).replace("colocadostotal", "colocados total").replace("anio", "año").replace("_", " ")


AREAS = {
    "Tecnología, finanzas, administración, derecho, contaduría o consultoría": "Servicios Profesionales, Financieros y Corporativos",
    "Salud, educación, psicología o trabajo social": "Servicios Sociales",
    "Industria, manufactura, ingeniería industrial o mecatrónica": "Industria Manufacturera",
    "Ventas, comercio, mercadotecnia o negocios": "Comercio",
    "Construcción, arquitectura o ingeniería civil": "Construcción",
    "Agricultura, agronomía, ganadería o pesca": "Agricultura, Ganadería, Silvicultura, Caza y Pesca",
    "Logística, transporte, telecomunicaciones o medios": "Transportes, Comunicaciones, Correo y Almacenamiento",
    "Turismo, gastronomía, hotelería o restaurantes": "Restaurantes y Servicios de Alojamiento",
    "Administración pública o gobierno": "Gobierno y Organismos Internacionales",
    "Energía, minería o electricidad": "Industria Extractiva y de la Electricidad",
    "Servicios personales, oficios o reparaciones": "Servicios Diversos",
}
CONSEJOS_SECTOR = {
    "Servicios Profesionales, Financieros y Corporativos": "Perfiles en LinkedIn y portales de empleo profesional, portafolio o proyectos publicados, bolsas de trabajo de colegios y cámaras profesionales.",
    "Servicios Sociales": "Convocatorias de instituciones públicas de salud y educación, bolsas de trabajo de hospitales, escuelas y asociaciones civiles.",
    "Industria Manufacturera": "Ferias de empleo del Servicio Nacional de Empleo, parques industriales de la región y áreas de reclutamiento de plantas.",
    "Comercio": "Portales generales de empleo, páginas de empleo de cadenas comerciales y ferias de empleo locales.",
    "Construcción": "Contacto directo con constructoras y despachos, cámaras del sector y recomendaciones de colegas.",
    "Agricultura, Ganadería, Silvicultura, Caza y Pesca": "Servicio Nacional de Empleo (programas de vinculación y movilidad laboral agrícola), asociaciones de productores y empacadoras.",
    "Transportes, Comunicaciones, Correo y Almacenamiento": "Portales de empleo, centros de distribución y empresas de telecomunicaciones; ferias de empleo.",
    "Restaurantes y Servicios de Alojamiento": "Bolsas de trabajo de cadenas hoteleras y restauranteras, y asociaciones de hoteles de la región.",
    "Gobierno y Organismos Internacionales": "Convocatorias oficiales de cada dependencia y concursos públicos.",
    "Industria Extractiva y de la Electricidad": "Páginas de empleo de empresas del sector, colegios de ingenieros y ferias universitarias.",
    "Servicios Diversos": "Recomendaciones personales, redes sociales locales, portales de empleo y el Servicio Nacional de Empleo.",
}
ESTUDIOS = ["Secundaria", "Bachillerato o preparatoria", "Técnico superior", "Licenciatura o ingeniería", "Posgrado"]
EDADES = ["15 a 24 años", "25 a 44 años", "45 a 64 años"]

# ---------------------------------------------------------------- Groq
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


def consultar_groq(prompt, max_tokens=900):
    clave = obtener_clave()
    if not clave:
        st.warning("Falta GROQ_API_KEY en st.secrets (o variable de entorno).")
        return
    with st.spinner("Consultando Groq..."):
        try:
            from groq import Groq
            nombre = modelo_groq_activo(clave)
            r = Groq(api_key=clave).chat.completions.create(
                model=nombre, temperature=0.4, max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}])
            st.markdown(r.choices[0].message.content)
            st.caption(f"Modelo de Groq usado: {nombre}")
        except Exception as e:
            st.error(f"No se pudo consultar Groq: {e}")


# ---------------------------------------------------------------- puntaje
def minmax(s, invertir=False):
    rango = s.max() - s.min()
    n = (s - s.min()) / rango if rango > 0 else s * 0 + 0.5
    return 1 - n if invertir else n


def calcular_ranking(perfil, sect, des, sexo, edad, sector, pesos):
    p = perfil[(perfil.sexo == sexo) & (perfil.grupo_edad == edad)].set_index("entidad")
    d = des[des.sexo == sexo].set_index("entidad")[["tasa_desocupacion"]]
    s = (sect[(sect.sexo == sexo) & (sect.grupo_edad == edad) & (sect.sector == sector)]
         .set_index("entidad")[["personas", "pct_sector", "especializacion"]]
         .rename(columns={"personas": "personas_sector"}))
    df = p.join(d).join(s).dropna(subset=["indice_sm", "pct_formal", "tasa_desocupacion", "pct_sector"])
    if (df.personas_sector >= 500).sum() >= 8:
        df = df[df.personas_sector >= 500]
    df["c_sueldo"] = 0.6 * minmax(df.indice_sm) + 0.4 * minmax(df.pct_mas_3sm)
    df["c_formal"] = minmax(df.pct_formal)
    df["c_desempleo"] = minmax(df.tasa_desocupacion, True)
    df["c_sector"] = 0.5 * minmax(np.log1p(df.personas_sector)) + 0.5 * minmax(df.especializacion)
    total = sum(pesos.values()) or 1
    df["puntaje"] = 100 * (pesos["sueldo"] * df.c_sueldo + pesos["formal"] * df.c_formal
                           + pesos["desempleo"] * df.c_desempleo + pesos["sector"] * df.c_sector) / total
    return df.sort_values("puntaje", ascending=False)


# ---------------------------------------------------------------- empresas (DENUE)
AREA_BUSQUEDA = {
    "Tecnología, finanzas, administración, derecho, contaduría o consultoría": "analista",
    "Salud, educación, psicología o trabajo social": "salud",
    "Industria, manufactura, ingeniería industrial o mecatrónica": "producción",
    "Ventas, comercio, mercadotecnia o negocios": "ventas",
    "Construcción, arquitectura o ingeniería civil": "construcción",
    "Agricultura, agronomía, ganadería o pesca": "agrícola",
    "Logística, transporte, telecomunicaciones o medios": "logística",
    "Turismo, gastronomía, hotelería o restaurantes": "hotel",
    "Administración pública o gobierno": "administrativo",
    "Energía, minería o electricidad": "energía",
    "Servicios personales, oficios o reparaciones": "servicios",
}


def obtener_token_denue():
    try:
        return st.secrets["INEGI_TOKEN"]
    except Exception:
        return os.getenv("INEGI_TOKEN")


@st.cache_data(ttl=86400, show_spinner=False)
def empresas_denue(token, estado, sector):
    return buscar_empresas(token, estado, sector)


def url_web(s):
    s = (s or "").strip()
    return "" if not s else (s if s.lower().startswith("http") else "http://" + s)


def seccion_empresas(r, rk, objetivo):
    st.markdown("**🏢 Empresas reales y vacantes para tu perfil**")
    palabra = r["carrera"].strip() or AREA_BUSQUEDA[r["area"]]
    edo = st.selectbox("Ver empresas y vacantes en", list(rk.index), index=list(rk.index).index(objetivo), key="edo_emp")
    ciudad = r["ciudad"].strip() if edo == r["estado"] else ""
    st.caption(f"Búsquedas de vacantes ya filtradas para «{palabra}» en {ciudad + ', ' if ciudad else ''}{edo}:")
    cols = st.columns(4)
    for col, (nombre, url) in zip(cols, enlaces(palabra, edo, ciudad).items()):
        col.link_button(f"Buscar en {nombre}", url, width="stretch")

    token = obtener_token_denue()
    if not token:
        st.info("El directorio de empresas (DENUE del INEGI) no está disponible en este momento.")
        return
    try:
        with st.spinner("Consultando el directorio de empresas (DENUE, INEGI)..."):
            emp = empresas_denue(token, edo, r["sector"])
    except PermissionError:
        st.warning("El token del DENUE no es válido. Revisa INEGI_TOKEN en los Secrets.")
        return
    if not emp:
        st.warning("No encontré empresas de 51 o más personas para ese sector y estado, o el servicio del INEGI no respondió.")
        return

    texto = f"{r['carrera']} {r['habilidades']} {r['area']}"
    filas = []
    for e in emp:
        total, act, tam, ubi, con = afinidad(e, texto, ciudad)
        filas.append({"Empresa": e.get("Nombre", ""), "Actividad": e.get("Clase_actividad", ""), "Tamaño": e.get("Estrato", ""),
                      "Ubicación": e.get("Ubicacion", ""), "Teléfono": e.get("Telefono", ""), "Correo": e.get("Correo_e", ""),
                      "Sitio web": url_web(e.get("Sitio_internet")), "Vacantes": enlace_empresa(e.get("Nombre", ""), edo),
                      "Afinidad (0-100)": total})
    df = pd.DataFrame(filas).sort_values("Afinidad (0-100)", ascending=False).head(20)
    st.markdown(f"**Empresas con 51 o más personas en {edo} · {r['sector']}** (ordenadas por afinidad con tu perfil)")
    st.dataframe(df, hide_index=True, width="stretch", column_config={
        "Sitio web": st.column_config.LinkColumn("Sitio web"),
        "Vacantes": st.column_config.LinkColumn("Vacantes", display_text="Ver vacantes"),
        "Afinidad (0-100)": st.column_config.ProgressColumn("Afinidad (0-100)", min_value=0, max_value=100, format="%d")})
    with st.expander("¿Cómo se calcula la afinidad? (no es una probabilidad de contratación)"):
        st.markdown("Es un índice de **qué tan bien encaja la empresa con tu perfil**, de 0 a 100:\n"
                    "- **Actividad (hasta 50):** si la actividad de la empresa coincide con lo que estudiaste o con tus habilidades.\n"
                    "- **Tamaño (hasta 20):** las empresas grandes suelen contratar a más personas.\n"
                    "- **Ubicación (hasta 15):** si está en la ciudad que indicaste.\n"
                    "- **Contacto (hasta 15):** si tiene teléfono, correo y sitio web publicados.\n\n"
                    "Nadie publica datos de quién fue contratado y quién no, así que **no existe una probabilidad real de que te acepten**. "
                    "El directorio (DENUE, INEGI) lista empresas, no vacantes abiertas: usa los botones de arriba para ver las ofertas vigentes.")


# ================================================================ pestaña 1
def pestana_busqueda():
    perfil, sect, des, fuentes = cargar_datos()
    estados = sorted(perfil.entidad.unique())
    st.markdown("Cuéntanos tu perfil y te mostramos **en qué estado y sector** te conviene buscar, con datos oficiales.")

    with st.form("perfil"):
        c1, c2, c3 = st.columns(3)
        area = c1.selectbox("¿En qué área estudiaste o trabajas?", list(AREAS))
        estudios = c2.selectbox("Último nivel de estudios", ESTUDIOS, index=3)
        experiencia = c3.slider("Años de experiencia", 0, 30, 0)
        carrera = st.text_input("¿Qué estudiaste o a qué te dedicas exactamente? (opcional)",
                                placeholder="Ej.: Ingeniería de Software, soporte técnico, ventas...")
        habilidades = st.text_input("Habilidades o idiomas clave (opcional)", placeholder="Ej.: Python, inglés intermedio, Excel...")
        ciudad = st.text_input("Ciudad o municipio donde buscas (opcional)", placeholder="Ej.: Los Mochis, Culiacán, Monterrey...")
        c4, c5, c6 = st.columns(3)
        sexo_txt = c4.selectbox("Sexo (para comparar con personas de tu perfil)", ["Prefiero no decirlo", "Hombre", "Mujer"])
        edad = c5.selectbox("Grupo de edad", EDADES, index=1)
        estado = c6.selectbox("Estado donde vives", estados, index=estados.index("Sinaloa") if "Sinaloa" in estados else 0)
        c7, c8, c9 = st.columns(3)
        movilidad = c7.radio("¿Te mudarías?", ["Solo busco en mi estado", "Cualquier estado"], horizontal=True)
        sueldo = c8.number_input("Sueldo mensual que esperas (MXN)", min_value=0, value=15000, step=500)
        modalidad = c9.multiselect("Modalidad preferida", ["Presencial", "Híbrido", "Remoto"], default=["Presencial", "Híbrido"])
        st.markdown("**¿Qué es más importante para ti?** (0 = nada, 10 = lo más importante)")
        d1, d2, d3, d4 = st.columns(4)
        pesos = {"sueldo": d1.slider("Buen sueldo", 0, 10, 8), "formal": d2.slider("Empleo formal (prestaciones)", 0, 10, 6),
                 "desempleo": d3.slider("Pocos desempleados", 0, 10, 4), "sector": d4.slider("Mucha presencia de mi sector", 0, 10, 6)}
        with st.expander("Ajustes (opcional)"):
            sm_diario = st.number_input("Salario mínimo diario vigente (MXN)", value=315.04, step=1.0,
                                        help="Zona general 2026: 315.04. Frontera norte: 440.87.")
        enviar = st.form_submit_button("🔎 Buscar mi mejor opción", type="primary")

    if enviar:
        sexo = {"Prefiero no decirlo": "Todos"}.get(sexo_txt, sexo_txt)
        sector = AREAS[area]
        ranking = calcular_ranking(perfil, sect, des, sexo, edad, sector, pesos)
        st.session_state["res"] = dict(ranking=ranking, sector=sector, area=area, estudios=estudios, experiencia=experiencia,
                                       carrera=carrera, habilidades=habilidades, ciudad=ciudad, sexo=sexo, edad=edad, estado=estado,
                                       movilidad=movilidad, sueldo=sueldo, modalidad=modalidad, pesos=pesos,
                                       sm_mensual=sm_diario * 30.4)

    r = st.session_state.get("res")
    if not r:
        return
    rk, sm = r["ranking"], r["sm_mensual"]
    if r["estado"] not in rk.index:
        st.warning("No hay datos suficientes de tu estado para este perfil; se muestra el ranking de los demás.")
    mejor = rk.index[0]
    propio = r["estado"] if r["estado"] in rk.index else mejor
    objetivo = propio if r["movilidad"] == "Solo busco en mi estado" else mejor
    fila = rk.loc[objetivo]

    st.divider()
    st.subheader(f"Resultado para tu perfil · {r['sector']}")
    st.caption(f"Datos STPS/INEGI (ENOE): ingresos, formalidad y sectores {fuentes['ingresos_formalidad_sectores']}; desocupación {fuentes['desocupacion']}.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mejor opción" if r["movilidad"] == "Cualquier estado" else "Tu estado", objetivo)
    m2.metric("Puntaje (0 a 100)", f"{fila.puntaje:.0f}", help=f"Lugar {list(rk.index).index(objetivo) + 1} de {len(rk)} estados")
    m3.metric("Ingreso típico aprox.", f"${fila.indice_sm * sm:,.0f}", help="Estimación con los rangos de salario mínimo del INEGI; es una referencia.")
    m4.metric("Empleo formal", f"{fila.pct_formal:.0f}%")
    if r["movilidad"] == "Solo busco en mi estado" and mejor != propio:
        st.info(f"En tu estado ({propio}) quedas en el lugar {list(rk.index).index(propio) + 1} de {len(rk)}. "
                f"El estado con mejor puntaje para tu perfil es **{mejor}**.")

    g1, g2 = st.columns([3, 2])
    with g1:
        st.markdown("**Ranking de estados (top 10)**")
        top = rk.head(10).copy()
        tabla = pd.DataFrame({"Estado": top.index, "Puntaje": top.puntaje.round(0).astype(int).values,
                              "Ingreso típico aprox. (MXN/mes)": (top.indice_sm * sm).round(0).astype(int).values,
                              "% empleo formal": top.pct_formal.round(1).values,
                              "% desocupación": top.tasa_desocupacion.round(1).values})
        st.dataframe(tabla, hide_index=True, width="stretch")
    with g2:
        st.markdown("**Puntaje por estado**")
        st.bar_chart(top.puntaje)

    st.markdown("**Comparación de indicadores**")
    ref = {"Tu estado": rk.loc[propio], "Mejor opción": rk.loc[mejor], "Promedio de estados": rk.mean(numeric_only=True)}
    filas = {"Ingreso típico aprox. (MXN/mes)": lambda x: f"${x.indice_sm * sm:,.0f}",
             "% que gana más de 3 salarios mínimos": lambda x: f"{x.pct_mas_3sm:.1f}%",
             "% empleo formal": lambda x: f"{x.pct_formal:.1f}%",
             "Tasa de desocupación": lambda x: f"{x.tasa_desocupacion:.1f}%",
             "% de ocupados en tu sector": lambda x: f"{x.pct_sector:.1f}%",
             "Personas ocupadas en tu sector": lambda x: f"{x.personas_sector:,.0f}"}
    st.dataframe(pd.DataFrame({k: [f(v) for f in filas.values()] for k, v in ref.items()}, index=list(filas)),
                 width="stretch")

    # expectativa salarial
    esp = r["sueldo"] / sm
    st.markdown("**¿Es realista tu sueldo esperado?**")
    if esp <= 2:
        st.success(f"Esperas ≈ {esp:.1f} salarios mínimos. En {objetivo}, el {100 - fila.pct_mas_2sm:.0f}% de las personas ocupadas de tu perfil gana hasta 2 salarios mínimos (≈ ${2 * sm:,.0f}), así que es una expectativa común.")
    else:
        umbral, col = (2, "pct_mas_2sm") if esp < 3 else (3, "pct_mas_3sm") if esp < 5 else (5, "pct_mas_5sm")
        st.warning(f"Esperas ≈ {esp:.1f} salarios mínimos. En {objetivo}, solo el {fila[col]:.1f}% de las personas ocupadas de tu perfil gana más de {umbral} salarios mínimos (≈ ${umbral * sm:,.0f}). Es posible, pero te ubica en el grupo mejor pagado: refuerza tu perfil y compara varias ofertas.")

    # sectores
    st.markdown(f"**Sectores en {objetivo} para tu perfil**")
    sf = sect[(sect.entidad == objetivo) & (sect.sexo == r["sexo"]) & (sect.grupo_edad == r["edad"])].sort_values("pct_sector", ascending=False)
    s1, s2 = st.columns(2)
    with s1:
        st.caption("Dónde trabajan más personas")
        st.dataframe(sf.head(5)[["sector", "pct_sector"]].rename(columns={"sector": "Sector", "pct_sector": "% de ocupados"}),
                     hide_index=True, width="stretch")
    with s2:
        st.caption("Sectores donde el estado se especializa (más que el promedio del país)")
        esp_df = sf[sf.pct_sector >= 2].sort_values("especializacion", ascending=False).head(5)
        st.dataframe(esp_df[["sector", "especializacion"]].rename(columns={"sector": "Sector", "especializacion": "Veces el promedio nacional"}),
                     hide_index=True, width="stretch")

    # dónde buscar
    st.markdown("**¿Dónde buscar?**")
    st.markdown(f"- **Tu sector:** {CONSEJOS_SECTOR[r['sector']]}\n"
                "- **Servicio Nacional de Empleo (STPS):** Portal del Empleo, ferias de empleo y vinculación laboral gratuita.\n"
                "- **Portales generales:** LinkedIn, OCC Mundial, Indeed y Computrabajo, con alertas para tu estado.\n"
                "- **Tu universidad o escuela:** bolsa de trabajo, ferias y red de egresados.\n"
                "- **Empresas directamente:** secciones de vacantes de las compañías más grandes de tu sector en la región.")

    seccion_empresas(r, rk, objetivo)

    st.markdown("**🤖 Plan personalizado con IA (Groq)**")
    if st.button("Generar mi plan de búsqueda", type="primary", key="plan"):
        top5 = "\n".join(f"- {e}: puntaje {x.puntaje:.0f}, ingreso típico aprox. ${x.indice_sm * sm:,.0f}/mes, empleo formal {x.pct_formal:.0f}%, desocupación {x.tasa_desocupacion:.1f}%, ocupados en el sector {x.pct_sector:.1f}%"
                         for e, x in rk.head(5).iterrows())
        prompt = (
            "Eres un orientador laboral en México. Con los datos oficiales (STPS/INEGI, ENOE) y el perfil de la persona, "
            "arma un plan breve y concreto. Usa SOLO las cifras que te doy. REGLAS ESTRICTAS: no inventes ni nombres empresas, "
            "cámaras, universidades, portales, programas, eventos, webinars, vacantes ni enlaces que no estén en la lista de canales; "
            "no digas que existen bases de datos de vacantes; no des salarios por carrera.\n\n"
            f"PERFIL: estudios: {r['estudios']}; carrera u ocupación: {r['carrera'] or r['area']}; habilidades: {r['habilidades'] or 'no indicadas'}; "
            f"experiencia: {r['experiencia']} años; vive en {r['estado']}; disposición a mudarse: {r['movilidad']}; "
            f"modalidad: {', '.join(r['modalidad']) or 'cualquiera'}; sueldo esperado: ${r['sueldo']:,.0f} MXN/mes (≈ {esp:.1f} salarios mínimos); "
            f"sector (INEGI): {r['sector']}; grupo de edad: {r['edad']}.\n\n"
            f"MEJORES ESTADOS PARA EL PERFIL (según sus prioridades):\n{top5}\n\n"
            f"En {propio}: ingreso típico aprox. ${rk.loc[propio].indice_sm * sm:,.0f}/mes, empleo formal {rk.loc[propio].pct_formal:.0f}%, "
            f"el {rk.loc[propio].pct_mas_3sm:.1f}% gana más de 3 salarios mínimos.\n\n"
            "Responde en español, máximo 350 palabras, con estas secciones:\n"
            "1) Diagnóstico (qué dicen los datos para este perfil).\n"
            "2) Dónde buscar: usa únicamente estos canales: Portal del Empleo y ferias de empleo del Servicio Nacional de Empleo (STPS); "
            "LinkedIn; OCC Mundial; Indeed; Computrabajo; bolsa de trabajo y red de egresados de su escuela; secciones de vacantes de empresas; "
            f"recomendaciones personales. Consejo para su sector: {CONSEJOS_SECTOR[r['sector']]} Menciona también los estados prioritarios.\n"
            "3) Plan de 30 días (pasos concretos).\n"
            "4) Cómo subir el sueldo (habilidades, certificaciones o idiomas a reforzar).\n"
            "5) Advertencia sobre las limitaciones de los datos (son estatales y por sector, no por vacante).")
        consultar_groq(prompt)


# ================================================================ pestaña 2
def pestana_ml():
    modelo, meta = cargar_modelo()
    st.markdown("Modelo de machine learning que predice si el **programa de movilidad laboral de la STPS** logrará una colocación alta o baja, "
                "según el año, el estado y las personas atendidas. Útil para autoridades que planean apoyos al empleo.")
    entradas, cols = {}, st.columns(3)
    for i, c in enumerate(meta["campos"]):
        with cols[i % 3]:
            if c["tipo"] == "num":
                lo, hi, med = c["min"], c["max"], c["mediana"]
                if hi == lo:
                    hi = lo + 1
                if float(lo).is_integer() and float(hi).is_integer():
                    entradas[c["nombre"]] = st.slider(bonito(c["nombre"]), int(lo), int(hi), int(round(med)), key=f"ml_{i}")
                else:
                    entradas[c["nombre"]] = st.slider(bonito(c["nombre"]), float(lo), float(hi), float(med), key=f"ml_{i}")
            else:
                entradas[c["nombre"]] = st.selectbox(bonito(c["nombre"]), c["opciones"], index=c["opciones"].index(c["moda"]), key=f"ml_{i}")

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
    if st.button("Generar recomendación con Groq", type="primary", key="groq_ml"):
        datos = "\n".join(f"- {bonito(k)}: {v}" for k, v in entradas.items())
        consultar_groq(
            "Eres un analista de política laboral en México. Un modelo de machine learning entrenado con datos abiertos de "
            "datos.gob.mx (Programa de Apoyo al Empleo, Movilidad laboral, STPS) analizó este escenario:\n"
            f"{datos}\n\nObjetivo del modelo: {bonito(meta['descripcion_objetivo'])}.\n"
            f"Predicción: {pred} (probabilidades: {probs}).\n\n"
            "Responde en español, breve y concreto:\n1) Interpretación (2 líneas).\n"
            "2) Tres recomendaciones estratégicas para autoridades o empresas.\n"
            "3) Impacto social esperado en trabajadores y familias.\n4) Una advertencia sobre las limitaciones del modelo.", 700)


# ================================================================ pestaña 3
def pestana_por_que():
    perfil, _, des, fuentes = cargar_datos()
    t = perfil[(perfil.sexo == "Todos") & (perfil.grupo_edad == "Todas")]
    d = des[des.sexo == "Todos"]
    mx, mn = t.loc[t.indice_sm.idxmax()], t.loc[t.indice_sm.idxmin()]
    st.markdown(f"""
### ¿Por qué usar esta herramienta para buscar empleo?

**1. Decides con datos oficiales, no con rumores.** Usa información de la STPS e INEGI (ENOE) publicada en datos.gob.mx, no opiniones.

**2. El lugar donde buscas cambia mucho lo que ganas.** Con los datos más recientes, el ingreso típico estimado en **{mx.entidad}** es
{mx.indice_sm / mn.indice_sm:.1f} veces el de **{mn.entidad}**. El empleo formal va de {t.pct_formal.min():.0f}% a {t.pct_formal.max():.0f}% de los ocupados
y la desocupación, de {d.tasa_desocupacion.min():.1f}% a {d.tasa_desocupacion.max():.1f}% según el estado.

**3. Se adapta a ti.** Compara a personas de tu mismo grupo de edad y sexo, en el sector de lo que estudiaste, y pondera lo que más te importa (sueldo, prestaciones, pocos desempleados o presencia de tu sector).

**4. Pone a prueba tu expectativa de sueldo.** Te dice qué porcentaje de personas de tu perfil gana más de lo que esperas, para negociar con realismo.

**5. Te dice dónde buscar y qué hacer.** Sugiere canales según tu sector, abre búsquedas de vacantes ya filtradas en LinkedIn, Indeed, OCC y Computrabajo, lista empresas reales del directorio del INEGI con un índice de afinidad con tu perfil y la IA (Groq) arma un plan de 30 días con habilidades a reforzar.

**6. También sirve a las autoridades.** La pestaña de predicción anticipa dónde la colocación de los programas de empleo será baja, para enfocar apoyos.

### Límites que conviene conocer
- Los datos son **por estado y sector**, no por carrera ni por vacante específica.
- El ingreso se estima con los **rangos de salario mínimo** del INEGI, por lo que es una referencia aproximada.
- Periodos: ingresos, formalidad y sectores {fuentes['ingresos_formalidad_sectores']}; desocupación {fuentes['desocupacion']}.
- El puntaje depende de las prioridades que tú elijas y no garantiza conseguir empleo.
""")


# ================================================================ principal
st.title("💼 Encuentra tu mejor empleo en México")
st.caption("Datos abiertos de datos.gob.mx · Categoría Economía · scikit-learn + Groq API")
tab1, tab2, tab3 = st.tabs(["🔎 Mi búsqueda de empleo", "📈 Predicción de colocación (ML)", "💡 ¿Por qué usarlo?"])
with tab1:
    pestana_busqueda()
with tab2:
    pestana_ml()
with tab3:
    pestana_por_que()
