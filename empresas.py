"""Empresas reales (DENUE, INEGI) e índice de afinidad con el perfil. Solo usa la biblioteca estándar."""
import json
import re
import unicodedata
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

CLAVES = {
    "Aguascalientes": "01", "Baja California": "02", "Baja California Sur": "03", "Campeche": "04", "Coahuila": "05",
    "Colima": "06", "Chiapas": "07", "Chihuahua": "08", "Ciudad de México": "09", "Durango": "10", "Guanajuato": "11",
    "Guerrero": "12", "Hidalgo": "13", "Jalisco": "14", "Estado de México": "15", "Michoacán": "16", "Morelos": "17",
    "Nayarit": "18", "Nuevo León": "19", "Oaxaca": "20", "Puebla": "21", "Querétaro": "22", "Quintana Roo": "23",
    "San Luis Potosí": "24", "Sinaloa": "25", "Sonora": "26", "Tabasco": "27", "Tamaulipas": "28", "Tlaxcala": "29",
    "Veracruz": "30", "Yucatán": "31", "Zacatecas": "32",
}
# Sectores SCIAN (2 dígitos) que corresponden a cada sector del INEGI usado en la app
SCIAN = {
    "Servicios Profesionales, Financieros y Corporativos": ["54", "52", "51"],
    "Servicios Sociales": ["62", "61"],
    "Industria Manufacturera": ["31", "32", "33"],
    "Comercio": ["46", "43"],
    "Construcción": ["23"],
    "Agricultura, Ganadería, Silvicultura, Caza y Pesca": ["11"],
    "Transportes, Comunicaciones, Correo y Almacenamiento": ["48", "49"],
    "Restaurantes y Servicios de Alojamiento": ["72"],
    "Gobierno y Organismos Internacionales": ["93"],
    "Industria Extractiva y de la Electricidad": ["21", "22"],
    "Servicios Diversos": ["81", "71"],
}
ESTRATOS = (7, 6, 5)  # 251+, 101 a 250 y 51 a 100 personas
API = ("https://www.inegi.org.mx/app/api/denue/v1/consulta/BuscarAreaActEstr/"
       "{ent}/0/0/0/0/{sec}/0/0/0/0/{ini}/{fin}/0/{estr}/{token}")

SINONIMOS = {
    "software": ["software", "computaci", "sistemas de c", "informat", "program", "datos", "tecnolog"],
    "sistemas": ["software", "computaci", "sistemas de c", "informat", "program", "datos", "tecnolog"],
    "program": ["software", "computaci", "informat", "program", "datos", "tecnolog"],
    "tecnolog": ["software", "computaci", "informat", "program", "datos", "tecnolog", "telecomunic"],
    "contab": ["contab", "auditor", "fiscal"], "contad": ["contab", "auditor", "fiscal"],
    "administr": ["administr", "consultor", "corporativ", "gestion"],
    "derecho": ["juridic", "legal", "notar", "abogad"], "abogad": ["juridic", "legal", "notar", "abogad"],
    "civil": ["construc", "ingenier", "arquitect"], "arquitect": ["construc", "arquitect", "ingenier"],
    "enfermer": ["medic", "hospital", "salud", "clinic", "enfermer"], "medic": ["medic", "hospital", "salud", "clinic"],
    "psicolog": ["psicol", "salud", "clinic", "educ"],
    "docen": ["educ", "escuela", "ensenanza"], "educ": ["educ", "escuela", "ensenanza"], "pedag": ["educ", "escuela"],
    "mercadotec": ["publicid", "mercad", "comercio"], "market": ["publicid", "mercad", "comercio"],
    "ventas": ["comercio", "venta", "distribu"], "turismo": ["hotel", "turist", "agencia de viaje", "aloj"],
    "gastron": ["restaur", "aliment", "comida"], "agron": ["agr", "cultivo", "ganad", "pesca"],
    "agric": ["agr", "cultivo", "ganad", "pesca"], "logist": ["transport", "almacen", "carga", "distribu"],
    "diseno": ["diseno", "publicid", "arquitect"], "financ": ["financ", "banc", "credit", "seguros", "inversi"],
    "econom": ["financ", "banc", "credit", "consultor"], "industrial": ["manufact", "industria", "fabric", "elabor"],
    "mecatr": ["manufact", "industria", "fabric", "electr"], "electr": ["electric", "electr", "instalac"],
    "quimic": ["quimic", "fabric"],
}
PUNTOS_TAMANO = {"251": 20, "101": 16, "51 ": 12}


def norm(t):
    t = unicodedata.normalize("NFD", str(t or "").lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


def slug(t):
    return re.sub(r"[^a-z0-9]+", "-", norm(t)).strip("-")


def _get(url):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=25) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except Exception:
        return []


def buscar_empresas(token, estado, sector, max_por_llamada=40):
    """Establecimientos de 51 o más personas del sector en el estado (API del DENUE)."""
    ent = CLAVES[estado]
    tareas = [(s, e) for e in ESTRATOS for s in SCIAN.get(sector, [])]
    with ThreadPoolExecutor(max_workers=6) as ex:
        lotes = list(ex.map(lambda t: _get(API.format(ent=ent, sec=t[0], ini=1, fin=max_por_llamada, estr=t[1], token=token)), tareas))
    if lotes and all(isinstance(x, str) and "No autorizado" in x for x in lotes):
        raise PermissionError("Token del DENUE no válido")
    vistos, salida = set(), []
    for lote in lotes:
        if not isinstance(lote, list):
            continue
        for e in lote:
            if isinstance(e, dict) and e.get("Id") not in vistos:
                vistos.add(e.get("Id"))
                salida.append(e)
    return salida


def afinidad(emp, texto_perfil, ciudad=""):
    """Índice 0-100: actividad (50) + tamaño (20) + ubicación (15) + contacto (15). No es probabilidad de contratación."""
    clase = norm(f"{emp.get('Clase_actividad', '')} {emp.get('Nombre', '')}")
    perfil = norm(texto_perfil)
    claves = set()
    for k, v in SINONIMOS.items():
        if k in perfil:
            claves.update(v)
    palabras = {w for w in re.findall(r"[a-z]{6,}", perfil)} - {"carrera", "ingenieria", "licenciatura", "tecnologia", "servicios", "negocios", "empresa"}
    actividad = 50 if any(c in clase for c in claves) or any(w in clase for w in palabras) else 25
    estrato = str(emp.get("Estrato", ""))
    tamano = next((p for k, p in PUNTOS_TAMANO.items() if estrato.startswith(k)), 6)
    c = norm(ciudad)
    ubic = 8 if not c else (15 if c in norm(emp.get("Ubicacion", "")) else 4)
    contacto = 5 * bool(emp.get("Telefono")) + 5 * bool(emp.get("Correo_e")) + 5 * bool(emp.get("Sitio_internet"))
    return actividad + tamano + ubic + contacto, actividad, tamano, ubic, contacto


def enlaces(palabra, estado, ciudad=""):
    """Búsquedas de vacantes ya filtradas en portales de empleo."""
    q = urllib.parse.quote
    lugar = f"{ciudad}, {estado}" if ciudad else estado
    return {
        "LinkedIn": f"https://www.linkedin.com/jobs/search/?keywords={q(palabra)}&location={q(lugar + ', México')}",
        "Indeed": f"https://mx.indeed.com/jobs?q={q(palabra)}&l={q(lugar)}",
        "OCC": f"https://www.occ.com.mx/empleos/de-{slug(palabra)}/en-{slug(estado)}/",
        "Computrabajo": f"https://mx.computrabajo.com/trabajo-de-{slug(palabra)}-en-{slug(estado)}",
    }


def enlace_empresa(nombre, estado):
    q = urllib.parse.quote
    return f"https://www.linkedin.com/jobs/search/?keywords={q(nombre)}&location={q(estado + ', México')}"
