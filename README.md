# Encuentra tu mejor empleo en México · datos.gob.mx + ML + Groq

App: https://empleo-ml-groq-lucio.streamlit.app/

## Qué hace
1. **Mi búsqueda de empleo**: el usuario indica área de estudio, estudios, experiencia, edad, sexo, estado, sueldo esperado y prioridades.
   La app ordena los 32 estados con un puntaje (sueldo, empleo formal, desocupación y presencia de su sector),
   compara su expectativa de sueldo con la realidad, sugiere dónde buscar y genera un plan personalizado con Groq.
2. **Predicción de colocación (ML)**: modelo GradientBoosting (accuracy 91.7%) que predice si la colocación del programa de
   movilidad laboral de la STPS será Alta o Baja.
3. **¿Por qué usarlo?**: justificación y límites de los datos.

## Datos (datos.gob.mx, categoría Economía)
- STPS · Programa de Apoyo al Empleo / Movilidad laboral (2010 a julio 2026) -> modelo ML (`entrenar_modelo.py`).
- STPS · Indicadores estratégicos (ENOE/INEGI): población ocupada por nivel de ingresos, condición de informalidad y actividad económica;
  tasa de desocupación -> buscador (`preparar_datos.py`).

## Comandos
```
python entrenar_modelo.py datos/movilidad_laboral.csv --objetivo-suma colocados --nulos-cero --excluir cve_estado
python preparar_datos.py          # lee datos_fuente/*.csv y crea app_*.csv
streamlit run app.py              # requiere .streamlit/secrets.toml con GROQ_API_KEY
```
