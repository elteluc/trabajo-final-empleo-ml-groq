# Trabajo Final · Economía (Empleo) · datos.gob.mx + ML + Groq

Dataset usado: "Programa de Apoyo al Empleo / Movilidad laboral (2010 a julio 2026)" (STPS) en datos.gob.mx
Archivo: datos/movilidad_laboral.csv (544 registros)

## Comandos (en la carpeta del proyecto, PowerShell)
1. Entrenar el modelo (ya se hizo; genera modelo.pkl y meta.json):
   .\.venv\Scripts\python.exe entrenar_modelo.py datos\movilidad_laboral.csv --objetivo-suma colocados --nulos-cero --excluir cve_estado

2. Probar la app en tu compu:
   - Copia .streamlit\secrets.toml.example a .streamlit\secrets.toml y pega tu clave de https://console.groq.com
   - .\.venv\Scripts\streamlit.exe run app.py

3. Subir a GitHub (NO subas secrets.toml ni .venv; sí sube modelo.pkl y meta.json):
   git init; git add .; git commit -m "Trabajo final"; crea el repo en github.com y haz push

4. Desplegar: https://share.streamlit.io -> New app -> app.py -> Settings > Secrets:
   GROQ_API_KEY = "tu_clave"

## Resultado del modelo
GradientBoosting, accuracy 91.7% en prueba (20% de los datos). Objetivo: colocados totales Alto (>329) o Bajo.
