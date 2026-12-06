# Sistema de Alerta Temprana Académica
### Caso: I.E. Salesiano "Santa Rosa" — Huancayo, Junín (Perú)

**Proyecto Final — Seminario de Complementación Práctica I · Semestre IV · SENATI**
Estudiante: Moises Arjhun Fabiano Yaurivilca Centeno

Sistema de Machine Learning que estima, desde el **primer bimestre**, el **riesgo de desaprobar** un área y el
**promedio final** de cada estudiante de secundaria, para que tutoría y coordinación académica intervengan a tiempo.

| Tarea | Modelos comparados (GridSearchCV + validación agrupada) | Seleccionado |
|---|---|---|
| Clasificación: ¿desaprobará? (promedio < 11) | Regresión Logística · Random Forest · HistGradientBoosting · SVM | **Random Forest**: F1 CV 0.893 · recall 0.97 · ROC-AUC 0.98 |
| Regresión: promedio final (0–20) | Ridge · Random Forest · HistGradientBoosting · SVR | **Ridge**: RMSE CV 0.86 · MAE 0.69 · R² 0.89 |
| Alerta temprana (solo 1.er bimestre) | modelos seleccionados sin la nota del 2.° bimestre | recall 0.92 · ROC-AUC 0.95 |

## Aplicación web
- **Inicio**: indicadores clave y cómo funciona el sistema.
- **Evaluar estudiante**: riesgo, promedio estimado, nivel de logro (AD/A/B/C), factores de riesgo y protectores,
  **meta de nota** para el próximo bimestre y acciones de acompañamiento.
- **Evaluación por lote**: subir el CSV de una sección, ver el semáforo de riesgo y descargar los resultados.
- **Dashboard**: exploración interactiva por área, grado, turno y zona.
- **Modelos y métricas**: comparación, umbral, calibración, importancia de variables y metodología.

## Estructura
```
proyecto_final/
├── app.py                         # Aplicación web (Streamlit, multipágina)
├── procesamiento.py               # Construcción del dataset y preprocesamiento (Polars)
├── requirements.txt
├── .streamlit/config.toml         # Tema visual
├── data/
│   ├── raw/student-mat.csv, student-por.csv      # Datos originales (UCI)
│   └── estudiantes_salesiano_santa_rosa.csv      # Dataset adaptado al contexto peruano
├── notebook/proyecto_final.ipynb  # Análisis, entrenamiento, evaluación y selección
├── models/
│   ├── Logistic Regression.joblib, Random Forest Classifier.joblib,
│   │   Gradient Boosting Classifier.joblib, SVM Classifier.joblib          # clasificación
│   ├── Ridge Regression.joblib, Random Forest Regressor.joblib,
│   │   Gradient Boosting Regressor.joblib, SVR Regressor.joblib            # regresión
│   ├── Alerta Temprana Classifier.joblib, Alerta Temprana Regressor.joblib # solo 1.er bimestre
│   ├── metricas_clasificacion.csv, metricas_regresion.csv, metricas_alerta_temprana.csv
│   └── metricas.json              # modelo seleccionado, umbrales, hiperparámetros
└── reports/figures/, reports/capturas/
```

## Ejecutar localmente
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
Para reentrenar: `pip install jupyter` y ejecutar `notebook/proyecto_final.ipynb` completo.

## Despliegue (Streamlit Community Cloud)
1. Subir esta carpeta a un repositorio público de GitHub.
2. En https://share.streamlit.io → **Create app** → repositorio, rama `main`, archivo `app.py` → **Deploy**.

## Datos (transparencia)
Registros reales y públicos del *Student Performance Data Set* (UCI Machine Learning Repository; P. Cortez y
A. Silva, 2008), **adaptados al contexto de la secundaria peruana**: grados de 1.° a 5.°, bimestres, nota
aprobatoria 11, áreas del CNEB y turnos. **No son registros oficiales del colegio.** El pipeline queda listo
para reentrenarse con los datos de la institución.
