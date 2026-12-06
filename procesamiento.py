"""
Datos y preprocesamiento (Polars) — Sistema de Alerta Temprana Académica
Caso de aplicación: I.E. Salesiano "Santa Rosa" — Huancayo, Junín (Perú).

El módulo lo usan el notebook (entrenamiento) y la aplicación web (predicción),
para que los datos se transformen exactamente igual en ambos.

Origen de los datos
-------------------
Los registros provienen del dataset público y REAL "Student Performance" (UCI
Machine Learning Repository, Cortez & Silva 2008): 1 044 calificaciones de
estudiantes de secundaria en Matemática y Lengua. `construir_dataset()` los
adapta al contexto de la secundaria peruana (grados 1.° a 5.°, bimestres, nota
aprobatoria 11, áreas del CNEB, turnos). NO son registros oficiales del
colegio: el sistema queda listo para reentrenarse con su información.
"""
from pathlib import Path

import numpy as np
import polars as pl

RAIZ = Path(__file__).resolve().parent
DIR_DATOS = RAIZ / "data"
RUTA_DATASET = DIR_DATOS / "estudiantes_salesiano_santa_rosa.csv"
RUTA_MODELOS = RAIZ / "models"
RUTA_FIGURAS = RAIZ / "reports" / "figures"

COLEGIO = 'I.E. Salesiano "Santa Rosa"'
CIUDAD = "Huancayo, Junín - Perú"
NOTA_APROBATORIA = 11          # escala vigesimal peruana: 11 a 20 aprobado

# ----------------------------------------------------------------- variables
NUMERICAS = [
    "edad", "grado", "educacion_madre", "educacion_padre", "tiempo_traslado",
    "horas_estudio", "cursos_desaprobados", "relacion_familiar", "tiempo_libre",
    "salidas_amigos", "salud", "inasistencias", "nota_bim1", "nota_bim2",
]
CATEGORICAS = [
    "area", "sexo", "turno", "zona", "reforzamiento_escolar", "apoyo_familiar",
    "clases_particulares", "actividades_extracurriculares",
    "aspira_estudios_superiores", "internet_casa",
]
FEATURES = NUMERICAS + CATEGORICAS
# Escenario de alerta temprana: solo se conoce la nota del 1.er bimestre.
FEATURES_ALERTA = [f for f in FEATURES if f != "nota_bim2"]

# ----------------------------------------------------------------- archivos de modelos (models/)
# Un archivo .joblib por modelo entrenado.
ARCHIVOS_CLF = {
    "Regresión Logística": "Logistic Regression.joblib",
    "Random Forest": "Random Forest Classifier.joblib",
    "Gradient Boosting": "Gradient Boosting Classifier.joblib",
    "SVM (RBF)": "SVM Classifier.joblib",
}
ARCHIVOS_REG = {
    "Ridge": "Ridge Regression.joblib",
    "Random Forest": "Random Forest Regressor.joblib",
    "Gradient Boosting": "Gradient Boosting Regressor.joblib",
    "SVR (RBF)": "SVR Regressor.joblib",
}
ARCHIVO_ALERTA_CLF = "Alerta Temprana Classifier.joblib"
ARCHIVO_ALERTA_REG = "Alerta Temprana Regressor.joblib"

OBJETIVO_REG = "promedio_final"
OBJETIVO_CLF = "desaprobado"
GRUPO = "id_estudiante"

ETIQUETAS = {
    "edad": "Edad", "grado": "Grado (secundaria)", "educacion_madre": "Educación de la madre",
    "educacion_padre": "Educación del padre", "tiempo_traslado": "Tiempo de traslado",
    "horas_estudio": "Horas de estudio semanal", "cursos_desaprobados": "Cursos desaprobados antes",
    "relacion_familiar": "Relación familiar", "tiempo_libre": "Tiempo libre",
    "salidas_amigos": "Salidas con amigos", "salud": "Estado de salud",
    "inasistencias": "Inasistencias", "nota_bim1": "Nota 1.er bimestre",
    "nota_bim2": "Nota 2.° bimestre", "area": "Área curricular", "sexo": "Sexo",
    "turno": "Turno", "zona": "Zona de residencia", "reforzamiento_escolar": "Reforzamiento escolar",
    "apoyo_familiar": "Apoyo familiar en tareas", "clases_particulares": "Clases particulares",
    "actividades_extracurriculares": "Actividades extracurriculares (oratorio, deporte)",
    "aspira_estudios_superiores": "Aspira a estudios superiores", "internet_casa": "Internet en casa",
    "promedio_final": "Promedio final", "desaprobado": "Desaprobado",
}
NIVEL_EDUCATIVO = {0: "Sin estudios", 1: "Primaria incompleta", 2: "Primaria completa",
                   3: "Secundaria completa", 4: "Superior"}
ESCALA_TRASLADO = {1: "< 15 min", 2: "15 - 30 min", 3: "30 min - 1 h", 4: "> 1 h"}
ESCALA_ESTUDIO = {1: "< 2 h", 2: "2 - 5 h", 3: "5 - 10 h", 4: "> 10 h"}

# atributos con los que el dataset original identifica al mismo estudiante en ambos cursos
_CLAVE_ESTUDIANTE = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu",
                     "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet"]


def _si_no(col: str, alias: str) -> pl.Expr:
    return pl.when(pl.col(col) == "yes").then(pl.lit("Sí")).otherwise(pl.lit("No")).alias(alias)


def construir_dataset(dir_raw: Path = DIR_DATOS / "raw") -> pl.DataFrame:
    """Une los CSV originales (Matemática y Lengua) y los adapta al contexto peruano."""
    partes = [
        pl.read_csv(dir_raw / "student-mat.csv", separator=";").with_columns(pl.lit("Matemática").alias("area")),
        pl.read_csv(dir_raw / "student-por.csv", separator=";").with_columns(pl.lit("Comunicación").alias("area")),
    ]
    raw = pl.concat(partes).with_columns(pl.col("G1", "G2", "G3").cast(pl.Int64))

    # mismo estudiante en ambas áreas -> mismo id (evita fuga de datos al validar)
    claves = raw.select(_CLAVE_ESTUDIANTE).unique(maintain_order=True).with_row_index("n", offset=1)
    raw = raw.join(claves, on=_CLAVE_ESTUDIANTE, how="left")

    edad = (pl.col("age") - 3)  # 15-22 años -> 12-19: rango de la secundaria peruana (con extraedad)
    df = raw.select(
        pl.format("SSR-{}", pl.col("n").cast(pl.String).str.zfill(4)).alias("id_estudiante"),
        "area",
        pl.min_horizontal(pl.max_horizontal(edad - 11, pl.lit(1)), pl.lit(5)).alias("grado"),
        edad.alias("edad"),
        pl.col("sex").alias("sexo"),
        pl.when(pl.col("school") == "GP").then(pl.lit("Mañana")).otherwise(pl.lit("Tarde")).alias("turno"),
        pl.when(pl.col("address") == "U").then(pl.lit("Urbana")).otherwise(pl.lit("Rural")).alias("zona"),
        pl.col("Medu").alias("educacion_madre"),
        pl.col("Fedu").alias("educacion_padre"),
        pl.col("traveltime").alias("tiempo_traslado"),
        pl.col("studytime").alias("horas_estudio"),
        pl.col("failures").alias("cursos_desaprobados"),
        _si_no("schoolsup", "reforzamiento_escolar"),
        _si_no("famsup", "apoyo_familiar"),
        _si_no("paid", "clases_particulares"),
        _si_no("activities", "actividades_extracurriculares"),
        _si_no("higher", "aspira_estudios_superiores"),
        _si_no("internet", "internet_casa"),
        pl.col("famrel").alias("relacion_familiar"),
        pl.col("freetime").alias("tiempo_libre"),
        pl.col("goout").alias("salidas_amigos"),
        pl.col("health").alias("salud"),
        pl.col("absences").alias("inasistencias"),
        pl.col("G1").alias("nota_bim1"),
        pl.col("G2").alias("nota_bim2"),
        pl.col("G3").alias("promedio_final"),
    )
    return df.sort("id_estudiante", "area")


def cargar_datos(ruta: Path | str = RUTA_DATASET) -> pl.DataFrame:
    return pl.read_csv(ruta)


def preprocesar(df: pl.DataFrame) -> pl.DataFrame:
    """Tipos correctos, recorte de valores fuera de rango y variable objetivo."""
    df = df.with_columns(
        pl.col(NUMERICAS).cast(pl.Float64),
        pl.col(CATEGORICAS).cast(pl.String),
    ).with_columns(
        pl.col("inasistencias").clip(0, 40),   # winsorización de atípicos extremos
    )
    if OBJETIVO_REG in df.columns:
        df = df.with_columns((pl.col(OBJETIVO_REG) < NOTA_APROBATORIA).cast(pl.Int64).alias(OBJETIVO_CLF))
    return df


def datos_regresion(df: pl.DataFrame) -> pl.DataFrame:
    """Promedio final 0 = no rindió evaluaciones finales (abandono): no es una nota real."""
    return df.filter(pl.col(OBJETIVO_REG) > 0)


def importancia_permutacion(modelo, X: pl.DataFrame, y, puntaje, n_repeticiones: int = 15,
                            semilla: int = 42) -> pl.DataFrame:
    """
    Importancia por permutación implementada con Polars (la de scikit-learn convierte el
    DataFrame a NumPy y pierde los nombres de columnas que usa el ColumnTransformer).
    puntaje(modelo, X, y) -> float, donde mayor es mejor.
    Importancia = caída media del puntaje al desordenar aleatoriamente cada variable.
    """
    rng = np.random.default_rng(semilla)
    base = puntaje(modelo, X, y)
    filas = []
    for col in X.columns:
        caidas = []
        for _ in range(n_repeticiones):
            perm = rng.permutation(X.height)
            Xp = X.with_columns(X[col].gather(perm).alias(col))
            caidas.append(base - puntaje(modelo, Xp, y))
        filas.append({"variable": col, "importancia": float(np.mean(caidas)), "std": float(np.std(caidas))})
    return pl.DataFrame(filas).sort("importancia", descending=True)


def validar_columnas(df: pl.DataFrame, features: list[str] = FEATURES) -> list[str]:
    """Columnas faltantes en un CSV subido para predicción masiva."""
    return [c for c in features if c not in df.columns]


def plantilla_csv() -> pl.DataFrame:
    """Ejemplo de archivo para predicción masiva."""
    return pl.DataFrame({
        "id_estudiante": ["NUEVO-001", "NUEVO-002", "NUEVO-003"],
        "area": ["Matemática", "Comunicación", "Matemática"], "edad": [15, 14, 16], "grado": [4, 3, 5],
        "sexo": ["F", "M", "M"], "turno": ["Mañana", "Mañana", "Tarde"], "zona": ["Urbana", "Rural", "Urbana"],
        "educacion_madre": [4, 2, 3], "educacion_padre": [3, 2, 1], "tiempo_traslado": [1, 3, 2],
        "horas_estudio": [3, 1, 2], "cursos_desaprobados": [0, 2, 1],
        "reforzamiento_escolar": ["No", "No", "Sí"], "apoyo_familiar": ["Sí", "No", "Sí"],
        "clases_particulares": ["No", "No", "No"], "actividades_extracurriculares": ["Sí", "No", "Sí"],
        "aspira_estudios_superiores": ["Sí", "No", "Sí"], "internet_casa": ["Sí", "No", "Sí"],
        "relacion_familiar": [4, 3, 4], "tiempo_libre": [3, 4, 3], "salidas_amigos": [2, 5, 3],
        "salud": [4, 3, 5], "inasistencias": [2, 14, 6], "nota_bim1": [15, 8, 11], "nota_bim2": [16, 7, 11],
    })


if __name__ == "__main__":
    ds = construir_dataset()
    ds.write_csv(RUTA_DATASET)
    print(ds.shape, "->", RUTA_DATASET)
    print(ds.head())
