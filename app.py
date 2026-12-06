"""
Sistema de Alerta Temprana Académica — I.E. Salesiano "Santa Rosa" (Huancayo)
Aplicación web en Streamlit.   Ejecutar:  streamlit run app.py
"""
import io
import json

import altair as alt
import joblib
import numpy as np
import polars as pl
import streamlit as st

import procesamiento as pr

st.set_page_config(page_title="Alerta Temprana · Salesiano Santa Rosa", page_icon="🎓",
                   layout="wide", initial_sidebar_state="expanded")

AZUL, AZUL_OSC, DORADO, ROJO, VERDE, AMBAR = "#1D4E89", "#14213D", "#E9A23B", "#C0392B", "#2A9D8F", "#F4A261"

# ============================================================================ estilos
st.markdown(f"""
<style>
.block-container {{padding-top: 2rem; padding-bottom: 3rem; max-width: 1350px;}}
h1, h2, h3 {{color: {AZUL_OSC}; letter-spacing: -0.01em;}}
.hero {{background: linear-gradient(120deg, {AZUL_OSC} 0%, {AZUL} 60%, #2E6FB7 100%);
        color: #fff; padding: 2.2rem 2.4rem; border-radius: 18px; border-bottom: 5px solid {DORADO};
        box-shadow: 0 10px 30px rgba(20,33,61,.18); margin-bottom: 1.4rem;}}
.hero h1 {{color: #fff; font-size: 2.3rem; margin: 0 0 .3rem 0; line-height: 1.15;}}
.hero p {{color: #DCE6F5; font-size: 1.05rem; margin: .2rem 0;}}
.hero .tag {{display: inline-block; background: {DORADO}; color: {AZUL_OSC}; font-weight: 700;
             padding: .25rem .75rem; border-radius: 999px; font-size: .78rem; letter-spacing: .04em;
             margin-bottom: .8rem; text-transform: uppercase;}}
.page-head {{border-left: 6px solid {DORADO}; padding: .2rem 0 .2rem 1rem; margin-bottom: 1.2rem;}}
.page-head h2 {{margin: 0; font-size: 1.85rem;}}
.page-head p {{margin: .25rem 0 0 0; color: #51607A;}}
.kpi {{background: #fff; border-radius: 14px; padding: 1rem 1.2rem; border: 1px solid #E2E8F2;
       box-shadow: 0 2px 10px rgba(20,33,61,.05); height: 100%;}}
.kpi .lbl {{color: #6B7A90; font-size: .8rem; text-transform: uppercase; letter-spacing: .05em; font-weight: 600;}}
.kpi .val {{font-size: 1.9rem; font-weight: 800; color: {AZUL_OSC}; line-height: 1.2; margin-top: .2rem;}}
.kpi .sub {{color: #6B7A90; font-size: .82rem;}}
.step {{background: #fff; border-radius: 14px; padding: 1.1rem; border: 1px solid #E2E8F2; height: 100%;}}
.step .n {{display: inline-grid; place-items: center; width: 34px; height: 34px; border-radius: 50%;
           background: {AZUL}; color: #fff; font-weight: 800; margin-bottom: .5rem;}}
.step b {{color: {AZUL_OSC};}} .step p {{color: #51607A; font-size: .9rem; margin: .3rem 0 0 0;}}
.ring {{width: 190px; height: 190px; border-radius: 50%; margin: .4rem auto;
        background: conic-gradient(var(--c) calc(var(--p) * 1%), #E6EBF3 0); display: grid; place-items: center;}}
.ring-in {{width: 148px; height: 148px; border-radius: 50%; background: #fff; display: grid; place-items: center;
           text-align: center; box-shadow: inset 0 0 0 1px #EEF1F6;}}
.ring-in .pct {{font-size: 2.3rem; font-weight: 800; color: var(--c); line-height: 1;}}
.ring-in .cap {{font-size: .78rem; color: #6B7A90; text-transform: uppercase; letter-spacing: .06em;}}
.badge {{display: inline-block; padding: .35rem .9rem; border-radius: 999px; font-weight: 700; font-size: .9rem;}}
.nota-big {{font-size: 3.2rem; font-weight: 800; color: var(--c); line-height: 1; text-align: center;}}
.nota-sub {{text-align: center; color: #6B7A90; font-size: .85rem;}}
.factor {{padding: .55rem .8rem; border-radius: 10px; margin-bottom: .45rem; font-size: .92rem;}}
.factor.r {{background: #FDECEA; border-left: 4px solid {ROJO};}}
.factor.p {{background: #E8F6F3; border-left: 4px solid {VERDE};}}
.reco {{background: #fff; border: 1px solid #E2E8F2; border-radius: 12px; padding: .8rem 1rem; margin-bottom: .5rem;}}
.reco b {{color: {AZUL_OSC};}}
.footer {{color: #8A96A8; font-size: .8rem; text-align: center; margin-top: 2.5rem; border-top: 1px solid #E2E8F2;
          padding-top: 1rem;}}
section[data-testid="stSidebar"] {{background: {AZUL_OSC};}}
section[data-testid="stSidebar"] * {{color: #E8EEF8;}}
section[data-testid="stSidebar"] a[aria-current="page"] {{background: rgba(233,162,59,.22) !important;}}
.brand {{padding: .4rem .2rem 1rem .2rem; border-bottom: 1px solid rgba(255,255,255,.15); margin-bottom: .6rem;}}
.brand .t {{font-weight: 800; font-size: 1.05rem; color: #fff;}}
.brand .s {{font-size: .8rem; color: {DORADO} !important; font-weight: 600;}}
div[data-testid="stForm"] {{background: #fff; border-radius: 16px; border: 1px solid #E2E8F2;}}
</style>
""", unsafe_allow_html=True)


# ============================================================================ datos
@st.cache_resource(show_spinner="Cargando modelos…")
def cargar_modelos():
    """Carga cada modelo desde su propio archivo .joblib en models/."""
    d = pr.RUTA_MODELOS
    metricas = json.loads((d / "metricas.json").read_text(encoding="utf-8"))
    paquete = {
        "clf": {n: joblib.load(d / f) for n, f in pr.ARCHIVOS_CLF.items()},
        "reg": {n: joblib.load(d / f) for n, f in pr.ARCHIVOS_REG.items()},
        "mejor_clf": metricas["clasificacion"]["mejor"], "mejor_reg": metricas["regresion"]["mejor"],
        "umbral": metricas["clasificacion"]["umbral"],
        "alerta": {"clf": joblib.load(d / pr.ARCHIVO_ALERTA_CLF), "reg": joblib.load(d / pr.ARCHIVO_ALERTA_REG),
                   "umbral": metricas["alerta_temprana"]["umbral"]},
    }
    return paquete, metricas


@st.cache_data(show_spinner=False)
def cargar_dataset() -> pl.DataFrame:
    return pr.preprocesar(pr.cargar_datos())


PAQ, MET = cargar_modelos()
DF = cargar_dataset()
UMBRAL, UMBRAL_A = PAQ["umbral"], PAQ["alerta"]["umbral"]
MAE = next(m["MAE"] for m in MET["regresion"]["metricas"] if m["modelo"] == PAQ["mejor_reg"])
MAE_A = MET["alerta_temprana"]["escenarios"][1]["MAE"]
M_CLF = next(m for m in MET["clasificacion"]["metricas"] if m["modelo"] == PAQ["mejor_clf"])


# ============================================================================ utilidades
def page_head(titulo, sub):
    st.markdown(f'<div class="page-head"><h2>{titulo}</h2><p>{sub}</p></div>', unsafe_allow_html=True)


def kpi(col, etiqueta, valor, sub=""):
    col.markdown(f'<div class="kpi"><div class="lbl">{etiqueta}</div><div class="val">{valor}</div>'
                 f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def nivel_riesgo(p, umbral):
    if p >= umbral:
        return "ALTO", ROJO, "#FDECEA"
    if p >= umbral * 0.6:
        return "MODERADO", AMBAR, "#FEF3E6"
    return "BAJO", VERDE, "#E8F6F3"


def nivel_logro(nota):
    """Escala de calificación de la Educación Básica Regular (Perú)."""
    if nota >= 18: return "AD", "Logro destacado"
    if nota >= 14: return "A", "Logro esperado"
    if nota >= 11: return "B", "En proceso"
    return "C", "En inicio"


def predecir(datos: pl.DataFrame, temprana: bool):
    """Devuelve (probabilidad de desaprobar, promedio estimado) con el modelo seleccionado."""
    datos = pr.preprocesar(datos)
    if temprana:
        X = datos.select(pr.FEATURES_ALERTA)
        p = PAQ["alerta"]["clf"].predict_proba(X)[:, 1]
        n = PAQ["alerta"]["reg"].predict(X)
    else:
        X = datos.select(pr.FEATURES)
        p = PAQ["clf"][PAQ["mejor_clf"]].predict_proba(X)[:, 1]
        n = PAQ["reg"][PAQ["mejor_reg"]].predict(X)
    return p, np.clip(n, 0, 20)


def factores(e: dict):
    riesgo, protec = [], []
    nb = [e["nota_bim1"]] + ([e["nota_bim2"]] if e.get("nota_bim2") is not None else [])
    if min(nb) < pr.NOTA_APROBATORIA: riesgo.append(f"Nota de bimestre desaprobatoria ({min(nb)})")
    elif min(nb) >= 14: protec.append(f"Buen rendimiento en bimestres (≥ {min(nb)})")
    if e["cursos_desaprobados"] > 0: riesgo.append(f"{e['cursos_desaprobados']} curso(s) desaprobado(s) antes")
    if e["inasistencias"] >= 10: riesgo.append(f"Inasistencias elevadas ({e['inasistencias']})")
    elif e["inasistencias"] <= 3: protec.append("Asistencia regular")
    if e["horas_estudio"] == 1: riesgo.append("Menos de 2 h de estudio semanal")
    elif e["horas_estudio"] >= 3: protec.append("Dedica 5 h o más de estudio semanal")
    if e["aspira_estudios_superiores"] == "No": riesgo.append("No aspira a estudios superiores")
    else: protec.append("Aspira a estudios superiores")
    if e["salidas_amigos"] >= 4: riesgo.append("Muchas salidas con amigos")
    if e["internet_casa"] == "No": riesgo.append("Sin internet en casa")
    if e["apoyo_familiar"] == "Sí": protec.append("Cuenta con apoyo familiar")
    if e["relacion_familiar"] <= 2: riesgo.append("Relación familiar débil")
    if e["actividades_extracurriculares"] == "Sí": protec.append("Participa en actividades extracurriculares")
    return riesgo, protec


def escenarios_mejora(e: dict):
    """Simulación 'qué pasaría si' sobre variables en las que se puede intervenir."""
    cambios = []
    if e["horas_estudio"] < 3: cambios.append(("📚 Aumentar el estudio a 5–10 h semanales", {"horas_estudio": 3}))
    if e["inasistencias"] > 2: cambios.append(("🏫 Reducir las inasistencias a la mitad", {"inasistencias": e["inasistencias"] // 2}))
    if e["reforzamiento_escolar"] == "No": cambios.append(("🧑‍🏫 Incorporarlo al reforzamiento escolar", {"reforzamiento_escolar": "Sí"}))
    if e["apoyo_familiar"] == "No": cambios.append(("👨‍👩‍👧 Involucrar a la familia en las tareas", {"apoyo_familiar": "Sí"}))
    if e["salidas_amigos"] >= 4: cambios.append(("⏰ Equilibrar salidas con amigos", {"salidas_amigos": 2}))
    if e["actividades_extracurriculares"] == "No": cambios.append(("⚽ Participar en el oratorio o talleres", {"actividades_extracurriculares": "Sí"}))
    if e["aspira_estudios_superiores"] == "No": cambios.append(("🎯 Orientación vocacional (meta de estudios superiores)", {"aspira_estudios_superiores": "Sí"}))
    if len(cambios) > 1:
        todo = {}
        for _, c in cambios: todo.update(c)
        cambios.append(("⭐ Plan integral (todas las acciones)", todo))
    return cambios


def footer():
    st.markdown(f'<div class="footer">Proyecto académico · Seminario de Complementación Práctica I · SENATI 2026 · '
                f'Caso de aplicación: {pr.COLEGIO}, {pr.CIUDAD}. Herramienta de apoyo a la tutoría: '
                f'no reemplaza el criterio docente.</div>', unsafe_allow_html=True)


# ============================================================================ páginas
def inicio():
    st.markdown(f"""
    <div class="hero">
      <span class="tag">Sistema de Alerta Temprana Académica</span>
      <h1>Detectar a tiempo, acompañar mejor.</h1>
      <p><b>{pr.COLEGIO}</b> · {pr.CIUDAD}</p>
      <p>Modelos de Machine Learning que estiman el <b>riesgo de desaprobar</b> un área y el <b>promedio final</b>
      de cada estudiante desde el primer bimestre, para que tutoría y coordinación académica intervengan a tiempo.</p>
    </div>""", unsafe_allow_html=True)

    c = st.columns(5)
    kpi(c[0], "Registros analizados", f"{MET['datos']['registros']:,}", "calificaciones por área")
    kpi(c[1], "Estudiantes", MET["datos"]["estudiantes"], "secundaria 1.° a 5.°")
    kpi(c[2], "Tasa de desaprobación", f"{MET['datos']['pct_desaprobados']}%", "promedio final < 11")
    kpi(c[3], "Detección de riesgo", f"{M_CLF['recall']:.0%}", f"recall · {PAQ['mejor_clf']}")
    kpi(c[4], "Error del promedio", f"± {MAE:.2f}", f"puntos (MAE) · {PAQ['mejor_reg']}")

    st.write("")
    a, b, c3 = st.columns(3)
    with a: st.page_link(PAGINAS["individual"], label="Evaluar a un estudiante", icon="🎯")
    with b: st.page_link(PAGINAS["lote"], label="Evaluar una sección completa (CSV)", icon="📋")
    with c3: st.page_link(PAGINAS["dashboard"], label="Explorar el dashboard", icon="📊")

    st.markdown("### ¿Cómo funciona?")
    pasos = [("Datos", "Notas de bimestre, asistencia, hábitos de estudio y contexto familiar del estudiante."),
             ("Modelos", "4 algoritmos de clasificación y 4 de regresión, optimizados con validación cruzada."),
             ("Predicción", "Probabilidad de desaprobar, promedio final estimado y nivel de logro (AD, A, B, C)."),
             ("Intervención", "Factores de riesgo y simulación de acciones de mejora para la tutoría.")]
    cols = st.columns(4)
    for i, (col, (t, d)) in enumerate(zip(cols, pasos), 1):
        col.markdown(f'<div class="step"><div class="n">{i}</div><br><b>{t}</b><p>{d}</p></div>', unsafe_allow_html=True)

    st.write("")
    with st.expander("ℹ️ Sobre los datos utilizados", expanded=False):
        st.markdown(
            "Los modelos se entrenaron con registros **reales y públicos** del *Student Performance Data Set* "
            "(UCI Machine Learning Repository), con **1 044 calificaciones de 662 estudiantes** de secundaria "
            "en Matemática y Lengua. Se **adaptaron al contexto peruano**: grados de 1.° a 5.°, bimestres, nota "
            "aprobatoria 11 y áreas del CNEB. **No son registros oficiales del colegio.** El sistema está listo "
            "para reentrenarse con los datos propios de la institución (SIAGIE o libretas de notas).")
    footer()


def formulario_estudiante(temprana: bool):
    with st.form("form_estudiante", border=True):
        t1, t2, t3, t4 = st.tabs(["📚 Académico", "🧑 Datos personales", "⏱️ Hábitos", "🏠 Familia"])
        with t1:
            c1, c2 = st.columns(2)
            area = c1.segmented_control("Área curricular", ["Matemática", "Comunicación"], default="Matemática")
            grado = c2.select_slider("Grado de secundaria", [1, 2, 3, 4, 5], value=3, format_func=lambda g: f"{g}.°")
            c1, c2 = st.columns(2)
            nota_bim1 = c1.slider("Nota 1.er bimestre", 0, 20, 12)
            nota_bim2 = c2.slider("Nota 2.° bimestre", 0, 20, 12, disabled=temprana,
                                  help="No se usa en el modo de alerta temprana.")
            c1, c2 = st.columns(2)
            cursos = c1.select_slider("Cursos desaprobados en años anteriores", [0, 1, 2, 3], value=0)
            inas = c2.number_input("Inasistencias en el año", 0, 60, 3)
            reforz = st.toggle("Asiste a reforzamiento escolar", value=False)
        with t2:
            c1, c2, c3 = st.columns(3)
            sexo = c1.segmented_control("Sexo", ["F", "M"], default="F",
                                        format_func=lambda s: "Femenino" if s == "F" else "Masculino")
            edad = c2.number_input("Edad", 11, 20, 14)
            turno = c3.segmented_control("Turno", ["Mañana", "Tarde"], default="Mañana")
            c1, c2, c3 = st.columns(3)
            zona = c1.segmented_control("Zona de residencia", ["Urbana", "Rural"], default="Urbana")
            traslado = c2.selectbox("Tiempo de traslado al colegio", list(pr.ESCALA_TRASLADO),
                                    format_func=pr.ESCALA_TRASLADO.get)
            salud = c3.slider("Estado de salud", 1, 5, 4, help="1 = muy malo · 5 = muy bueno")
        with t3:
            c1, c2 = st.columns(2)
            estudio = c1.selectbox("Horas de estudio semanal (fuera de clase)", list(pr.ESCALA_ESTUDIO), index=1,
                                   format_func=pr.ESCALA_ESTUDIO.get)
            aspira = c2.toggle("Aspira a estudios superiores", value=True)
            c1, c2 = st.columns(2)
            salidas = c1.slider("Salidas con amigos", 1, 5, 3, help="1 = muy pocas · 5 = muchas")
            libre = c2.slider("Tiempo libre después de clases", 1, 5, 3)
            c1, c2 = st.columns(2)
            extra = c1.toggle("Actividades extracurriculares (oratorio, deporte, banda)", value=True)
            particulares = c2.toggle("Recibe clases particulares", value=False)
        with t4:
            c1, c2 = st.columns(2)
            madre = c1.selectbox("Educación de la madre", list(pr.NIVEL_EDUCATIVO), index=3,
                                 format_func=pr.NIVEL_EDUCATIVO.get)
            padre = c2.selectbox("Educación del padre", list(pr.NIVEL_EDUCATIVO), index=3,
                                 format_func=pr.NIVEL_EDUCATIVO.get)
            c1, c2, c3 = st.columns(3)
            relacion = c1.slider("Relación familiar", 1, 5, 4, help="1 = muy mala · 5 = excelente")
            apoyo = c2.toggle("Apoyo familiar en tareas", value=True)
            internet = c3.toggle("Internet en casa", value=True)
        enviado = st.form_submit_button("🔍  Analizar estudiante", type="primary", width="stretch")

    si_no = lambda b: "Sí" if b else "No"
    datos = {
        "area": area or "Matemática", "grado": grado, "edad": edad, "sexo": sexo or "F", "turno": turno or "Mañana",
        "zona": zona or "Urbana", "educacion_madre": madre, "educacion_padre": padre, "tiempo_traslado": traslado,
        "horas_estudio": estudio, "cursos_desaprobados": cursos, "reforzamiento_escolar": si_no(reforz),
        "apoyo_familiar": si_no(apoyo), "clases_particulares": si_no(particulares),
        "actividades_extracurriculares": si_no(extra), "aspira_estudios_superiores": si_no(aspira),
        "internet_casa": si_no(internet), "relacion_familiar": relacion, "tiempo_libre": libre,
        "salidas_amigos": salidas, "salud": salud, "inasistencias": int(inas), "nota_bim1": nota_bim1,
        "nota_bim2": nota_bim2 if not temprana else nota_bim1,
    }
    return enviado, datos


def individual():
    page_head("🎯 Evaluar a un estudiante",
              "Completa el perfil y obtén el riesgo de desaprobar, el promedio estimado y acciones sugeridas.")
    momento = st.segmented_control(
        "Momento de la evaluación", ["temprana", "completa"], default="completa",
        format_func=lambda m: "⚡ Alerta temprana (fin del 1.er bimestre)" if m == "temprana"
        else "📘 Fin del 2.° bimestre (mayor precisión)")
    temprana = momento == "temprana"
    if temprana:
        st.caption("Modo alerta temprana: el modelo solo usa la nota del 1.er bimestre "
                   f"(recall {MET['alerta_temprana']['escenarios'][1]['recall']:.0%}).")

    izq, der = st.columns([1.15, 1], gap="large")
    with izq:
        enviado, datos = formulario_estudiante(temprana)
    if enviado:
        st.session_state["eval"] = (datos, temprana)
    if "eval" not in st.session_state:
        with der:
            st.info("👈 Completa los datos del estudiante y pulsa **Analizar estudiante**.", icon="📝")
            st.markdown("**Interpretación del riesgo**")
            st.markdown(f"- 🟢 **Bajo**: probabilidad < {UMBRAL * .6:.0%}\n"
                        f"- 🟠 **Moderado**: entre {UMBRAL * .6:.0%} y {UMBRAL:.0%}\n"
                        f"- 🔴 **Alto**: ≥ {UMBRAL:.0%} (umbral optimizado del modelo)")
        footer(); return

    datos, temprana = st.session_state["eval"]
    umbral = UMBRAL_A if temprana else UMBRAL
    p, n = predecir(pl.DataFrame([datos]), temprana)
    p, n = float(p[0]), float(n[0])
    nivel, color, fondo = nivel_riesgo(p, umbral)
    letra, desc = nivel_logro(n)
    color_n = VERDE if n >= 14 else (AMBAR if n >= 10.5 else ROJO)

    with der:
        with st.container(border=True):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("<div style='text-align:center;font-weight:700;color:#14213D'>Riesgo de desaprobar</div>"
                            f"<div class='ring' style='--p:{p * 100:.0f};--c:{color}'><div class='ring-in'>"
                            f"<div><div class='pct'>{p:.0%}</div><div class='cap'>probabilidad</div></div></div></div>"
                            f"<div style='text-align:center'><span class='badge' style='background:{fondo};color:{color}'>"
                            f"RIESGO {nivel}</span></div>", unsafe_allow_html=True)
            with c2:
                st.markdown("<div style='text-align:center;font-weight:700;color:#14213D'>Promedio final estimado</div>"
                            f"<div style='height:30px'></div><div class='nota-big' style='--c:{color_n}'>{n:.1f}</div>"
                            f"<div class='nota-sub'>de 20 · ± {MAE_A if temprana else MAE:.2f} pts</div>"
                            f"<div style='text-align:center;margin-top:.8rem'><span class='badge' "
                            f"style='background:#EEF2F9;color:{AZUL_OSC}'>Nivel {letra} · {desc}</span></div>",
                            unsafe_allow_html=True)
            st.caption(f"Modelos: {PAQ['mejor_clf']} (clasificación) + {PAQ['mejor_reg']} (regresión)"
                       + (" · modo alerta temprana" if temprana else ""))

        riesgo, protec = factores({**datos, "nota_bim2": None if temprana else datos["nota_bim2"]})
        a, b = st.columns(2)
        with a:
            st.markdown("**⚠️ Factores de riesgo**")
            st.markdown("".join(f"<div class='factor r'>{f}</div>" for f in riesgo) or
                        "<div class='factor p'>Sin factores de riesgo relevantes</div>", unsafe_allow_html=True)
        with b:
            st.markdown("**🛡️ Factores protectores**")
            st.markdown("".join(f"<div class='factor p'>{f}</div>" for f in protec) or
                        "<div class='factor r'>Sin factores protectores identificados</div>", unsafe_allow_html=True)

    st.markdown("### 🎯 Meta académica: ¿qué nota necesita en el próximo bimestre?")
    st.caption("Simulación con el modelo completo: se varía la nota del bimestre siguiente manteniendo el resto del "
               "perfil. Así se fija una meta concreta y alcanzable para el estudiante y su tutor.")
    base_bim = datos["nota_bim1"] if temprana else datos["nota_bim2"]
    curva = pl.DataFrame([{**datos, "nota_bim2": v} for v in range(0, 21)])
    pc, nc = predecir(curva, False)
    curva = pl.DataFrame({"nota_siguiente": list(range(0, 21)), "riesgo": pc, "promedio": np.round(nc, 2)})
    meta = curva.filter((pl.col("riesgo") < UMBRAL) & (pl.col("promedio") >= 10.5))
    a, b = st.columns([1, 2.2], gap="large")
    with a:
        if meta.height == 0:
            st.error("Incluso con 20 el modelo mantiene el riesgo: se requiere intervención integral inmediata.", icon="🚨")
        else:
            nota_meta = int(meta["nota_siguiente"].min())
            fila = curva.filter(pl.col("nota_siguiente") == nota_meta).row(0, named=True)
            st.markdown(f"<div class='kpi'><div class='lbl'>Nota mínima recomendada</div>"
                        f"<div class='val' style='color:{AZUL}'>{nota_meta} / 20</div>"
                        f"<div class='sub'>riesgo {fila['riesgo']:.0%} · promedio estimado {fila['promedio']:.1f}</div></div>",
                        unsafe_allow_html=True)
            st.write("")
            if nota_meta <= base_bim:
                st.success(f"Si mantiene su nivel actual ({base_bim}), se proyecta que aprobará. ✅")
            else:
                st.warning(f"Debe subir **{nota_meta - base_bim} punto(s)** respecto a su última nota ({base_bim}).")
    with b:
        base = alt.Chart(curva).encode(x=alt.X("nota_siguiente:Q", title="Nota del siguiente bimestre",
                                               scale=alt.Scale(domain=[0, 20])))
        linea = base.mark_line(color=ROJO, strokeWidth=3, point=True).encode(
            y=alt.Y("riesgo:Q", title="Riesgo de desaprobar", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("nota_siguiente:Q", title="nota"), alt.Tooltip("riesgo:Q", format=".0%"),
                     alt.Tooltip("promedio:Q", title="promedio est.")])
        regla = alt.Chart(pl.DataFrame({"u": [UMBRAL]})).mark_rule(color=DORADO, strokeDash=[6, 4], strokeWidth=2).encode(y="u:Q")
        st.altair_chart((linea + regla).properties(height=240), width="stretch")

    cambios = escenarios_mejora(datos)
    if cambios:
        lote_c = pl.DataFrame([{**datos, **c} for _, c in cambios])
        ps, ns = predecir(lote_c, temprana)
        utiles = sorted([(t, pp, nn) for (t, _), pp, nn in zip(cambios, ps, ns) if (pp - p) <= -0.01 or (nn - n) >= 0.1],
                        key=lambda x: x[1])
        st.markdown("### 💡 Acciones de acompañamiento sugeridas")
        if not utiles:
            st.info("En este perfil las notas pesan mucho más que los hábitos: la prioridad es el **reforzamiento "
                    "académico** para alcanzar la meta de nota indicada arriba.", icon="📌")
        else:
            st.caption("Estimaciones del modelo al cambiar cada hábito (asociación estadística, no garantía).")
            cols = st.columns(2)
            for i, (titulo, pp, nn) in enumerate(utiles):
                cols[i % 2].markdown(
                    f"<div class='reco'><b>{titulo}</b><br>Riesgo: {p:.0%} → <b style='color:{VERDE}'>{pp:.0%}</b> "
                    f"({(pp - p) * 100:+.1f} pp) · Promedio: {n:.1f} → <b>{nn:.1f}</b> ({nn - n:+.1f})</div>",
                    unsafe_allow_html=True)

    if not temprana:
        with st.expander("🔬 Comparar las predicciones de los 8 modelos entrenados"):
            X = pr.preprocesar(pl.DataFrame([datos])).select(pr.FEATURES)
            comp = pl.DataFrame({
                "Modelo": list(PAQ["clf"]) + list(PAQ["reg"]),
                "Tipo": ["Clasificación"] * len(PAQ["clf"]) + ["Regresión"] * len(PAQ["reg"]),
                "Resultado": [f"{m.predict_proba(X)[0, 1]:.1%} de riesgo" for m in PAQ["clf"].values()]
                             + [f"{float(np.clip(m.predict(X)[0], 0, 20)):.2f} / 20" for m in PAQ["reg"].values()],
                "Seleccionado": ["⭐" if k == PAQ["mejor_clf"] else "" for k in PAQ["clf"]]
                                + ["⭐" if k == PAQ["mejor_reg"] else "" for k in PAQ["reg"]],
            })
            st.dataframe(comp, hide_index=True, width="stretch")
    footer()


def lote():
    page_head("📋 Evaluar una sección completa",
              "Sube un CSV con varios estudiantes y obtén el semáforo de riesgo de toda la sección.")
    c1, c2, c3 = st.columns(3)
    with c1.container(border=True):
        st.markdown("**1 · Descarga la plantilla**")
        st.caption("Columnas requeridas, con 3 estudiantes de ejemplo.")
        st.download_button("⬇️ plantilla_estudiantes.csv", pr.plantilla_csv().write_csv().encode("utf-8"),
                           "plantilla_estudiantes.csv", "text/csv", width="stretch")
    with c2.container(border=True):
        st.markdown("**2 · Sube el archivo**")
        archivo = st.file_uploader("CSV de estudiantes", type="csv", label_visibility="collapsed")
    with c3.container(border=True):
        st.markdown("**3 · O prueba con datos de ejemplo**")
        st.caption("40 registros del dataset, sin la nota final.")
        ejemplo = st.toggle("Usar sección de ejemplo", value=archivo is None)

    if archivo is not None:
        try:
            datos = pl.read_csv(io.BytesIO(archivo.getvalue()))
        except Exception as e:  # noqa: BLE001
            st.error(f"No se pudo leer el CSV: {e}"); return
    elif ejemplo:
        datos = DF.sample(40, seed=7).drop("promedio_final", "desaprobado")
    else:
        st.info("Sube un archivo o activa la sección de ejemplo."); footer(); return

    temprana = "nota_bim2" not in datos.columns
    faltan = pr.validar_columnas(datos, pr.FEATURES_ALERTA if temprana else pr.FEATURES)
    if faltan:
        st.error(f"Faltan columnas en el CSV: {', '.join(faltan)}"); footer(); return
    if temprana:
        st.warning("El archivo no tiene `nota_bim2`: se usa el **modelo de alerta temprana** (solo 1.er bimestre).")
        datos = datos.with_columns(pl.col("nota_bim1").alias("nota_bim2"))

    umbral = UMBRAL_A if temprana else UMBRAL
    p, n = predecir(datos, temprana)
    if "id_estudiante" not in datos.columns:
        datos = datos.with_row_index("id_estudiante", offset=1).with_columns(pl.col("id_estudiante").cast(pl.String))
    res = datos.select("id_estudiante", "area", "grado", "nota_bim1", "inasistencias", "cursos_desaprobados").with_columns(
        pl.Series("riesgo", p), pl.Series("promedio_estimado", np.round(n, 1)),
    ).with_columns(
        pl.when(pl.col("riesgo") >= umbral).then(pl.lit("🔴 Alto"))
          .when(pl.col("riesgo") >= umbral * .6).then(pl.lit("🟠 Moderado"))
          .otherwise(pl.lit("🟢 Bajo")).alias("semaforo"),
        pl.col("promedio_estimado").map_elements(lambda x: nivel_logro(x)[0], return_dtype=pl.String).alias("logro"),
    ).sort("riesgo", descending=True)

    k = st.columns(4)
    kpi(k[0], "Estudiantes evaluados", res.height)
    kpi(k[1], "Riesgo alto", (res["semaforo"] == "🔴 Alto").sum(), f"{(res['semaforo'] == '🔴 Alto').mean():.0%} de la sección")
    kpi(k[2], "Riesgo moderado", (res["semaforo"] == "🟠 Moderado").sum())
    kpi(k[3], "Promedio estimado", f"{res['promedio_estimado'].mean():.1f}", "de la sección")
    st.write("")

    izq, der = st.columns([2.6, 1], gap="large")
    with izq:
        filtro = st.pills("Filtrar por semáforo", ["🔴 Alto", "🟠 Moderado", "🟢 Bajo"], selection_mode="multi",
                          default=["🔴 Alto", "🟠 Moderado", "🟢 Bajo"])
        vista = res.filter(pl.col("semaforo").is_in(filtro or []))
        st.dataframe(vista, hide_index=True, width="stretch", height=420, column_config={
            "id_estudiante": st.column_config.TextColumn("Código", width="small"), "area": "Área", "grado": st.column_config.NumberColumn("Grado", format="%d°"),
            "nota_bim1": st.column_config.NumberColumn("Bim. 1", format="%d"),
            "inasistencias": st.column_config.NumberColumn("Faltas", format="%d"),
            "cursos_desaprobados": st.column_config.NumberColumn("Desap. prev.", format="%d", width="small"),
            "riesgo": st.column_config.ProgressColumn("Riesgo", format="percent", min_value=0, max_value=1, width="medium"),
            "promedio_estimado": st.column_config.NumberColumn("Promedio est.", format="%.1f"),
            "semaforo": "Semáforo", "logro": "Logro"})
        st.download_button("⬇️ Descargar resultados (CSV)", res.write_csv().encode("utf-8"),
                           "resultados_alerta_temprana.csv", "text/csv", type="primary")
    with der:
        conteo = res.group_by("semaforo").len().with_columns(pl.col("semaforo").str.slice(2).alias("nivel"))
        donut = alt.Chart(conteo).mark_arc(innerRadius=60, stroke="#fff").encode(
            theta="len:Q",
            color=alt.Color("nivel:N", scale=alt.Scale(domain=["Alto", "Moderado", "Bajo"],
                                                          range=[ROJO, AMBAR, VERDE]), legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["nivel", alt.Tooltip("len:Q", title="estudiantes")]).properties(height=300, title="Distribución del riesgo")
        st.altair_chart(donut, width="stretch")
    footer()


def dashboard():
    page_head("📊 Dashboard académico", "Explora los datos con filtros interactivos.")
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.2, 1.6, 1, 1])
        areas = c1.pills("Área", ["Matemática", "Comunicación"], selection_mode="multi", default=["Matemática", "Comunicación"])
        grados = c2.pills("Grado", [1, 2, 3, 4, 5], selection_mode="multi", default=[1, 2, 3, 4, 5],
                          format_func=lambda g: f"{g}.°")
        turnos = c3.pills("Turno", ["Mañana", "Tarde"], selection_mode="multi", default=["Mañana", "Tarde"])
        zonas = c4.pills("Zona", ["Urbana", "Rural"], selection_mode="multi", default=["Urbana", "Rural"])
    d = DF.filter(pl.col("area").is_in(areas or []) & pl.col("grado").is_in([float(g) for g in (grados or [])])
                  & pl.col("turno").is_in(turnos or []) & pl.col("zona").is_in(zonas or []))
    if d.height == 0:
        st.warning("No hay registros con esos filtros."); return
    d = d.with_columns(pl.when(pl.col("desaprobado") == 1).then(pl.lit("Desaprobado")).otherwise(pl.lit("Aprobado")).alias("condicion"))

    k = st.columns(4)
    kpi(k[0], "Registros", f"{d.height:,}", f"{d['id_estudiante'].n_unique()} estudiantes")
    kpi(k[1], "Promedio final", f"{d['promedio_final'].mean():.2f}", "escala 0 - 20")
    kpi(k[2], "% desaprobados", f"{d['desaprobado'].mean():.1%}", "promedio < 11")
    kpi(k[3], "Inasistencias", f"{d['inasistencias'].mean():.1f}", "promedio por estudiante")
    st.write("")
    escala = alt.Scale(domain=["Aprobado", "Desaprobado"], range=[VERDE, ROJO])

    a, b = st.columns(2, gap="large")
    with a, st.container(border=True):
        h = alt.Chart(d).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("promedio_final:Q", bin=alt.Bin(step=1), title="Promedio final"),
            y=alt.Y("count():Q", title="Registros"), color=alt.Color("condicion:N", scale=escala, title=None),
            tooltip=[alt.Tooltip("count():Q", title="registros")]).properties(height=300, title="Distribución del promedio final")
        st.altair_chart(h, width="stretch")
    with b, st.container(border=True):
        t = d.group_by("grado", "area").agg((pl.col("desaprobado").mean() * 100).round(1).alias("pct"), pl.len().alias("n"))
        bar = alt.Chart(t).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("grado:O", title="Grado", axis=alt.Axis(labelExpr="datum.value + '.°'", labelAngle=0)),
            xOffset="area:N", y=alt.Y("pct:Q", title="% desaprobados"),
            color=alt.Color("area:N", scale=alt.Scale(range=[AZUL, DORADO]), title=None),
            tooltip=["grado", "area", "pct", "n"]).properties(height=300, title="% de desaprobados por grado y área")
        st.altair_chart(bar, width="stretch")
    a, b = st.columns(2, gap="large")
    with a, st.container(border=True):
        sc = alt.Chart(d).mark_circle(size=55, opacity=.55).encode(
            x=alt.X("nota_bim1:Q", title="Nota 1.er bimestre", scale=alt.Scale(domain=[0, 20])),
            y=alt.Y("promedio_final:Q", title="Promedio final", scale=alt.Scale(domain=[0, 20])),
            color=alt.Color("condicion:N", scale=escala, title=None),
            tooltip=["id_estudiante", "area", "nota_bim1", "nota_bim2", "promedio_final", "inasistencias"]
        ).properties(height=300, title="1.er bimestre vs. promedio final").interactive()
        st.altair_chart(sc, width="stretch")
    with b, st.container(border=True):
        var = st.selectbox("Comparar el promedio según…", ["horas_estudio", "cursos_desaprobados", "aspira_estudios_superiores",
                           "reforzamiento_escolar", "internet_casa", "apoyo_familiar", "salidas_amigos", "relacion_familiar"],
                           format_func=pr.ETIQUETAS.get)
        bx = alt.Chart(d.with_columns(pl.col(var).cast(pl.String))).mark_boxplot(size=36, color=AZUL).encode(
            x=alt.X(f"{var}:N", title=pr.ETIQUETAS[var], axis=alt.Axis(labelAngle=0)),
            y=alt.Y("promedio_final:Q", title="Promedio final")).properties(height=250)
        st.altair_chart(bx, width="stretch")
    with st.expander("🗂️ Ver datos filtrados (Polars)"):
        st.dataframe(d.drop("condicion"), width="stretch", height=320)
    footer()


def modelos():
    page_head("🧠 Modelos y métricas", "Cómo se entrenaron, compararon y seleccionaron los modelos.")
    tabs = st.tabs(["Clasificación", "Regresión", "Alerta temprana", "Metodología"])
    fig = lambda f: str(pr.RUTA_FIGURAS / f)
    with tabs[0]:
        mc = pl.DataFrame(MET["clasificacion"]["metricas"]).drop("seg")
        st.success(f"**Modelo seleccionado: {MET['clasificacion']['mejor']}**: mayor F1 en validación cruzada agrupada · "
                   f"umbral de decisión optimizado = {MET['clasificacion']['umbral']:.2f}", icon="⭐")
        st.dataframe(mc, hide_index=True, width="stretch", column_config={
            c: st.column_config.NumberColumn(format="%.3f") for c in mc.columns if c != "modelo"})
        a, b = st.columns([1, 1], gap="large")
        with a:
            mce = mc.with_columns((pl.col("f1_cv") - pl.col("f1_cv_std")).alias("lo"),
                                  (pl.col("f1_cv") + pl.col("f1_cv_std")).alias("hi"))
            eje_y = alt.Y("modelo:N", sort=alt.SortField("f1_cv", order="descending"), title=None,
                          axis=alt.Axis(labelLimit=200))
            err = alt.Chart(mce).mark_rule(color=DORADO, strokeWidth=3).encode(
                y=eje_y, x=alt.X("lo:Q", title="F1 en validación cruzada (media ± desv.)", scale=alt.Scale(zero=False)),
                x2="hi:Q")
            pts = alt.Chart(mce).mark_circle(size=170, color=AZUL, opacity=1).encode(
                y=eje_y, x="f1_cv:Q", tooltip=["modelo", "f1_cv", "f1_cv_std"])
            st.altair_chart((err + pts).properties(height=220, title="Estabilidad en validación cruzada (5 folds)"),
                            width="stretch")
        with b:
            imp = pl.DataFrame(MET["clasificacion"]["importancia"]).head(8).with_columns(
                pl.col("variable").replace_strict(pr.ETIQUETAS, default=pl.col("variable")).alias("variable"))
            st.altair_chart(alt.Chart(imp).mark_bar(color=DORADO, cornerRadiusEnd=4).encode(
                y=alt.Y("variable:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)), x=alt.X("importancia:Q", title="Caída del F1 al permutar"),
                tooltip=["variable", "importancia"]).properties(height=220, title="Variables más importantes"), width="stretch")
        st.image(fig("04_matrices_confusion.png"))
        a, b = st.columns(2)
        a.image(fig("05_roc_pr.png")); b.image(fig("06_umbral_calibracion.png"))
    with tabs[1]:
        mr = pl.DataFrame(MET["regresion"]["metricas"])
        st.success(f"**Modelo seleccionado: {MET['regresion']['mejor']}**: menor RMSE en validación cruzada agrupada", icon="⭐")
        st.dataframe(mr, hide_index=True, width="stretch", column_config={
            c: st.column_config.NumberColumn(format="%.3f") for c in mr.columns if c != "modelo"})
        st.image(fig("08_real_vs_predicho.png"))
        st.image(fig("09_residuos_importancia_reg.png"))
    with tabs[2]:
        es = pl.DataFrame(MET["alerta_temprana"]["escenarios"])
        st.markdown("¿Cuánto se pierde al predecir **solo con el 1.er bimestre**? Muy poco: el sistema sigue detectando a "
                    f"**{es['recall'][1]:.0%}** de los estudiantes que desaprobarán.")
        st.dataframe(es, hide_index=True, width="stretch")
        st.image(fig("10_alerta_temprana.png"))
    with tabs[3]:
        st.markdown(f"""
1. **Datos**: 1 044 registros (662 estudiantes) en CSV, cargados y transformados con **Polars**.
2. **Calidad**: sin nulos ni duplicados; promedio 0 (abandono) excluido en regresión; *winsorización* de inasistencias > 40.
3. **Pipeline** de scikit-learn: `ColumnTransformer` (StandardScaler + OneHotEncoder), sin fuga de datos.
4. **Validación agrupada por estudiante** (`StratifiedGroupKFold` / `GroupKFold`, 5 folds) y 20 % de prueba.
5. **GridSearchCV** sobre 4 algoritmos por tarea, con F1 (clasificación) y RMSE (regresión).
6. **Ajuste del umbral** con predicciones *out-of-fold*, **calibración** e **importancia por permutación**.
7. **Persistencia** con joblib y **despliegue** con Streamlit.

**Hiperparámetros elegidos**
""")
        a, b = st.columns(2)
        a.json(MET["clasificacion"]["parametros"]); b.json(MET["regresion"]["parametros"])
        st.image(fig("00_diagrama_flujo.png"))
    footer()


def acerca():
    page_head("ℹ️ Acerca del proyecto", "Proyecto final del curso Seminario de Complementación Práctica I.")
    a, b = st.columns([1.3, 1], gap="large")
    with a:
        st.markdown(f"""
**Estudiante:** Moises Arjhun Fabiano Yaurivilca Centeno · ID 001529569
**Institución:** SENATI · Escuela de Desarrollo de Software · Ingeniería de Software · Semestre IV
**Caso de aplicación:** {pr.COLEGIO}, {pr.CIUDAD}

#### Problema
El desaprobado de un área suele detectarse al cierre del año. Este sistema permite anticiparlo desde el **primer bimestre**
para priorizar la **tutoría**, el **reforzamiento escolar** y la **comunicación con las familias**, en línea con el
acompañamiento personal que caracteriza a la educación salesiana.

#### Origen de los datos
*Student Performance Data Set*, UCI Machine Learning Repository (P. Cortez y A. Silva, 2008), con registros reales y
públicos **adaptados al contexto de la secundaria peruana**. No son registros oficiales del colegio: para su uso
real hay que reentrenar los modelos con datos de la institución, sin cambiar el código.

#### Uso responsable
La predicción es una **herramienta de apoyo** que no etiqueta ni sanciona al estudiante. Toda alerta debe ser
revisada por el tutor. Los datos personales de menores deben tratarse conforme a la Ley N.° 29733 de Protección
de Datos Personales.
""")
    with b, st.container(border=True):
        st.markdown("**🧰 Tecnologías**")
        for t, d in [("Python + Jupyter", "análisis y entrenamiento"), ("Polars", "carga y transformación de datos"),
                     ("NumPy", "cálculo numérico"), ("scikit-learn", "modelos, pipelines y validación"),
                     ("Matplotlib · Seaborn", "gráficas del análisis"), ("Altair", "gráficos interactivos de la app"),
                     ("Joblib", "persistencia de modelos"), ("Streamlit", "aplicación web y despliegue")]:
            st.markdown(f"- **{t}**: {d}")
        st.markdown(f"**Versiones:** scikit-learn {MET['versiones']['scikit-learn']} · polars {MET['versiones']['polars']}")
    footer()


# ============================================================================ navegación
PAGINAS = {
    "inicio": st.Page(inicio, title="Inicio", icon="🏠", default=True),
    "individual": st.Page(individual, title="Evaluar estudiante", icon="🎯", url_path="evaluar"),
    "lote": st.Page(lote, title="Evaluación por lote", icon="📋", url_path="lote"),
    "dashboard": st.Page(dashboard, title="Dashboard", icon="📊", url_path="dashboard"),
    "modelos": st.Page(modelos, title="Modelos y métricas", icon="🧠", url_path="modelos"),
    "acerca": st.Page(acerca, title="Acerca del proyecto", icon="ℹ️", url_path="acerca"),
}
with st.sidebar:
    st.markdown(f"<div class='brand'><div class='s'>SISTEMA DE ALERTA TEMPRANA</div>"
                f"<div class='t'>🎓 {pr.COLEGIO}</div><div style='font-size:.8rem;opacity:.8'>{pr.CIUDAD}</div></div>",
                unsafe_allow_html=True)
nav = st.navigation({"Predicción": [PAGINAS["inicio"], PAGINAS["individual"], PAGINAS["lote"]],
                     "Análisis": [PAGINAS["dashboard"], PAGINAS["modelos"]],
                     "Proyecto": [PAGINAS["acerca"]]})
with st.sidebar:
    st.markdown("---")
    st.caption(f"Modelos: {PAQ['mejor_clf']} + {PAQ['mejor_reg']}  \nUmbral de alerta: {UMBRAL:.2f}")
nav.run()
