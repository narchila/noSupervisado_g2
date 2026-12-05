"""Consola de Control y Semáforo de Riesgo del Grupo 2."""

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from pymongo import MongoClient
from pymongo.errors import PyMongoError


MODEL_PATH = Path(__file__).with_name("modelo_riesgo_g2.joblib")
COLORES = {"Verde": "#2e7d32", "Amarillo": "#a65d00", "Rojo": "#c62828"}
VEREDICTOS = {
    "Verde": ("Aprobadas", "#5ce2bc", "Aprobación automática"),
    "Amarillo": ("En revisión", "#ffca78", "Revisión manual"),
    "Rojo": ("Bloqueadas", "#ff929d", "Bloqueo preventivo"),
}
VARIABLES = {
    "total_log": "Monto de la orden",
    "tiempo_entrega_dias": "Tiempo de entrega",
    "desviacion_pct": "Descuadre de facturación",
    "num_lineas": "Líneas de productos",
    "densidad_items": "Unidades por línea",
    "dias_desde_anterior": "Días desde la compra anterior",
    "ordenes_cliente_30d": "Compras en los últimos 30 días",
}
REGLAS = {
    "Q1_entrega_negativa": "Entrega negativa",
    "Q2_total_nulo": "Total nulo",
    "Q3_descuadre_items": "Descuadre de ítems",
    "Q4_riesgo_rojo": "Bloqueo preventivo",
}

ESTILOS = """
<style>
.resumen-riesgo {
    --fondo: #112039;
    --borde: #405773;
    --secundario: #bed0e5;
    padding: clamp(1.2rem, 3vw, 2rem) clamp(1.2rem, 4vw, 2.7rem);
    background: var(--fondo);
    color: #f5f8ff;
    border: 1px solid #304660;
    border-radius: 1.05rem;
    font-family: Aptos, Inter, system-ui, sans-serif;
}
.resumen-riesgo h1, .resumen-riesgo p, .resumen-riesgo dl, .resumen-riesgo dd { margin: 0; padding: 0; }
.resumen-riesgo h1 {
    color: #f5f8ff; font-size: clamp(1.85rem, 4.2vw, 3.25rem); line-height: 1.04;
    letter-spacing: -.045em; font-weight: 760; text-wrap: balance;
}
.resumen-riesgo .contexto { color: var(--secundario); margin-top: .65rem; }
.cabecera-riesgo { display: grid; grid-template-columns: minmax(0, 1fr) auto; align-items: end; gap: 1.4rem; }
.monto-retenido { border-left: 1px solid var(--borde); padding-left: 1.35rem; }
.monto-retenido strong {
    display: block; color: #ffacb3; font-size: clamp(1.45rem, 3.35vw, 2.65rem);
    font-weight: 730; line-height: 1.12; letter-spacing: -.035em; font-variant-numeric: tabular-nums;
}
.monto-retenido span { color: var(--secundario); font-size: .82rem; }
.distribucion-riesgo { margin-top: 1.45rem; }
.banda-riesgo { display: flex; min-height: .48rem; overflow: hidden; border-radius: .25rem; background: #405773; }
.banda-riesgo span { background: var(--tono); flex: var(--proporcion) 0 0; min-width: 0; }
.resumen-riesgo .leyenda-riesgo { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .7rem; margin-top: .75rem; }
.leyenda-riesgo dt { display: flex; align-items: center; gap: .42rem; font-size: .84rem; color: var(--secundario); }
.leyenda-riesgo dt::before { content: ''; width: .49rem; height: .49rem; border-radius: .12rem; background: var(--tono); }
.leyenda-riesgo strong { color: #f5f8ff; font-variant-numeric: tabular-nums; margin-right: .4rem; }
.leyenda-riesgo dd span { color: var(--secundario); font-size: .82rem; }
.lectura-riesgo {
    --marcador: #ecf3fc;
    background: #16263e; color: #f5f8ff; border: 1px solid #405773;
    border-radius: .8rem; padding: 1rem 1.15rem; font-family: Aptos, Inter, system-ui, sans-serif;
}
.lectura-riesgo .lectura-cifra { display: flex; justify-content: space-between; align-items: baseline; gap: .6rem; flex-wrap: wrap; }
.lectura-cifra span, .lectura-riesgo .escala-etiquetas { color: #c2d3e8; font-size: .8rem; }
.lectura-cifra strong { color: #f5f8ff; font-size: 1.75rem; line-height: 1; font-variant-numeric: tabular-nums; }
.escala-riesgo { margin: .85rem .14rem .4rem; position: relative; }
.escala-riesgo .indicador {
    position: absolute; left: var(--puntaje); top: 50%; width: .85rem; height: .85rem;
    transform: translate(-50%, -50%); border-radius: 50%; background: var(--marcador); border: 2px solid #112039;
}
.escala-etiquetas { display: flex; flex-wrap: wrap; gap: .25rem 1rem; }
.escala-etiquetas span { display: inline-flex; align-items: center; gap: .38rem; }
.escala-etiquetas span::before { content: ''; width: .42rem; height: .42rem; border-radius: .1rem; background: var(--tono); }
.st-key-evaluar_orden button { background: #12675e; border-color: #12675e; color: #fff; }
.st-key-evaluar_orden button:hover { background: #0e554e; border-color: #0e554e; color: #fff; }
.st-key-evaluar_orden button:focus-visible { outline: 2px solid #16897b; outline-offset: 3px; }
@media (max-width: 710px) {
    .cabecera-riesgo { grid-template-columns: 1fr; gap: .9rem; }
    .monto-retenido { border-left: 0; border-top: 1px solid var(--borde); padding: .75rem 0 0; }
    .distribucion-riesgo { margin-top: .95rem; }
    .resumen-riesgo .leyenda-riesgo { gap: .25rem; }
    .leyenda-riesgo dt { gap: .25rem; font-size: .75rem; }
    .leyenda-riesgo dd span { display: block; }
}
</style>
"""


def limpiar_num(expr):
    """Convierte texto como '$47.38' o '1,200' a número; si no puede, devuelve null."""
    return {"$convert": {
        "input": {"$trim": {"input": {"$replaceAll": {
            "input": {"$replaceAll": {"input": {"$toString": expr},
                                      "find": {"$literal": "$"}, "replacement": ""}},
            "find": ",", "replacement": ""}}}},
        "to": "double", "onError": None, "onNull": None}}

PIPELINE = [
    # 1. Limpieza de tipos en total e ítems
    {"$addFields": {
        "total_num": limpiar_num("$total_orden"),
        "items_limpios": {"$map": {
            "input": {"$ifNull": ["$items", []]}, "as": "it",
            "in": {"cant": limpiar_num("$$it.cantidad"),
                   "precio": limpiar_num("$$it.precio_unit")}}}
    }},
    # 2. Suma facturada por ítems, líneas y unidades
    {"$addFields": {
        "suma_items": {"$sum": {"$map": {"input": "$items_limpios", "as": "x",
            "in": {"$multiply": [{"$ifNull": ["$$x.cant", 0]}, {"$ifNull": ["$$x.precio", 0]}]}}}},
        "num_lineas": {"$size": "$items_limpios"},
        "unidades_totales": {"$sum": "$items_limpios.cant"},
    }},
    # 3. Desviación, densidad y banderas de calidad
    {"$addFields": {
        "desviacion_abs": {"$abs": {"$subtract": ["$total_num", "$suma_items"]}},
        "densidad_items": {"$cond": [{"$gt": ["$num_lineas", 0]},
                                     {"$divide": ["$unidades_totales", "$num_lineas"]}, 0]},
        "entrega_negativa": {"$cond": [{"$lt": ["$tiempo_entrega_dias", 0]}, 1, 0]},
        "total_nulo": {"$cond": [{"$eq": ["$total_num", None]}, 1, 0]},
    }},
    {"$addFields": {"desviacion_pct": {"$cond": [{"$gt": ["$suma_items", 0]},
        {"$multiply": [{"$divide": [{"$ifNull": ["$desviacion_abs", 0]}, "$suma_items"]}, 100]}, 0]}}},
    # 4. Velocidad de recompra por cliente (funciones de ventana)
    {"$setWindowFields": {
        "partitionBy": "$id_cliente", "sortBy": {"fecha_orden": 1},
        "output": {
            "fecha_anterior": {"$shift": {"output": "$fecha_orden", "by": -1}},
            "ordenes_cliente_30d": {"$count": {}, "window": {"range": [-30, 0], "unit": "day"}},
        }}},
    {"$addFields": {"dias_desde_anterior": {"$dateDiff": {
        "startDate": "$fecha_anterior", "endDate": "$fecha_orden", "unit": "day"}}}},
    # 5. Solo lo necesario
    {"$project": {
        "_id": 1, "id_cliente": 1, "fecha_orden": 1, "canal_venta": 1, "metodo_pago": 1,
        "estado": 1, "tiempo_entrega_dias": 1, "total_orden": "$total_num", "suma_items": 1,
        "desviacion_abs": 1, "desviacion_pct": 1, "num_lineas": 1, "unidades_totales": 1,
        "densidad_items": 1, "entrega_negativa": 1, "total_nulo": 1,
        "dias_desde_anterior": 1, "ordenes_cliente_30d": 1}},
]


@st.cache_resource
def cargar_modelo(ruta: Path, fecha_modificacion: int) -> dict:
    """Vuelve a cargar el artefacto si el notebook lo regeneró."""
    return joblib.load(ruta)


@st.cache_data(ttl=300)
def cargar_ordenes(uri: str) -> pd.DataFrame:
    with MongoClient(uri, serverSelectionTimeoutMS=8000, timeoutMS=10000) as client:
        ordenes = client["ecommerce_taller"]["ordenes"]
        return pd.DataFrame(list(ordenes.aggregate(PIPELINE, allowDiskUse=True)))


def puntuar(ordenes, modelo):
    df = ordenes.copy()
    for columna in ("canal_venta", "metodo_pago"):
        df[columna] = df[columna].astype(str).str.strip().str.lower()
    df["metodo_pago"] = df["metodo_pago"].replace(modelo["mapa_metodo"])
    df["total_log"] = np.log1p(df["total_orden"].clip(lower=0))
    columnas = modelo["columnas_modelo"]
    X = df[columnas].astype(float).fillna(modelo["medianas"])
    escaladas = modelo["scaler"].transform(X)

    puntos_if = -modelo["isolation_forest"].score_samples(escaladas)
    puntos_lof = -modelo["lof"].score_samples(escaladas)
    ref_if, ref_lof = modelo["ref_if"], modelo["ref_lof"]
    percentil_if = np.searchsorted(ref_if, puntos_if, side="right") / len(ref_if)
    percentil_lof = np.searchsorted(ref_lof, puntos_lof, side="right") / len(ref_lof)
    distancias, _ = modelo["nn_core"].kneighbors(escaladas)
    ruido = distancias[:, 0] > modelo["eps"]
    pesos = modelo["pesos"]
    df["score_riesgo"] = 100 * (pesos["if"] * percentil_if + pesos["lof"] * percentil_lof + pesos["dbscan"] * ruido)
    desviaciones = pd.DataFrame(escaladas, columns=columnas, index=df.index)
    df["variables_criticas"] = desviaciones.abs().apply(lambda fila: ", ".join(fila.nlargest(2).index), axis=1)
    return df


@st.cache_data(ttl=300, max_entries=8, show_spinner=False)
def puntuar_historico(ordenes, ruta_modelo, revision_modelo, _modelo):
    return puntuar(ordenes, _modelo)


def aplicar_semaforo(ordenes, umbrales, limite_descuadre):
    revision, bloqueo = umbrales
    score = ordenes["score_riesgo"]
    rojo = (score >= bloqueo) | (ordenes["desviacion_pct"] > limite_descuadre)
    amarillo = (score >= revision) | (ordenes["tiempo_entrega_dias"] < 0) | (ordenes["total_nulo"] == 1)
    return ordenes.assign(veredicto=np.select([rojo, amarillo], ["Rojo", "Amarillo"], default="Verde"))


def numero_es(valor, decimales=0):
    return f"{valor:,.{decimales}f}".translate(str.maketrans(",.", ".,"))


def banda_riesgo(fracciones):
    tramos = "".join(
        f'<span style="--tono:{tono};--proporcion:{fraccion:.8f}"></span>'
        for (_, tono, _), fraccion in zip(VEREDICTOS.values(), fracciones)
    )
    return f'<div class="banda-riesgo" aria-hidden="true">{tramos}</div>'


def mostrar_resumen(destino, ordenes):
    grupos = ordenes.groupby("veredicto").agg(cantidad=("veredicto", "size"), monto=("total_orden", "sum"))
    grupos = grupos.reindex(VEREDICTOS, fill_value=0)
    totales = grupos["cantidad"]
    porcentajes = totales / len(ordenes) * 100
    leyenda = "".join(
        f'<div style="--tono:{tono}"><dt>{etiqueta}</dt><dd><strong>{numero_es(totales[nivel])}</strong>'
        f'<span>{numero_es(porcentajes[nivel], 1)} %</span></dd></div>'
        for nivel, (etiqueta, tono, _) in VEREDICTOS.items()
    )
    destino.html(f"""
        <section class="resumen-riesgo" aria-labelledby="titulo-riesgo">
            <div class="cabecera-riesgo">
                <div>
                    <h1 id="titulo-riesgo">Consola de riesgo de órdenes</h1>
                    <p class="contexto">{numero_es(len(ordenes))} órdenes evaluadas en MongoDB Atlas</p>
                </div>
                <div class="monto-retenido">
                    <span>Monto retenido</span>
                    <strong>${numero_es(grupos.loc['Rojo', 'monto'], 2)}</strong>
                    <span>${numero_es(grupos.loc['Amarillo', 'monto'], 2)} en revisión</span>
                </div>
            </div>
            <div class="distribucion-riesgo">
                {banda_riesgo(porcentajes)}
                <dl class="leyenda-riesgo">{leyenda}</dl>
            </div>
        </section>
    """)


def mostrar_escala(umbrales, score=None):
    revision, bloqueo = umbrales
    dato = (
        f'<strong>{numero_es(score, 1)} / 100</strong>' if score is not None
        else '<span>Pendiente de evaluación</span>'
    )
    indicador = ''
    if score is not None:
        indicador = f'<span class="indicador" style="--puntaje:{score:.3f}%" aria-hidden="true"></span>'
    st.html(f"""
        <div class="lectura-riesgo">
            <div class="lectura-cifra"><span>Puntaje de riesgo</span>{dato}</div>
            <div class="escala-riesgo">
                {banda_riesgo((revision, bloqueo - revision, 100 - bloqueo))}{indicador}
            </div>
            <div class="escala-etiquetas">
                <span style="--tono:{VEREDICTOS['Amarillo'][1]}">Revisión ≥ {numero_es(revision, 1)}</span>
                <span style="--tono:{VEREDICTOS['Rojo'][1]}">Bloqueo ≥ {numero_es(bloqueo, 1)}</span>
            </div>
        </div>
    """)


def doble_validacion(df, lift_minimo, volumen_minimo):
    alerta = df["veredicto"] != "Verde"
    tasa_global = alerta.mean()
    canales = (
        df.assign(alerta=alerta, monto_alerta=df["total_orden"].where(alerta, 0).fillna(0))
        .groupby(["canal_venta", "metodo_pago"])
        .agg(ordenes=("_id", "count"), pct_alerta=("alerta", "mean"), monto_en_riesgo=("monto_alerta", "sum"))
        .reset_index()
    )
    canales["lift"] = canales["pct_alerta"] / tasa_global if tasa_global else 0.0
    requiere = (canales["lift"] >= lift_minimo) & (canales["ordenes"] >= volumen_minimo)
    canales["doble_validacion"] = np.where(requiere, "Requerida", "Estándar")
    return canales.sort_values("monto_en_riesgo", ascending=False), tasa_global


def mostrar_evaluador(df, modelo, umbrales, combinaciones):
    entrada, lectura = st.columns([1.65, 1], gap="large")
    with entrada:
        st.header("Evaluar una orden")
        with st.form("form_orden"):
            st.markdown("**Facturación y entrega**")
            c1, c2, c3 = st.columns(3, vertical_alignment="bottom")
            total = c1.number_input("Total de la orden ($)", min_value=0.0, value=4000.0, step=50.0, key="total")
            suma = c2.number_input("Suma de ítems ($)", min_value=0.0, value=4000.0, step=50.0, key="suma")
            entrega = c3.number_input("Entrega (días)", value=30, key="entrega")
            c1, c2 = st.columns(2, vertical_alignment="bottom")
            lineas = c1.number_input("Líneas de productos", min_value=1, value=3, key="lineas")
            unidades = c2.number_input("Unidades totales", min_value=1, value=6, key="unidades")

            st.markdown("**Cliente y pago**")
            c1, c2 = st.columns(2, vertical_alignment="bottom")
            dias = c1.number_input("Días desde la última compra", min_value=0, value=60, key="dias")
            ordenes_30d = c2.number_input("Compras en los últimos 30 días", min_value=1, value=1, key="compras_30d")
            c1, c2 = st.columns(2)
            canal = c1.selectbox("Canal de venta", sorted(df["canal_venta"].unique()), key="canal")
            metodo = c2.selectbox("Método de pago", sorted(df["metodo_pago"].unique()), key="metodo")
            evaluar = st.form_submit_button("Evaluar orden", key="evaluar_orden", type="primary", icon=":material/fact_check:")

        if evaluar:
            st.session_state.pop("orden_evaluada", None)
            if unidades < lineas:
                st.warning("Ingresa al menos una unidad por cada línea de productos.")
            elif suma == 0 and total > 0:
                st.warning("Ingresa una suma de ítems mayor que cero para calcular el descuadre de esta orden.")
            else:
                descuadre = abs(total - suma) / suma * 100 if suma else 0.0
                nueva = pd.DataFrame([{
                    "total_orden": total, "tiempo_entrega_dias": entrega, "desviacion_pct": descuadre,
                    "num_lineas": lineas, "densidad_items": unidades / lineas,
                    "dias_desde_anterior": dias, "ordenes_cliente_30d": ordenes_30d,
                    "total_nulo": 0, "canal_venta": canal, "metodo_pago": metodo,
                }])
                st.session_state["orden_evaluada"] = nueva

    with lectura, st.container(border=True):
        st.subheader("Resultado de la orden")
        nueva = st.session_state.get("orden_evaluada")
        limite = modelo["umbrales"]["desviacion_rojo"]
        if nueva is None:
            mostrar_escala(umbrales)
            st.caption("Evalúa una orden para ver el veredicto y la acción que corresponde.")
            st.markdown("**Reglas de la política**")
            st.caption(f"Un descuadre superior a {numero_es(limite)} % activa el bloqueo. Una entrega negativa requiere como mínimo revisión manual.")
            return

        resultado = aplicar_semaforo(puntuar(nueva, modelo), umbrales, limite).iloc[0]
        nivel = resultado["veredicto"]
        titulo = VEREDICTOS[nivel][2]
        descuadre = resultado["desviacion_pct"]
        if nivel == "Rojo":
            motivo = "El descuadre supera el límite de la política." if descuadre > limite else "El puntaje alcanza el umbral de bloqueo."
            st.error(f"{motivo} Retén ${numero_es(resultado['total_orden'], 2)} y verifica la facturación.", title=titulo)
        elif nivel == "Amarillo":
            motivo = "La entrega tiene un valor negativo." if resultado["tiempo_entrega_dias"] < 0 else "El puntaje alcanza el umbral de revisión."
            st.warning(f"{motivo} Envía la orden a auditoría antes de despachar.", title=titulo)
        else:
            st.success("Procesa la orden por el flujo estándar.", title=titulo)

        mostrar_escala(umbrales, resultado["score_riesgo"])
        st.markdown(f"**Descuadre de facturación** · {numero_es(descuadre, 2)} %")
        criticas = [VARIABLES.get(item, item) for item in resultado["variables_criticas"].split(", ")]
        st.markdown("**Variables con mayor desviación**")
        st.markdown("\n".join(f"- {item}" for item in criticas))
        if (resultado["canal_venta"], resultado["metodo_pago"]) in combinaciones:
            st.info("Confirma el pago con una segunda validación para esta combinación de canal y método.")


def mostrar_auditoria(df):
    st.header("Casos auditables")
    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    nombres = {nivel: VEREDICTOS[nivel][0] for nivel in VEREDICTOS}
    niveles = c1.pills("Filtrar por veredicto", list(VEREDICTOS), selection_mode="multi",
                       default=["Amarillo", "Rojo"], format_func=nombres.get, key="filtro_veredicto")
    limite = c2.slider("Número de casos", 5, 100, 20)
    ordenes = df[df["veredicto"].isin(niveles)]
    if ordenes.empty:
        st.info("Selecciona otros veredictos para ver los casos disponibles.")
        return
    columnas = ["_id", "id_cliente", "veredicto", "score_riesgo", "total_orden", "suma_items",
                "desviacion_pct", "tiempo_entrega_dias", "canal_venta", "metodo_pago", "variables_criticas"]
    tabla = ordenes.nlargest(limite, "score_riesgo")[columnas]
    tabla = tabla.rename(columns={
        "_id": "Orden", "id_cliente": "Cliente", "veredicto": "Veredicto", "score_riesgo": "Riesgo / 100",
        "total_orden": "Monto", "suma_items": "Ítems facturados", "desviacion_pct": "Descuadre %",
        "tiempo_entrega_dias": "Entrega (días)", "canal_venta": "Canal", "metodo_pago": "Método de pago",
        "variables_criticas": "Variables con mayor desviación",
    })
    st.caption(f"{numero_es(len(tabla))} de {numero_es(len(ordenes))} casos, de mayor a menor riesgo.")
    st.dataframe(tabla.round(2), hide_index=True, alt="Órdenes del filtro ordenadas por riesgo, con sus variables críticas.")
    fig = px.scatter(
        ordenes, x="tiempo_entrega_dias", y="total_orden", color="veredicto", symbol="veredicto",
        color_discrete_map=COLORES, hover_data=["_id", "score_riesgo", "desviacion_pct"],
        labels={"tiempo_entrega_dias": "Entrega (días)", "total_orden": "Monto ($)", "veredicto": "Veredicto"},
    )
    st.plotly_chart(fig, alt="Monto y tiempo de entrega de los casos seleccionados, agrupados por veredicto.")


def mostrar_validacion(canales, tasa_global, lift_minimo, volumen_minimo):
    st.header("Doble validación de pagos")
    marcadas = canales["doble_validacion"] == "Requerida"
    c1, c2 = st.columns(2, divider=True)
    c1.metric("Combinaciones que requieren validación", f"{marcadas.sum()} de {len(canales)}")
    c2.metric("Monto en riesgo en esas combinaciones", f"${numero_es(canales.loc[marcadas, 'monto_en_riesgo'].sum(), 2)}")
    st.caption(f"Alertas globales {numero_es(tasa_global * 100, 1)} % · Lift mínimo {numero_es(lift_minimo, 2)} · Mínimo {volumen_minimo} órdenes")
    grafico = canales.assign(combinacion=canales["canal_venta"] + " + " + canales["metodo_pago"])
    fig = px.bar(
        grafico, x="monto_en_riesgo", y="combinacion", color="doble_validacion", pattern_shape="doble_validacion",
        color_discrete_map={"Requerida": "#c62828", "Estándar": "#526a83"},
        category_orders={"combinacion": grafico["combinacion"].iloc[::-1].tolist()},
        labels={"monto_en_riesgo": "Monto en riesgo ($)", "combinacion": "Canal y método", "doble_validacion": "Doble validación"},
    )
    st.plotly_chart(fig, alt="Monto en riesgo por combinación y prioridad de doble validación.")
    tabla = canales.assign(pct_alerta=canales["pct_alerta"] * 100).rename(columns={
        "canal_venta": "Canal", "metodo_pago": "Método de pago", "ordenes": "Órdenes", "pct_alerta": "Alertas %",
        "monto_en_riesgo": "Monto en riesgo", "lift": "Lift", "doble_validacion": "Doble validación",
    })
    st.dataframe(tabla.round(2), hide_index=True, alt="Detalle del volumen, tasa de alertas y lift por canal y método.")


def mostrar_cuarentena(df, tolerancia):
    st.header("Cuarentena de datos")
    reglas = pd.DataFrame({
        "Q1_entrega_negativa": df["tiempo_entrega_dias"] < 0,
        "Q2_total_nulo": df["total_nulo"] == 1,
        "Q3_descuadre_items": df["desviacion_pct"] > tolerancia,
        "Q4_riesgo_rojo": df["veredicto"] == "Rojo",
    })
    en_cuarentena = reglas.any(axis=1)
    c1, c2, c3 = st.columns(3, divider=True)
    c1.metric("Órdenes en cuarentena", numero_es(en_cuarentena.sum()))
    c2.metric("Ingresos aptos para reporte", f"${numero_es(df.loc[~en_cuarentena, 'total_orden'].sum(), 2)}")
    c3.metric("Ingresos en cuarentena", f"${numero_es(df.loc[en_cuarentena, 'total_orden'].sum(), 2)}")
    recuentos = reglas.sum().rename(index=REGLAS).rename_axis("Regla").reset_index(name="Órdenes afectadas")
    fig = px.bar(recuentos, x="Órdenes afectadas", y="Regla", text="Órdenes afectadas", color_discrete_sequence=["#287d78"])
    fig.update_layout(height=280, margin=dict(l=0, r=28, t=8, b=12), yaxis_title=None)
    st.plotly_chart(fig, alt="Número de órdenes que activa cada una de las cuatro reglas de cuarentena.")

    columnas = ["_id", "id_cliente", "total_orden", "suma_items", "desviacion_pct", "tiempo_entrega_dias", "veredicto"]
    cuarentena = df.loc[en_cuarentena, columnas].copy()
    if cuarentena.empty:
        st.info("Ninguna orden activa las reglas de cuarentena con la política actual.")
        return
    cuarentena["motivos_cuarentena"] = reglas.loc[en_cuarentena].apply(lambda fila: ", ".join(fila.index[fila]), axis=1)
    st.download_button("Descargar órdenes en cuarentena (CSV)", cuarentena.to_csv(index=False), icon=":material/download:",
                       file_name="cuarentena_ordenes.csv", mime="text/csv", on_click="ignore")
    tabla = cuarentena.rename(columns={
        "_id": "Orden", "id_cliente": "Cliente", "total_orden": "Monto", "suma_items": "Ítems facturados",
        "desviacion_pct": "Descuadre %", "tiempo_entrega_dias": "Entrega (días)", "veredicto": "Veredicto",
        "motivos_cuarentena": "Reglas activadas",
    })
    st.dataframe(tabla.round(2), hide_index=True, alt="Órdenes en cuarentena con su monto y las reglas que activaron.")


def main():
    st.set_page_config(page_title="Consola de riesgo | Grupo 2", page_icon=":material/fact_check:", layout="wide")
    st.html(ESTILOS)
    cabecera = st.empty()
    cabecera.title("Consola de riesgo de órdenes")
    ruta = Path(os.environ.get("RIESGO_MODELO_PATH", MODEL_PATH))
    try:
        revision_modelo = ruta.stat().st_mtime_ns
        modelo = cargar_modelo(ruta, revision_modelo)
    except FileNotFoundError:
        st.error("Ejecuta el notebook completo para generar `modelo_riesgo_g2.joblib`.", title="Falta el modelo de riesgo")
        st.stop()

    uri = os.environ.get("MONGO_URI")
    if not uri:
        st.error("Configura `MONGO_URI` con la conexión del taller y reinicia la consola.", title="Falta la conexión a MongoDB Atlas")
        st.stop()
    try:
        ordenes = cargar_ordenes(uri)
    except PyMongoError:
        st.error("Revisa la conexión de red, las credenciales y el acceso de tu IP a Atlas.", title="No se pudieron cargar las órdenes")
        st.stop()
    if ordenes.empty:
        st.warning("La colección `ecommerce_taller.ordenes` está vacía.")
        st.stop()
    politica = modelo["umbrales"]
    with st.container(horizontal=True, horizontal_alignment="right"):
        with st.popover("Ajustar política", icon=":material/tune:"):
            st.caption("Simula cómo cambian los veredictos, la doble validación y la cuarentena.")
            umbrales = st.slider(
                "Umbrales de revisión y bloqueo", 0.0, 100.0, (float(politica["amarillo"]), float(politica["rojo"])),
                step=0.1, format="%.1f", key="umbrales",
                help="El valor inferior activa revisión manual. El superior activa bloqueo preventivo.",
            )
            tolerancia = st.number_input("Tolerancia de descuadre para cuarentena (%)", 0.0, 100.0,
                                         float(politica["tolerancia_descuadre"]), 0.5, key="tolerancia")
            lift_minimo = st.number_input("Lift mínimo para doble validación", 1.0, 5.0,
                                          float(politica["lift_minimo"]), 0.1, key="lift_minimo")
    volumen = politica["volumen_minimo"]
    puntajes = puntuar_historico(ordenes, ruta, revision_modelo, modelo)
    df = aplicar_semaforo(puntajes, umbrales, politica["desviacion_rojo"])
    canales, tasa_global = doble_validacion(df, lift_minimo, volumen)
    marcadas = canales[canales["doble_validacion"] == "Requerida"]
    combinaciones = set(zip(marcadas["canal_venta"], marcadas["metodo_pago"]))

    mostrar_resumen(cabecera, df)

    evaluador, auditoria, validacion, cuarentena = st.tabs([
        "Semáforo", "Auditoría", "Validar pagos", "Cuarentena",
    ])
    with evaluador:
        mostrar_evaluador(df, modelo, umbrales, combinaciones)
    with auditoria:
        mostrar_auditoria(df)
    with validacion:
        mostrar_validacion(canales, tasa_global, lift_minimo, volumen)
    with cuarentena:
        mostrar_cuarentena(df, tolerancia)


if __name__ == "__main__":
    main()
