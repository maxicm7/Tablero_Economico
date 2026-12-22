import io
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import econ as e

st.set_page_config(page_title="Tablero económico del negocio", page_icon="📈", layout="wide")
AZUL, NARANJA, GRIS = "#257de0", "#f47230", "#8a8a8a"
MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]


def num(x, d=0):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "s/d"
    return f"{x:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def pct(x, d=1, signo=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "s/d"
    return ("+" if signo and x > 0 else "") + num(x, d) + "%"


def fmes(f):
    return f"{MESES[f.month - 1]} {f.year}"


def grafico(fig, titulo_y="", alto=340):
    fig.update_layout(height=alto, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified", separators=",.",
                      yaxis_title=titulo_y, legend=dict(orientation="h", y=1.12, x=0))
    return fig


# ---------------------------------------------------------------- carga
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def cargar_todo():
    tareas = {}
    for g, nombre, fuente, sid, tipo in e.CATALOGO:
        tareas[nombre] = (e.leer_datos, sid)
    for nombre, i in e.BCRA.items():
        tareas[nombre] = (e.leer_bcra, i)
    for nombre in e.MERCADO:
        tareas[nombre] = (e.leer_mercado, nombre)
    for nombre, c in e.DOLARES.items():
        tareas[nombre] = (e.leer_dolar, c)
    tareas["Riesgo país (puntos)"] = (e.leer_riesgo_pais, None)

    def correr(item):
        nombre, (f, arg) = item
        try:
            r = f(arg) if arg is not None else f()
            if isinstance(r, tuple):              # (serie, fuente) de leer_mercado
                ORIGEN[nombre] = r[1]
                r = r[0]
            return nombre, r, None
        except Exception as ex:
            return nombre, None, f"{type(ex).__name__}: {str(ex)[:120]}"

    datos, errores, ORIGEN = {}, {}, {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for nombre, s, err in ex.map(correr, tareas.items()):
            if s is not None and len(s):
                datos[nombre] = s
            else:
                errores[nombre] = err or "sin datos"
    return datos, errores, ORIGEN, pd.Timestamp.now(tz="America/Argentina/Buenos_Aires").strftime("%d/%m/%Y %H:%M")


with st.spinner("Descargando datos de INDEC, BCRA, Hacienda y mercados…"):
    D, ERR, ORIGEN, HORA = cargar_todo()

st.title("Tablero económico del negocio")
c1, c2 = st.columns([4, 1])
c1.caption(f"Datos actualizados el {HORA}. Se vuelven a descargar cada 6 horas.")
if c2.button("Actualizar ahora"):
    cargar_todo.clear()
    st.rerun()
if ERR:
    with st.expander(f"⚠️ {len(ERR)} series no se pudieron descargar"):
        st.write(pd.DataFrame({"Serie": list(ERR), "Motivo": list(ERR.values())}))
        st.caption("Suele ser una caída momentánea del sitio de origen. Probá con «Actualizar ahora» más tarde.")

# ---------------------------------------------------------------- preparación
ipc = e.indice_precios(D["Inflación mensual (%)"]) if "Inflación mensual (%)" in D else None
reales, filas = {}, []
for g, nombre, fuente, sid, tipo in e.CATALOGO:
    if nombre not in D:
        continue
    s = e.mensual(D[nombre])
    if tipo == "nominal":
        if ipc is None:
            continue
        s = e.a_real(s, ipc)
    reales[nombre] = s
    yoy = e.interanual(s)
    filas.append({"Grupo": g, "Indicador": nombre, "Último dato": s.index[-1],
                  "Interanual": yoy.iloc[-1] if len(yoy) else np.nan,
                  "Tendencia 3 meses": e.tendencia(yoy), "Real": "sí, deflactada" if tipo == "nominal" else "sí"})
tabla = pd.DataFrame(filas)
yoys = {n: e.interanual(s) for n, s in reales.items()}

emae = reales.get("EMAE desestacionalizado")
pron = orden = None
prob6 = np.nan
if emae is not None and len(emae) > 60:
    pron, orden = e.pronostico_arima(emae, 12)
    prob6 = e.prob_suba(emae, pron, 6)
crece, acel = e.difusion(tabla[tabla["Grupo"] != "Sector"]) if len(tabla) else (np.nan, np.nan)
txt, color, puntaje = e.veredicto(prob6, acel)

lider = est = ajustes = None
lid = {n: yoys[n] for n in e.LIDERES if n in yoys}
if emae is not None and len(lid) >= 2:
    lider = e.indice_lider(lid)
    est, ajustes = e.anticipo_emae(lider, yoys["EMAE desestacionalizado"])

t0, t1, t2, t3, t4, t5, t6 = st.tabs(["Semáforo", "Actividad (EMAE)", "Consumo y recaudación", "Dólar, inflación y tasas",
                                      "Petróleo y minería", "Impacto en el negocio", "Datos"])

# ---------------------------------------------------------------- semáforo
with t0:
    msg = {"verde": st.success, "rojo": st.error, "amarillo": st.warning, "gris": st.info}[color]
    msg(f"### {txt}\nPuntaje {pct(puntaje * 100 if not np.isnan(puntaje) else np.nan, 0)}: "
        "promedio entre la probabilidad de que el EMAE suba en 6 meses y la proporción de indicadores que aceleran.")
    a, b, c, d = st.columns(4)
    if emae is not None:
        ey = yoys["EMAE desestacionalizado"]
        a.metric(f"EMAE interanual ({fmes(emae.index[-1])})", pct(ey.iloc[-1], 1, True),
                 delta=f"{pct(e.mensual_pct(emae).iloc[-1], 1, True)} contra el mes anterior", delta_color="normal")
    b.metric("Probabilidad de que el EMAE suba en 6 meses", pct(prob6 * 100, 0))
    c.metric("Indicadores que crecen contra hace un año", pct(crece, 0))
    d.metric("Indicadores que aceleran (últimos 3 meses)", pct(acel, 0))
    if est is not None and len(est):
        partes = [f"{pct(r.estimado, 1, True)} en {fmes(f)}" for f, r in est.iloc[[0, -1] if len(est) > 1 else [0]].iterrows()]
        st.info("**Anticipo:** con recaudación, consumo, industria y construcción, que se publican antes que el EMAE, "
                f"el EMAE interanual estaría {' y '.join(partes)} "
                f"(margen de ± {num(est['error'].iloc[0], 1)} y ± {num(est['error'].iloc[-1], 1)} puntos).")

    st.markdown("**Cómo viene cada indicador**")
    if len(tabla):
        v = tabla.copy()
        v["Dirección"] = np.where(v["Tendencia 3 meses"] > 0, "▲ acelera", np.where(v["Tendencia 3 meses"] < 0, "▼ frena", "–"))
        v["Último dato"] = v["Último dato"].map(fmes)
        v["Interanual"] = v["Interanual"].map(lambda x: pct(x, 1, True))
        v["Tendencia 3 meses"] = v["Tendencia 3 meses"].map(lambda x: "s/d" if np.isnan(x) else f"{num(x, 1)} puntos")
        st.dataframe(v[["Grupo", "Indicador", "Interanual", "Tendencia 3 meses", "Dirección", "Último dato"]],
                     hide_index=True, width="stretch")
        st.caption("Interanual: variación contra el mismo mes del año anterior, a precios constantes. "
                   "Tendencia: cuántos puntos cambió esa variación en los últimos 3 meses. La recaudación se deflacta con la inflación del BCRA.")

# ---------------------------------------------------------------- EMAE
with t1:
    if emae is None:
        st.error("No se pudo descargar el EMAE.")
    else:
        st.markdown("**EMAE desestacionalizado y pronóstico a 12 meses**")
        h = emae.loc["2019-01-01":]
        fig = go.Figure()
        fig.add_scatter(x=h.index, y=h, name="EMAE", line=dict(color=AZUL, width=2), hovertemplate="%{y:.1f}")
        if pron is not None:
            fig.add_scatter(x=list(pron.index) + list(pron.index[::-1]), y=list(pron["alto"]) + list(pron["bajo"][::-1]),
                            fill="toself", fillcolor="rgba(244,114,48,0.15)", line=dict(width=0), name="Rango probable (80%)",
                            hoverinfo="skip")
            fig.add_scatter(x=[h.index[-1], *pron.index], y=[h.iloc[-1], *pron["media"]], name="Pronóstico",
                            line=dict(color=NARANJA, width=2, dash="dash"), hovertemplate="%{y:.1f}")
        st.plotly_chart(grafico(fig, "Índice 2004=100", 380), width="stretch")
        if pron is not None:
            v6, v12 = pron["media"].iloc[5], pron["media"].iloc[11]
            a, b, c = st.columns(3)
            a.metric("Variación esperada a 6 meses", pct((v6 / emae.iloc[-1] - 1) * 100, 1, True))
            b.metric("Variación esperada a 12 meses", pct((v12 / emae.iloc[-1] - 1) * 100, 1, True))
            c.metric("Probabilidad de suba a 6 meses", pct(prob6 * 100, 0))
            st.caption(f"Modelo ARIMA{orden} sobre datos desde 2016, elegido automáticamente. Sólo usa la historia del EMAE; "
                       "no anticipa cambios de política ni shocks.")

        if lider is not None:
            st.markdown("**Índice líder contra el EMAE**")
            ey = yoys["EMAE desestacionalizado"].loc["2016-01-01":]
            l2 = lider.loc["2016-01-01":]
            esc = ey.std() / l2.std() if l2.std() else 1
            fig = go.Figure()
            fig.add_scatter(x=ey.index, y=ey, name="EMAE interanual %", line=dict(color=AZUL, width=2), hovertemplate="%{y:.1f}%")
            fig.add_scatter(x=l2.index, y=l2 * esc + ey.mean(), name="Índice líder (reescalado)",
                            line=dict(color=NARANJA, width=2), hovertemplate="%{y:.1f}")
            if est is not None and len(est):
                fig.add_scatter(x=est.index, y=est["estimado"], name="EMAE anticipado", mode="markers+lines",
                                marker=dict(size=8, color=NARANJA), line=dict(color=NARANJA, dash="dot"), hovertemplate="%{y:.1f}%")
            fig.add_hline(y=0, line_color=GRIS, line_width=1)
            st.plotly_chart(grafico(fig, "%", 360), width="stretch")
            st.caption("El índice líder promedia el crecimiento interanual de " + ", ".join(lid.keys()) +
                       ". Se publican antes que el EMAE, por eso permiten anticiparlo.")
            if ajustes is not None and len(ajustes):
                aj = ajustes.copy()
                aj["Anticipa"] = aj["meses"].map(lambda k: "mismo mes" if k == 0 else f"{k} meses")
                aj["Correlación"] = aj["correlacion"].map(lambda x: num(x, 2))
                aj["Explica"] = aj["r2"].map(lambda x: pct(x * 100, 0))
                with st.expander("Qué tan bien anticipa"):
                    st.dataframe(aj[["Anticipa", "Correlación", "Explica"]], hide_index=True, width="stretch")

# ---------------------------------------------------------------- consumo y recaudación
with t2:
    for grupo, titulo in (("Consumo", "Consumo a precios constantes"), ("Recaudación", "Recaudación en términos reales")):
        st.markdown(f"**{titulo}, variación interanual**")
        fig = go.Figure()
        cols = [AZUL, NARANJA, "#00b894"]
        for i, n in enumerate([x for g, x, *_ in e.CATALOGO if g == grupo and x in yoys]):
            y = yoys[n].loc["2019-01-01":]
            fig.add_scatter(x=y.index, y=y, name=n, line=dict(color=cols[i % 3], width=2), hovertemplate="%{y:.1f}%")
        fig.add_hline(y=0, line_color=GRIS, line_width=1)
        st.plotly_chart(grafico(fig, "%"), width="stretch")
    st.caption("La seguridad social sigue al empleo formal y los salarios; el IVA, al consumo. Cuando la recaudación real "
               "cae varios meses seguidos, suele anticipar una baja de la actividad.")

# ---------------------------------------------------------------- dólar, inflación, tasas
with t3:
    a, b, c, d = st.columns(4)
    if "Inflación mensual (%)" in D:
        im = D["Inflación mensual (%)"]
        a.metric(f"Inflación mensual ({fmes(im.index[-1])})", pct(im.iloc[-1], 1),
                 delta=f"{num(im.iloc[-1] - im.iloc[-2], 1)} puntos", delta_color="inverse")
    if "Dólar mayorista" in D:
        tc = D["Dólar mayorista"]
        tcm = e.mensual(tc, "mean")
        b.metric("Dólar mayorista", f"$ {num(tc.iloc[-1], 2)}", delta=f"{pct((tc.iloc[-1] / tc.iloc[-22] - 1) * 100, 1, True)} en el mes",
                 delta_color="off")
    if "Dólar blue" in D and "Dólar mayorista" in D:
        c.metric("Brecha con el blue", pct((D["Dólar blue"].iloc[-1] / D["Dólar mayorista"].iloc[-1] - 1) * 100, 0))
    if "Riesgo país (puntos)" in D:
        rp = D["Riesgo país (puntos)"]
        d.metric("Riesgo país", f"{num(rp.iloc[-1])} puntos", delta=f"{num(rp.iloc[-1] - rp.iloc[-22])} en el mes", delta_color="inverse")

    if "Inflación mensual (%)" in D and "Dólar mayorista" in D:
        st.markdown("**Inflación contra devaluación, mensual**")
        im = e.mensual(D["Inflación mensual (%)"], "last").loc["2022-01-01":]
        dv = e.mensual_pct(e.mensual(D["Dólar mayorista"], "mean")).loc["2022-01-01":]
        fig = go.Figure()
        fig.add_bar(x=im.index, y=im, name="Inflación", marker_color=NARANJA, hovertemplate="%{y:.1f}%")
        fig.add_bar(x=dv.index, y=dv, name="Suba del dólar mayorista", marker_color=AZUL, hovertemplate="%{y:.1f}%")
        fig.update_layout(barmode="group", bargap=0.25)
        st.plotly_chart(grafico(fig, "% mensual"), width="stretch")
        st.caption("Si la inflación le gana al dólar varios meses, los costos en pesos medidos en dólares suben y el margen de un canon en dólares se achica.")

    c1, c2 = st.columns(2)
    if "Riesgo país (puntos)" in D:
        rp = D["Riesgo país (puntos)"].loc["2022-01-01":]
        fig = go.Figure(go.Scatter(x=rp.index, y=rp, line=dict(color=AZUL, width=2), hovertemplate="%{y:.0f}", name="Riesgo país"))
        c1.markdown("**Riesgo país**")
        c1.plotly_chart(grafico(fig, "puntos", 300), width="stretch")
    if "Tasa BADLAR (% anual)" in D and "Inflación interanual (%)" in D:
        ba = e.mensual(D["Tasa BADLAR (% anual)"])
        inf = e.mensual(D["Inflación interanual (%)"], "last")
        real = (((1 + ba / 100) / (1 + inf.reindex(ba.index).ffill() / 100) - 1) * 100).dropna().loc["2022-01-01":]
        fig = go.Figure(go.Scatter(x=real.index, y=real, line=dict(color=NARANJA, width=2), hovertemplate="%{y:.1f}%", name="Tasa real"))
        fig.add_hline(y=0, line_color=GRIS, line_width=1)
        c2.markdown("**Tasa BADLAR real (descontada la inflación)**")
        c2.plotly_chart(grafico(fig, "%", 300), width="stretch")

# ---------------------------------------------------------------- petróleo y minería
with t4:
    a, b, c = st.columns(3)
    for col, n in ((a, "Petróleo Brent (USD/barril)"), (b, "Petróleo WTI (USD/barril)"), (c, "Cobre (USD/tonelada)")):
        if n in D:
            s = e.mensual(D[n])
            col.metric(n, f"USD {num(D[n].iloc[-1], 0 if 'Cobre' in n else 1)}",
                       delta=f"{pct((s.iloc[-1] / s.iloc[-13] - 1) * 100, 0, True)} interanual", delta_color="normal")
    fig = go.Figure()
    for n, col in (("Petróleo Brent (USD/barril)", AZUL), ("Petróleo WTI (USD/barril)", NARANJA)):
        if n in D:
            s = e.mensual(D[n]).loc["2019-01-01":]
            fig.add_scatter(x=s.index, y=s, name=n, line=dict(color=col, width=2), hovertemplate="USD %{y:.1f}")
    st.markdown("**Petróleo, promedio mensual**")
    st.plotly_chart(grafico(fig, "USD por barril"), width="stretch")
    c1, c2 = st.columns(2)
    if "Producción de petróleo crudo" in yoys:
        y = yoys["Producción de petróleo crudo"].loc["2019-01-01":]
        c1.markdown("**Producción de petróleo en Argentina, interanual**")
        c1.plotly_chart(grafico(go.Figure(go.Bar(x=y.index, y=y, marker_color=AZUL, hovertemplate="%{y:.1f}%")), "%", 300), width="stretch")
        c1.caption(f"Último dato: {fmes(reales['Producción de petróleo crudo'].index[-1])}. Esta serie se publica con demora.")
    if "Cobre (USD/tonelada)" in D:
        s = e.mensual(D["Cobre (USD/tonelada)"]).loc["2019-01-01":]
        c2.markdown("**Cobre**")
        c2.plotly_chart(grafico(go.Figure(go.Scatter(x=s.index, y=s, line=dict(color=NARANJA, width=2), hovertemplate="USD %{y:,.0f}")),
                                "USD por tonelada", 300), width="stretch")
        c2.caption("El precio del cobre anticipa la inversión minera en Mendoza y San Juan.")

# ---------------------------------------------------------------- negocio
with t5:
    st.markdown("Proyección de 12 meses con las tendencias actuales. Cambiá los supuestos para ver otros escenarios.")
    im3 = float(D["Inflación mensual (%)"].iloc[-3:].mean()) if "Inflación mensual (%)" in D else 2.0
    if "Dólar mayorista" in D:
        tcm = e.mensual(D["Dólar mayorista"], "mean")
        dv3 = float(((tcm.iloc[-1] / tcm.iloc[-4]) ** (1 / 3) - 1) * 100)
        tc0 = float(D["Dólar mayorista"].iloc[-1])
    else:
        dv3, tc0 = 1.5, 1600.0
    c1, c2, c3 = st.columns(3)
    canon = c1.number_input("Canon (USD por camión y mes)", 1.0, 1e6, 11_000.0, 250.0)
    cam = c2.number_input("Camiones alquilados", 1, 500, 15)
    costos = c3.number_input("Costos locales en pesos (ARS por mes)", 0.0, 1e12, round(6_400.0 * tc0, -5), 100_000.0,
                             help="Seguro, patentes, administración, rastreo, sueldos. Lo que se paga en pesos.")
    c1, c2, c3 = st.columns(3)
    infl = c1.number_input("Inflación mensual proyectada (%)", -5.0, 50.0, round(im3, 1), 0.1,
                           help="Por defecto, el promedio de los últimos 3 meses.") / 100
    dev = c2.number_input("Suba mensual del dólar proyectada (%)", -10.0, 50.0, round(dv3, 1), 0.1,
                          help="Por defecto, el ritmo de los últimos 3 meses.") / 100
    en_pesos = c3.slider("Parte del canon que se cobra en pesos sin ajuste (%)", 0, 100, 0) / 100

    m = np.arange(13)
    tc_p = tc0 * (1 + dev) ** m
    cost_usd = costos * (1 + infl) ** m / tc_p
    ingreso = canon * cam * ((1 - en_pesos) + en_pesos / (1 + dev) ** m)
    margen = ingreso - cost_usd
    a, b, c = st.columns(3)
    a.metric("Costos locales hoy, en dólares", f"USD {num(cost_usd[0])} por mes")
    b.metric("Costos locales en 12 meses, en dólares", f"USD {num(cost_usd[12])} por mes",
             delta=pct((cost_usd[12] / cost_usd[0] - 1) * 100, 0, True), delta_color="inverse")
    c.metric("Margen en 12 meses", f"USD {num(margen[12])} por mes",
             delta=pct((margen[12] / margen[0] - 1) * 100, 1, True) if margen[0] else None, delta_color="normal")
    if infl > dev:
        st.warning(f"La inflación proyectada ({pct(infl * 100)}) supera la suba del dólar ({pct(dev * 100)}): "
                   "los costos en pesos se encarecen en dólares. Conviene pactar ajuste de costos o un canon que acompañe.")
    else:
        st.success("El dólar sube al menos tanto como la inflación: los costos en pesos no se encarecen en dólares.")

    st.markdown("**Tasa que va a exigir un inversor en dólares**")
    ust = float(D["Bono del Tesoro EE.UU. 10 años (%)"].iloc[-1]) if "Bono del Tesoro EE.UU. 10 años (%)" in D else 4.3
    rpv = float(D["Riesgo país (puntos)"].iloc[-1]) if "Riesgo país (puntos)" in D else 600.0
    prima = st.slider("Prima por ser una empresa chica y un negocio nuevo (%)", 0.0, 15.0, 5.0, 0.5)
    tasa = ust + rpv / 100 + prima
    a, b, c, d = st.columns(4)
    a.metric("Bono de EE.UU. a 10 años", pct(ust, 2))
    b.metric("Riesgo país", pct(rpv / 100, 2))
    c.metric("Prima del negocio", pct(prima, 1))
    d.metric("Tasa exigida en dólares", pct(tasa, 1))
    st.caption("Usá esta tasa como «tasa de descuento del inversor» en la app de camiones. Si el riesgo país baja 100 puntos, "
               "la tasa baja 1 punto y el negocio se vuelve más fácil de financiar.")

    st.markdown("**Señales para renovar y conseguir contratos**")
    sen = []
    if "Petróleo Brent (USD/barril)" in D:
        s = e.mensual(D["Petróleo Brent (USD/barril)"])
        v = (s.iloc[-1] / s.iloc[-4] - 1) * 100
        sen.append(("Petrolera", "Brent últimos 3 meses", pct(v, 1, True), "favorable" if v > -5 else "en contra"))
    if "Producción de petróleo crudo" in yoys:
        v = yoys["Producción de petróleo crudo"].iloc[-1]
        sen.append(("Petrolera", "Producción de petróleo, interanual", pct(v, 1, True), "favorable" if v > 0 else "en contra"))
    if "Cobre (USD/tonelada)" in D:
        s = e.mensual(D["Cobre (USD/tonelada)"])
        v = (s.iloc[-1] / s.iloc[-13] - 1) * 100
        sen.append(("Minera", "Cobre, interanual", pct(v, 1, True), "favorable" if v > 0 else "en contra"))
    if "EMAE construcción" in yoys:
        v = yoys["EMAE construcción"].iloc[-1]
        sen.append(("Construcción", "Construcción, interanual", pct(v, 1, True), "favorable" if v > 0 else "en contra"))
    if sen:
        st.dataframe(pd.DataFrame(sen, columns=["Sector", "Indicador", "Valor", "Lectura"]), hide_index=True, width="stretch")

# ---------------------------------------------------------------- datos
with t6:
    filas = []
    fuentes = {**{n: f"datos.gob.ar ({sid})" for _, n, _, sid, _ in e.CATALOGO}, **{n: f"BCRA (variable {i})" for n, i in e.BCRA.items()},
               **{n: f"{ORIGEN.get(n, 'Yahoo Finance / FRED')} ({v[0] if ORIGEN.get(n) == 'Yahoo Finance' else v[1]})" for n, v in e.MERCADO.items()}, **{n: "ArgentinaDatos" for n in e.DOLARES},
               "Riesgo país (puntos)": "ArgentinaDatos"}
    for n, s in D.items():
        filas.append({"Serie": n, "Fuente": fuentes.get(n, ""), "Desde": s.index[0].strftime("%m/%Y"),
                      "Último dato": s.index[-1].strftime("%d/%m/%Y"), "Último valor": num(s.iloc[-1], 2)})
    st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        pd.DataFrame({n: e.mensual(s) for n, s in D.items()}).loc["2010-01-01":].to_excel(w, sheet_name="Mensual")
        if len(tabla):
            tabla.assign(**{"Último dato": tabla["Último dato"].dt.strftime("%Y-%m")}).to_excel(w, sheet_name="Semáforo", index=False)
        if pron is not None:
            pron.drop(columns="se_log").to_excel(w, sheet_name="Pronóstico EMAE")
    st.download_button("Descargar Excel con todas las series", buf.getvalue(), "tablero_economico.xlsx")
    st.caption("Fuentes: INDEC y Hacienda vía datos.gob.ar, BCRA, ArgentinaDatos, Yahoo Finance y FRED (Reserva Federal de St. Louis).")
