"""Carga de datos y modelos del tablero económico.

Fuentes (todas públicas y sin clave):
- datos.gob.ar, API de Series de Tiempo (INDEC, Hacienda, Energía)
- BCRA, Estadísticas Monetarias v4.0
- ArgentinaDatos (riesgo país y dólares)
- Yahoo Finance y, si falla, FRED (petróleo, cobre, bono del Tesoro de EE.UU.)
"""
import io
import warnings

import numpy as np
import pandas as pd
import requests

TIMEOUT = 30
UA = {"User-Agent": "tablero-economico/1.0"}

# ---------------------------------------------------------------- catálogo
# grupo, nombre, fuente, id, tipo
#   tipo "real": índice a precios constantes; "nominal": pesos corrientes (se deflacta con el IPC)
CATALOGO = [
    ("Actividad", "EMAE desestacionalizado", "datos", "143.3_NO_PR_2004_A_31", "real"),
    ("Actividad", "EMAE construcción", "datos", "11.3_VMATC_2004_M_12", "real"),
    ("Actividad", "Industria (IPI) desestacionalizado", "datos", "453.1_SERIE_DESEADA_0_0_24_58", "real"),
    ("Actividad", "Construcción (ISAC) desestacionalizado", "datos", "33.2_ISAC_SIN_EDAD_0_M_23_56", "real"),
    ("Actividad", "Despacho de cemento", "datos", "33.4_ISAC_CEMENAND_0_0_21_24", "real"),
    ("Consumo", "Supermercados, a precios constantes", "datos", "455.1_VENTAS_PREADA_0_M_44_44", "real"),
    ("Consumo", "Mayoristas, a precios constantes", "datos", "456.1_VENTAS_PRETES_0_M_25_67", "real"),
    ("Consumo", "Centros de compras, a precios constantes", "datos", "458.1_VENTAS_TOTTES_ABRI_M_33_40", "real"),
    ("Recaudación", "Recaudación total", "datos", "172.3_TL_RECAION_M_0_0_17", "nominal"),
    ("Recaudación", "Recaudación DGI (IVA, Ganancias y otros)", "datos", "172.3_SOTAL_DDGI_M_0_0_12", "nominal"),
    ("Recaudación", "Seguridad social (empleo formal)", "datos", "172.3_SRIDAD_IAL_M_0_0_16", "nominal"),
    ("Sector", "Producción de petróleo crudo", "datos", "363.3_PRODUCCIONUDO__28", "real"),
    ("Sector", "Producción de utilitarios", "datos", "41.3_U_0_A_11", "real"),
]
# Indicadores que se publican antes que el EMAE y lo anticipan
LIDERES = ["Recaudación total", "Recaudación DGI (IVA, Ganancias y otros)", "Seguridad social (empleo formal)",
           "Supermercados, a precios constantes", "Mayoristas, a precios constantes",
           "Industria (IPI) desestacionalizado", "Construcción (ISAC) desestacionalizado", "Despacho de cemento"]

BCRA = {"Reservas (millones USD)": 1, "Dólar minorista": 4, "Dólar mayorista": 5, "Tasa BADLAR (% anual)": 7,
        "Base monetaria (millones ARS)": 15, "Inflación mensual (%)": 27, "Inflación interanual (%)": 28}
# nombre: (ticker de Yahoo Finance, código FRED, factor para llevar Yahoo a la unidad de FRED)
MERCADO = {"Petróleo Brent (USD/barril)": ("BZ=F", "DCOILBRENTEU", 1.0),
           "Petróleo WTI (USD/barril)": ("CL=F", "DCOILWTICO", 1.0),
           "Cobre (USD/tonelada)": ("HG=F", "PCOPPUSDM", 2204.62),   # Yahoo cotiza en USD por libra
           "Bono del Tesoro EE.UU. 10 años (%)": ("^TNX", "DGS10", 1.0)}
DOLARES = {"Dólar blue": "blue", "Dólar MEP": "bolsa", "Dólar CCL": "contadoconliqui"}


# ---------------------------------------------------------------- lectores
def _get(url, **kw):
    r = requests.get(url, timeout=TIMEOUT, headers=UA, **kw)
    r.raise_for_status()
    return r


def leer_datos(serie_id, desde="2008-01-01"):
    url = "https://apis.datos.gob.ar/series/api/series/"
    js = _get(url, params=dict(ids=serie_id, start_date=desde, limit=1000, format="json")).json()
    df = pd.DataFrame(js["data"], columns=["fecha", "valor"]).dropna()
    s = pd.Series(df["valor"].astype(float).values, index=pd.to_datetime(df["fecha"]))
    return s.sort_index()


def leer_bcra(id_var, desde="2014-01-01"):
    url = f"https://api.bcra.gob.ar/estadisticas/v4.0/monetarias/{id_var}"
    filas, off = [], 0
    while True:
        js = _get(url, params=dict(desde=desde, limit=3000, offset=off)).json()
        det = js["results"][0]["detalle"] if js.get("results") else []
        filas += det
        if len(det) < 3000:
            break
        off += 3000
    df = pd.DataFrame(filas)
    s = pd.Series(df["valor"].astype(float).values, index=pd.to_datetime(df["fecha"]))
    return s[~s.index.duplicated()].sort_index()


def leer_riesgo_pais():
    js = _get("https://api.argentinadatos.com/v1/finanzas/indices/riesgo-pais").json()
    df = pd.DataFrame(js)
    return pd.Series(df["valor"].astype(float).values, index=pd.to_datetime(df["fecha"])).sort_index()


def leer_dolar(casa):
    js = _get(f"https://api.argentinadatos.com/v1/cotizaciones/dolares/{casa}").json()
    df = pd.DataFrame(js)
    s = pd.Series(df["venta"].astype(float).values, index=pd.to_datetime(df["fecha"]))
    return s[~s.index.duplicated()].sort_index()


def leer_yahoo(ticker, desde="2015-01-01"):
    import yfinance as yf
    df = yf.download(ticker, start=desde, progress=False, auto_adjust=False, threads=False)
    if df is None or df.empty:
        raise ValueError("Yahoo no devolvió datos")
    s = df["Close"]
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    s.index = pd.to_datetime(s.index).tz_localize(None)
    return s.dropna().astype(float).sort_index()


def leer_fred(codigo, desde="2015-01-01"):
    r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params=dict(id=codigo, cosd=desde),
                     timeout=60, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    txt = r.text
    df = pd.read_csv(io.StringIO(txt))
    s = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    s.index = pd.to_datetime(df.iloc[:, 0])
    return s.dropna().sort_index()


def leer_mercado(nombre):
    """Primero Yahoo Finance (rápido); si falla, FRED."""
    ticker, codigo, factor = MERCADO[nombre]
    try:
        s = leer_yahoo(ticker) * factor
        if ticker == "^TNX" and s.median() > 20:      # versiones viejas lo cotizaban ×10
            s = s / 10
        return s, "Yahoo Finance"
    except Exception as ex_y:
        try:
            return leer_fred(codigo), "FRED"
        except Exception as ex_f:
            raise RuntimeError(f"Yahoo: {type(ex_y).__name__}; FRED: {type(ex_f).__name__}") from ex_f


# ---------------------------------------------------------------- transformaciones
def mensual(s, como="mean"):
    """Lleva cualquier serie a frecuencia mensual con fecha al primer día del mes."""
    m = getattr(s.resample("MS"), como)()
    return m.dropna()


def indice_precios(infl_mensual):
    """Índice de precios a partir de la inflación mensual en %."""
    m = mensual(infl_mensual, "last")
    return (1 + m / 100).cumprod()


def a_real(s_nominal, ipc):
    ipc = ipc.reindex(s_nominal.index)
    return (s_nominal / ipc).dropna()


def interanual(s):
    return (np.log(s).diff(12) * 100).dropna()


def mensual_pct(s):
    return (s.pct_change() * 100).dropna()


def tendencia(yoy, meses=3):
    """Cambio del crecimiento interanual en los últimos `meses`: >0 acelera, <0 frena."""
    if len(yoy) <= meses:
        return np.nan
    return float(yoy.iloc[-1] - yoy.iloc[-1 - meses])


# ---------------------------------------------------------------- modelos
def difusion(tabla):
    """Porcentaje de indicadores que crecen y que aceleran."""
    t = tabla.dropna(subset=["Interanual"])
    if t.empty:
        return np.nan, np.nan
    crece = float((t["Interanual"] > 0).mean() * 100)
    acel = float((t["Tendencia 3 meses"].dropna() > 0).mean() * 100) if t["Tendencia 3 meses"].notna().any() else np.nan
    return crece, acel


def indice_lider(yoys, desde="2012-01-01"):
    """Promedio de los crecimientos interanuales estandarizados de los indicadores líderes."""
    df = pd.DataFrame(yoys).loc[desde:]
    z = (df - df.mean()) / df.std()
    lider = z.mean(axis=1, skipna=True)
    n = z.notna().sum(axis=1)
    return lider[n >= max(2, int(0.5 * df.shape[1]))]


def anticipo_emae(lider, emae_yoy, max_lead=6, ventana_desde="2012-01-01"):
    """Regresiones directas EMAE_yoy(t+k) = a + b·líder(t), k = 0..max_lead.

    Devuelve la trayectoria estimada del EMAE interanual para los meses posteriores
    al último dato del EMAE, con su error típico.
    """
    lider, emae_yoy = lider.loc[ventana_desde:], emae_yoy.loc[ventana_desde:]
    ult_emae, ult_lider = emae_yoy.index[-1], lider.index[-1]
    out, ajustes = [], []
    for k in range(max_lead + 1):
        y = emae_yoy.copy()
        y.index = y.index - pd.DateOffset(months=k)
        d = pd.concat([lider.rename("x"), y.rename("y")], axis=1).dropna()
        if len(d) < 24:
            continue
        b, a = np.polyfit(d["x"], d["y"], 1)
        res = d["y"] - (a + b * d["x"])
        ajustes.append(dict(meses=k, correlacion=float(d.corr().iloc[0, 1]), r2=float(1 - res.var() / d["y"].var())))
        fecha = ult_lider + pd.DateOffset(months=k)
        if fecha > ult_emae:
            out.append(dict(fecha=fecha, estimado=a + b * lider.iloc[-1], error=float(res.std()), meses=k))
    est = pd.DataFrame(out).drop_duplicates("fecha", keep="first").set_index("fecha") if out else pd.DataFrame()
    return est, pd.DataFrame(ajustes)


def pronostico_arima(s, meses=12, desde="2016-01-01"):
    """ARIMA sobre el logaritmo del índice, orden elegido por AIC. Devuelve media e intervalo 80%."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    y = np.log(s.loc[desde:].asfreq("MS").interpolate())
    mejor = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p in range(3):
            for q in range(3):
                try:
                    r = SARIMAX(y, order=(p, 1, q), trend="c").fit(disp=False)
                except Exception:
                    continue
                if mejor is None or r.aic < mejor.aic:
                    mejor = r
    f = mejor.get_forecast(meses)
    media = f.predicted_mean
    se = np.sqrt(f.var_pred_mean)
    df = pd.DataFrame({"media": np.exp(media), "bajo": np.exp(media - 1.2816 * se), "alto": np.exp(media + 1.2816 * se),
                       "se_log": se})
    return df, mejor.model.order


def prob_suba(s, pron, meses):
    """Probabilidad de que el índice esté por encima del último dato dentro de `meses`."""
    from scipy.stats import norm
    fila = pron.iloc[meses - 1]
    return float(1 - norm.cdf((np.log(s.iloc[-1]) - np.log(fila["media"])) / fila["se_log"]))


def veredicto(prob, difus):
    puntos = []
    if not np.isnan(prob):
        puntos.append(prob)
    if not np.isnan(difus):
        puntos.append(difus / 100)
    if not puntos:
        return "Sin datos suficientes", "gris", np.nan
    p = float(np.mean(puntos))
    if p >= 0.6:
        return "La actividad se está levantando", "verde", p
    if p <= 0.4:
        return "La actividad se está enfriando", "rojo", p
    return "La actividad está estancada", "amarillo", p
