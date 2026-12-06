# =============================================================================
# ESN de clima (NASA 2024) con DOS reservorios y busqueda de hiperparametros.
# Predice 4 variables: temperatura (T2M), irradiancia (ALLSKY_SFC_SW_DWN),
# presion (PS) y humedad especifica (QV2M). Datos horarios.
# =============================================================================

# --- Librerias ---
import time                        # medir cuanto tarda la busqueda/barrido
import numpy as np                 # calculo numerico
import pandas as pd                # leer el Excel y manejar tablas con fechas
import matplotlib.pyplot as plt    # graficas
from reservoirpy.nodes import Reservoir, Ridge, Input   # piezas del ESN
from reservoirpy.observables import rsquare             # metrica R^2


# =============================================================================
# CARGA Y PREPARACION DE DATOS
# =============================================================================
# Lee el Excel. index_col=0 usa la 1a columna como indice; parse_dates convierte
# 'valid_time' en fechas reales (para poder extraer la hora).
Datos = pd.read_excel('data_nasa_2024_Clima.xlsx', sheet_name='Sheet1',
                      index_col=0, parse_dates=["valid_time"])

# --- Hora del dia como senales ciclicas (armonicos) ---
# La hora (0-23) es ciclica: las 23 y las 0 estan pegadas. Se convierte en senos
# y cosenos para que el modelo capte el ciclo diario sin el "salto" de 23 a 0.
Hora = Datos['valid_time'].dt.hour
Datos['SHora'] = np.sin(2 * np.pi * Hora / 24)     # ciclo de 24 h (seno)
Datos['CHora'] = np.cos(2 * np.pi * Hora / 24)     # ciclo de 24 h (coseno)
Datos['SHora2'] = np.sin(4 * np.pi * Hora / 24)    # ciclo de 12 h (armonico)
Datos['CHora2'] = np.cos(4 * np.pi * Hora / 24)    # ciclo de 12 h (armonico)

# --- Reparto de variables entre los dos reservorios ---
var_res1 = ['T2M', 'ALLSKY_SFC_SW_DWN']    # las predice el reservorio 1 (temp + irradiancia)
var_res2 = ['PS', 'QV2M']                  # las predice el reservorio 2 (presion + humedad)
var_predict = var_res1 + var_res2          # las 4 variables que SI se predicen
# Entrada COMPLETA: lo que se predice + los armonicos de hora (exogenos conocidos)
var_con_tiempo = var_predict + ['SHora', 'CHora', 'SHora2', 'CHora2']
# Entrada SIN los armonicos (para comparar si la hora ayuda o no)
var_sin_tiempo = var_predict
idx_irr = var_predict.index('ALLSKY_SFC_SW_DWN')   # posicion de la irradiancia (=1)
n1 = len(var_res1)                          # cuantas variables predice el reservorio 1 (=2)


# =============================================================================
# CONFIGURACION DE LA BUSQUEDA DE HIPERPARAMETROS
# =============================================================================
# Todos los parametros que se van a buscar/variar.
#   ntrain,wp,t_cal,t_pred -> datos y ventana de prediccion
#   lr/sr/iss/ridge con sufijo 1 o 2 -> hiperparametros de cada reservorio
variables = ["ntrain", "wp", "t_cal", "t_pred",
             "lr1", "sr1", "iss1", "ridge1",
             "lr2", "sr2", "iss2", "ridge2"]
enteros = ["ntrain", "wp", "t_cal", "t_pred"]   # cuales son numeros enteros

# Rango (min, max) de cada parametro durante la busqueda. Datos HORARIOS, asi que:
#   wp: warmup 24-168 h (1 a 7 dias)
#   t_pred: horizonte 24-144 h (1 a 6 dias)
#   ridge: en escala log (0.1 a ~31) porque abarca varios ordenes de magnitud
rangos = {
    "ntrain": (3000, 7500), "wp": (24, 168), "t_cal": (0, None), "t_pred": (24, 144),
    "lr1": (0.10, 0.60), "sr1": (0.80, 1.10), "iss1": (0.05, 0.60), "ridge1": (0.1, 10 ** 1.5),
    "lr2": (0.20, 0.90), "sr2": (0.60, 1.05), "iss2": (0.05, 0.50), "ridge2": (0.1, 10 ** 1.5),
}
n_iteraciones = 20   # combinaciones aleatorias que prueba la busqueda
n_puntos = 5         # valores por parametro en el barrido de sensibilidad


# =============================================================================
# CACHES (para no repetir calculos caros)
# =============================================================================
cache_modelo = {"clave": None, "valor": None}   # guarda el ULTIMO modelo entrenado
cache_simulaciones = {}                          # guarda resultados de simulaciones ya hechas
# Parametros de los que depende el ENTRENAMIENTO (no incluye t_cal ni t_pred,
# porque esos solo afectan a la simulacion, no al entrenamiento).
claves_entreno = ["ntrain", "wp", "lr1", "sr1", "iss1", "ridge1",
                  "lr2", "sr2", "iss2", "ridge2"]


# =============================================================================
# FUNCION: entrenar el ESN de dos reservorios
# =============================================================================
def entrenar(p, var_train):
    """Construye y entrena el ESN con los parametros p. Devuelve un diccionario
    con el modelo y los datos de test listos para simular.
    """
    # Clave unica de este entrenamiento; si coincide con el ultimo, lo reutiliza.
    clave = (tuple(var_train),) + tuple(float(p[k]) for k in claves_entreno)
    if cache_modelo["clave"] == clave:
        return cache_modelo["valor"]

    # --- Division train / test ---
    ntrain, wp = int(p["ntrain"]), int(p["wp"])
    Dat_train = Datos.iloc[:ntrain]     # primeros ntrain datos para entrenar
    Dat_test = Datos.iloc[ntrain:]      # el resto para probar

    # --- Normalizacion z-score: (x - media) / desviacion, calculada SOLO con train ---
    med_ent, std_ent = Dat_train[var_train].mean(), Dat_train[var_train].std()
    med_sal, std_sal = Dat_train[var_predict].mean(), Dat_train[var_predict].std()

    # X = entrada en t ; Y = lo que se predice en t+1 (desplazado un paso).
    Xtrain = ((Dat_train[var_train].iloc[:-1] - med_ent) / std_ent).to_numpy()
    Ytrain = ((Dat_train[var_predict].iloc[1:] - med_sal) / std_sal).to_numpy()
    Xtest = ((Dat_test[var_train].iloc[:-1] - med_ent) / std_ent).to_numpy()
    Ytest = (Dat_test[var_predict].iloc[1:]).to_numpy()   # test SIN normalizar (para comparar en unidades reales)
    # Hora de cada paso del test: la usaremos para forzar irradiancia=0 de noche.
    horas_test = Dat_test['valid_time'].dt.hour.iloc[1:].to_numpy()

    # --- Construccion del ESN de dos ramas ---
    data = Input()                                  # nodo de entrada
    # Reservorio 1: temperatura e irradiancia. 1000 neuronas.
    res_1 = Reservoir(units=1000, lr=p["lr1"], sr=p["sr1"], input_scaling=p["iss1"],
                      rc_connectivity=0.05, input_connectivity=0.2, seed=42, name="res_1")
    readout_1 = Ridge(ridge=p["ridge1"], name="readout_1")   # salida entrenable 1
    # Reservorio 2: presion y humedad. 600 neuronas.
    res_2 = Reservoir(units=600, lr=p["lr2"], sr=p["sr2"], input_scaling=p["iss2"],
                      rc_connectivity=0.05, input_connectivity=0.2, seed=43, name="res_2")
    readout_2 = Ridge(ridge=p["ridge2"], name="readout_2")   # salida entrenable 2

    # Grafo del modelo. >> conecta; & pone ramas en paralelo. Cada rama tiene DOS
    # caminos a su readout: pasando por el reservorio (dinamica) y directo (skip
    # connection, que estabiliza y aprovecha relaciones lineales).
    ESN = (
        (data >> res_1 >> readout_1) & (data >> readout_1)
        & (data >> res_2 >> readout_2) & (data >> readout_2)
    )

    # Entrena los readouts. readout_1 -> primeras n1 columnas de Y (temp, irr);
    # readout_2 -> el resto (presion, humedad). warmup=wp descarta el transiente.
    ESN.fit(Xtrain, {"readout_1": Ytrain[:, :n1], "readout_2": Ytrain[:, n1:]}, warmup=wp)

    # Empaqueta lo necesario para simular.
    modelo = {"med_sal": med_sal, "std_sal": std_sal, "Dat_test": Dat_test,
              "Xtest": Xtest, "Ytest": Ytest, "ESN": ESN, "horas_test": horas_test}
    cache_modelo["clave"] = clave
    cache_modelo["valor"] = modelo
    return modelo


# =============================================================================
# FUNCION: simular (prediccion autonoma en lazo cerrado) y medir el error
# =============================================================================
def simular(p, var_train):
    """Entrena (o reusa) el modelo y hace la prediccion autonoma. Devuelve las
    predicciones, los reales y las metricas (RMSE, NRMSE, R^2). None si falla.
    """
    ntrain, wp, t_cal, t_pred = int(p["ntrain"]), int(p["wp"]), int(p["t_cal"]), int(p["t_pred"])
    # Validaciones: ventana valida y datos suficientes.
    if t_cal < 0 or ntrain <= wp + 10 or t_cal + wp + t_pred > len(Datos) - ntrain - 5:
        return None

    # Cache de la simulacion completa (incluye t_cal y t_pred).
    clave_sim = (tuple(var_train),) + tuple(float(p[k]) for k in variables)
    if clave_sim in cache_simulaciones:
        return cache_simulaciones[clave_sim]

    # Recupera el modelo entrenado y sus datos.
    m = entrenar(p, var_train)
    med_sal, std_sal, Dat_test = m["med_sal"], m["std_sal"], m["Dat_test"]
    Xtest, Ytest, ESN = m["Xtest"], m["Ytest"], m["ESN"]
    horas_test = m["horas_test"]

    # --- WARMUP: sincronizar el reservorio con datos reales antes de predecir ---
    ESN.reset()                                      # estado interno a cero
    res_wp = ESN.run(Xtest[t_cal : t_cal + wp])      # corre wp pasos reales
    # Estado inicial de la prediccion: ultima salida del warmup (ambas ramas).
    U_actual = np.concatenate([res_wp["readout_1"][-1].ravel(),
                               res_wp["readout_2"][-1].ravel()])
    # Valor de "irradiancia cero" en escala normalizada (para forzar de noche).
    irr_cero_norm = (0.0 - med_sal['ALLSKY_SFC_SW_DWN']) / std_sal['ALLSKY_SFC_SW_DWN']

    # --- LAZO CERRADO: la salida se realimenta como entrada, paso a paso ---
    predict = []
    for i in range(t_pred):
        ifut = t_cal + i + wp
        # Exogenas del futuro (los armonicos de hora): NO se predicen, se toman reales.
        Exog_fut = Xtest[ifut, len(var_predict):]
        # Entrada del paso = [prediccion actual] + [exogenas futuras].
        step_entrada = np.concatenate([U_actual, Exog_fut])

        paso_out = ESN(step_entrada)                 # un paso del ESN
        U_actual = np.concatenate([paso_out["readout_1"].ravel(),
                                   paso_out["readout_2"].ravel()])

        # --- Restriccion fisica de la irradiancia segun la hora ---
        hora_futura = horas_test[ifut]
        if hora_futura >= 18 or hora_futura <= 5:    # de noche: irradiancia = 0
            U_actual[idx_irr] = irr_cero_norm
        else:                                        # de dia: no puede ser negativa
            U_actual[idx_irr] = max(U_actual[idx_irr], irr_cero_norm)

        # Cortafuegos: si la prediccion explota (valores enormes) o es NaN, aborta.
        if np.any(np.abs(U_actual) > 12.0) or np.any(np.isnan(U_actual)):
            cache_simulaciones[clave_sim] = None
            return None
        predict.append(U_actual.copy())

    # --- Desnormalizar la prediccion a unidades reales ---
    predict = np.array(predict) * std_sal.to_numpy() + med_sal.to_numpy()
    predict[:, idx_irr] = np.clip(predict[:, idx_irr], 0, None)   # irradiancia >= 0

    # Datos reales correspondientes al tramo predicho (para comparar).
    reales_cl = Ytest[t_cal + wp : t_cal + wp + t_pred]
    fechas_cl = Dat_test['valid_time'].iloc[t_cal + wp + 1 : t_cal + wp + 1 + t_pred]

    # --- Metricas por variable ---
    rmse_vars = np.sqrt(np.mean((reales_cl - predict) ** 2, axis=0))   # error en unidades reales
    nrmse_vars = rmse_vars / np.maximum(reales_cl.std(axis=0), 1e-9)   # error normalizado (adimensional)
    r2_vars = np.array([float(rsquare(reales_cl[:, j].reshape(-1, 1), predict[:, j].reshape(-1, 1)))
                        for j in range(len(var_predict))])            # R^2 por variable

    # Empaqueta resultados + promedios (un numero para comparar combinaciones).
    resultado = {"predict": predict, "reales": reales_cl, "fechas": fechas_cl,
                 "rmse_vars": rmse_vars, "nrmse_vars": nrmse_vars, "r2_vars": r2_vars,
                 "nrmse_medio": float(np.mean(nrmse_vars)), "r2_medio": float(np.mean(r2_vars))}
    cache_simulaciones[clave_sim] = resultado
    return resultado


# =============================================================================
# FUNCION: buscar los mejores hiperparametros (busqueda aleatoria)
# =============================================================================
def buscar(var_train):
    """Prueba n_iteraciones combinaciones aleatorias y devuelve una tabla
    ordenada por NRMSE medio (la mejor arriba). Imprime el progreso.
    """
    rng = np.random.default_rng(2026)   # generador aleatorio con semilla fija (reproducible)
    resultados = []
    inicio = time.time()                # marca de tiempo para medir el progreso
    for trial in range(n_iteraciones):
        # Imprime el avance (en la 1a y cada 5 iteraciones) con el tiempo transcurrido.
        if trial == 0 or (trial + 1) % 5 == 0:
            print(f"busqueda {trial + 1}/{n_iteraciones}  {time.time() - inicio:.0f} s", flush=True)

        # --- Genera una combinacion aleatoria de parametros ---
        p = {}
        for k in variables:
            if k == "t_cal":
                continue                 # t_cal se calcula aparte (depende de los demas)
            lo, hi = rangos[k]
            if k in enteros:
                p[k] = int(rng.integers(lo, hi, endpoint=True))          # entero uniforme
            elif k.startswith("ridge"):
                p[k] = float(10 ** rng.uniform(np.log10(lo), np.log10(hi)))  # log-uniforme
            else:
                p[k] = float(rng.uniform(lo, hi))                        # decimal uniforme

        # t_cal: punto de arranque valido dentro del test, al azar.
        max_tcal = len(Datos) - p["ntrain"] - p["wp"] - p["t_pred"] - 5
        if max_tcal <= 0:
            continue                      # no deja espacio: descarta esta combinacion
        p["t_cal"] = int(rng.integers(0, max_tcal, endpoint=True))

        # Simula y mide. Si falla (explota, etc.), se salta.
        r = simular(p, var_train)
        if r is None:
            continue

        # Guarda la fila con parametros + metricas.
        fila = {k: p[k] for k in variables}
        fila["nrmse_medio"] = r["nrmse_medio"]
        fila["r2_medio"] = r["r2_medio"]
        for nombre, valor in zip(var_predict, r["rmse_vars"]):
            fila["rmse_" + nombre] = valor
        resultados.append(fila)

    # Tabla ordenada: menor NRMSE medio primero (fila 0 = mejor).
    return pd.DataFrame(resultados).sort_values("nrmse_medio").reset_index(drop=True)


# =============================================================================
# FUNCION: extraer la mejor combinacion de la tabla
# =============================================================================
def mejor(tabla):
    """Devuelve la fila 0 (la mejor) como diccionario de parametros."""
    return {k: (int(tabla.loc[0, k]) if k in enteros else float(tabla.loc[0, k]))
            for k in variables}


# =============================================================================
# FUNCION: predecir con el optimo y graficar
# =============================================================================
def predecir(optimo, var_train, etiqueta):
    """Simula con los mejores parametros, imprime metricas y grafica las 4
    variables (temperatura, irradiancia, humedad, presion).
    """
    print(etiqueta)
    print(optimo)

    r = simular(optimo, var_train)
    predict, reales_cl, fechas_cl = r["predict"], r["reales"], r["fechas"]

    # Imprime RMSE, NRMSE y R^2 por variable.
    print(f"Error, NRMSE y R^2")
    for i, nombre in enumerate(var_predict):
        print(f"{nombre:<18}  {r['rmse_vars'][i]:9.3f}  {r['nrmse_vars'][i]:7.3f}  {r['r2_vars'][i]:7.3f}")

    # Cuatro paneles compartiendo el eje x (fechas).
    fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True)

    axes[0].plot(fechas_cl, reales_cl[:, 0], label="Real (T2M)", color="black", lw=2)
    axes[0].plot(fechas_cl, predict[:, 0], label="Prediccion ESN", color="crimson", ls="--")
    axes[0].set_ylabel("Temperatura 2m (°C)")
    axes[0].set_title(f"Pronostico {etiqueta} ({optimo['t_pred']} horas)")
    axes[0].legend()

    axes[1].plot(fechas_cl, reales_cl[:, idx_irr], label="Real (ALLSKY_SFC_SW_DWN)", color="black", lw=2)
    axes[1].plot(fechas_cl, predict[:, idx_irr], label="Prediccion ESN", color="darkorange", ls="--")
    axes[1].set_ylabel("Irradiancia (W/m²)")
    axes[1].legend()

    axes[2].plot(fechas_cl, reales_cl[:, 3], label="Humedad", color="black", lw=2)
    axes[2].plot(fechas_cl, predict[:, 3], label="Prediccion ESN", color="royalblue", ls="--")
    axes[2].set_ylabel("Humedad")
    axes[2].legend()

    axes[3].plot(fechas_cl, reales_cl[:, 2], label="Presion", color="black", lw=2)
    axes[3].plot(fechas_cl, predict[:, 2], label="Prediccion ESN", color="g", ls="--")
    axes[3].set_ylabel("Presion")
    axes[3].legend()

    plt.tight_layout()
    plt.show()
    return r


# =============================================================================
# FUNCION: valores a probar al barrer UNA variable
# =============================================================================
def valores_variable(v_nombre, optimo):
    """Genera los valores a evaluar para el barrido de v_nombre, dentro de su
    rango, mas el valor optimo (para poder marcarlo en la grafica).
    """
    lo, hi = rangos[v_nombre]
    # Para enteros temporales, limita el tope para que la ventana quepa en los datos.
    if v_nombre in enteros:
        resto = sum(optimo[k] for k in enteros if k != v_nombre)
        tope = len(Datos) - resto - 5
        hi = tope if hi is None else min(hi, tope)
        lo = min(lo, hi)
    # ridge en escala log; el resto, lineal.
    if v_nombre.startswith("ridge"):
        vals = np.geomspace(lo, hi, n_puntos)
    else:
        vals = np.linspace(lo, hi, n_puntos)
    vals = np.append(vals, optimo[v_nombre])         # incluye el optimo
    if v_nombre in enteros:
        vals = np.round(vals).astype(int)
    return np.unique(vals)                           # sin duplicados, ordenados


# =============================================================================
# FUNCION: barrer todas las variables (estudio de sensibilidad)
# =============================================================================
def barrer(optimo, var_train, etiqueta):
    """Para cada parametro: lo varia (dejando los demas en el optimo), mide el
    NRMSE medio y grafica el error en funcion de ese parametro.
    """
    resultados_barrido = {}
    inicio = time.time()
    for v_nombre in variables:
        print(f"barrido de {v_nombre}  {time.time() - inicio:.0f} s", flush=True)  # progreso
        vals = valores_variable(v_nombre, optimo)
        filas = []
        for v in vals:
            p = dict(optimo)                         # copia del optimo
            p[v_nombre] = int(v) if v_nombre in enteros else float(v)  # cambia solo esta variable
            r = simular(p, var_train)
            if r is None:
                filas.append(np.full(len(var_predict) + 1, np.nan))    # fallo -> NaN
            else:
                filas.append(np.append(r["nrmse_vars"], r["nrmse_medio"]))
        resultados_barrido[v_nombre] = (vals, np.array(filas))

    # --- Grafica: una subgrafica por parametro ---
    ncols = 3
    nfilas = int(np.ceil(len(variables) / ncols))
    fig, axes = plt.subplots(nfilas, ncols, figsize=(16, 3.6 * nfilas))
    axes = axes.ravel()                              # aplana para iterar facil

    for ax, v_nombre in zip(axes, variables):
        vals, err = resultados_barrido[v_nombre]
        ax.plot(vals, err[:, -1], marker="o", ms=4, lw=2, color="black")  # NRMSE medio (ultima col)
        ax.axvline(optimo[v_nombre], color="gray", ls="--")               # marca el optimo
        if v_nombre.startswith("ridge"):
            ax.set_xscale("log")                     # ridge en eje log
        ax.set_xlabel(v_nombre)
        ax.set_ylabel("NRMSE medio")

    fig.suptitle(f"Error en funcion de cada variable, {etiqueta}")
    plt.tight_layout()
    plt.show()
    return resultados_barrido
