# =============================================================================
# Implementacion de la red neuronal (ESN) para datos de Medellin.
# Los datos fueron tomados cada minuto.
# Variables usadas: Temperatura, Presion, Humedad Relativa, Precipitacion, Viento.
# NO predecimos precipitacion ni viento: se usan solo como entrada (exogenas).
# Se hace una busqueda de los mejores hiperparametros usando DOS reservorios.
# =============================================================================

# --- Librerias ---
import numpy as np                 # calculo numerico (arrays, operaciones)
import pandas as pd                # leer el Excel y manejar tablas con fechas
import matplotlib.pyplot as plt    # graficas
from reservoirpy.nodes import Reservoir, Ridge, Input   # piezas del ESN
from reservoirpy.observables import rsquare             # metrica R^2


# =============================================================================
# CARGA Y PREPARACION DE DATOS
# =============================================================================
# Lee el Excel. index_col=0 usa la primera columna como indice; parse_dates
# convierte 'valid_time' en fechas de verdad (para poder sacar hora/minuto).
Datos = pd.read_excel('data_medellin_2023.xlsx', sheet_name='Sheet1',
                      index_col=0, parse_dates=["valid_time"])

# --- Viento: de (direccion, velocidad) a componentes cartesianas (x, y) ---
# El viento viene como direccion (grados) + velocidad. Un modelo no entiende
# bien los grados (359 y 1 estan "cerca" pero numericamente lejos). Por eso lo
# descomponemos en dos componentes continuas x e y (convencion meteorologica).
theta = np.deg2rad(Datos['dv'])                    # direccion en radianes
Datos['x_viento'] = -Datos['vv'] * np.sin(theta)   # componente este-oeste
Datos['y_viento'] = -Datos['vv'] * np.cos(theta)   # componente norte-sur

# --- Hora del dia como senales ciclicas (armonicos) ---
# La hora (0-24) tambien es ciclica: las 23:59 y las 00:00 estan pegadas. La
# convertimos en senos y cosenos para que el modelo capte el ciclo diario.
Hora = Datos['valid_time'].dt.hour + Datos['valid_time'].dt.minute / 60.0
Datos['SHora'] = np.sin(2 * np.pi * Hora / 24)     # ciclo de 24 h (seno)
Datos['CHora'] = np.cos(2 * np.pi * Hora / 24)     # ciclo de 24 h (coseno)
Datos['SHora2'] = np.sin(4 * np.pi * Hora / 24)    # ciclo de 12 h (armonico)
Datos['CHora2'] = np.cos(4 * np.pi * Hora / 24)    # ciclo de 12 h (armonico)

# --- Que variables van a cada reservorio y cuales se predicen ---
var_res1 = ['presion', 'temperatura']       # las predice el reservorio 1 (lento)
var_res2 = ['humedad_relativa']             # la predice el reservorio 2
var_predict = var_res1 + var_res2           # las 3 variables que SI se predicen
# var_con_tiempo = entrada COMPLETA: lo que se predice + exogenas + armonicos de hora
var_con_tiempo = var_predict + ['x_viento', 'y_viento', 'precipitacion',
                                'SHora', 'CHora', 'SHora2', 'CHora2']
# var_sin_tiempo = entrada SIN los armonicos de hora (para comparar si la hora ayuda)
var_sin_tiempo = var_predict + ['precipitacion']
n1 = len(var_res1)                          # cuantas variables predice el reservorio 1 (=2)


# =============================================================================
# CONFIGURACION DE LA BUSQUEDA DE HIPERPARAMETROS
# =============================================================================
# Lista de TODOS los parametros que se van a buscar/variar.
#   ntrain,wp,t_cal,t_pred -> control de datos y ventana de prediccion
#   lr/sr/iss/ridge con sufijo 1 o 2 -> hiperparametros de cada reservorio
variables = ["ntrain", "wp", "t_cal", "t_pred",
             "lr1", "sr1", "iss1", "ridge1",
             "lr2", "sr2", "iss2", "ridge2"]

# Cuales de esos parametros son numeros enteros (los demas son decimales).
enteros = ["ntrain", "wp", "t_cal", "t_pred"]

# Rango (minimo, maximo) permitido para cada parametro durante la busqueda.
#   ntrain: 40000-65000 datos de entrenamiento (recuerda: 1 dato = 1 minuto)
#   wp: warmup 720-2160 min (12 a 36 h)
#   t_pred: horizonte 1440-4320 min (1 a 3 dias)
#   ridge: se da en escala log (10^0.7 a 10^2.3) porque abarca varios ordenes
rangos = {
    "ntrain": (40000, 65000), "wp": (720, 2160), "t_cal": (0, None), "t_pred": (1440, 4320),
    "lr1": (0.02, 0.14), "sr1": (0.92, 1.02), "iss1": (0.10, 0.38), "ridge1": (10 ** 0.7, 10 ** 2.3),
    "lr2": (0.03, 0.18), "sr2": (0.88, 1.00), "iss2": (0.08, 0.35), "ridge2": (10 ** 0.7, 10 ** 2.3),
}
n_iteraciones = 12   # cuantas combinaciones aleatorias se prueban en la busqueda
n_puntos = 5         # cuantos valores se usan en cada barrido de sensibilidad


# =============================================================================
# CACHES (para no repetir calculos caros)
# =============================================================================
# Entrenar el ESN es lo mas lento. Estos caches evitan reentrenar o resimular
# si ya se hizo con los mismos parametros.
cache_modelo = {"clave": None, "valor": None}   # guarda el ULTIMO modelo entrenado
cache_simulaciones = {}                          # guarda resultados de simulaciones

# Parametros de los que depende el ENTRENAMIENTO (no incluye t_cal ni t_pred,
# porque esos solo afectan a la simulacion, no al entrenamiento del modelo).
claves_entreno = ["ntrain", "wp", "lr1", "sr1", "iss1", "ridge1",
                  "lr2", "sr2", "iss2", "ridge2"]


# =============================================================================
# FUNCION: entrenar el ESN
# =============================================================================
def entrenar(p, var_train):
    """Construye y entrena el ESN de dos reservorios con los parametros p.
    Devuelve un diccionario con el modelo y los datos de test ya normalizados.
    """
    # Clave unica de este entrenamiento. Si coincide con el ultimo, lo reutiliza.
    clave = (tuple(var_train),) + tuple(float(p[k]) for k in claves_entreno)
    if cache_modelo["clave"] == clave:
        return cache_modelo["valor"]

    # --- Division train / test ---
    ntrain, wp = int(p["ntrain"]), int(p["wp"])
    Dat_train = Datos.iloc[:ntrain]     # primeros ntrain datos para entrenar
    Dat_test = Datos.iloc[ntrain:]      # el resto para probar

    # --- Normalizacion (z-score): (x - media) / desviacion ---
    # Se calcula SOLO con el train (para no "mirar" el futuro). Entrada y salida
    # tienen sus propias estadisticas.
    med_ent, std_ent = Dat_train[var_train].mean(), Dat_train[var_train].std()
    med_sal, std_sal = Dat_train[var_predict].mean(), Dat_train[var_predict].std()

    # X = entrada en t ; Y = lo que se predice en t+1 (desplazado un paso).
    Xtrain = ((Dat_train[var_train].iloc[:-1] - med_ent) / std_ent).to_numpy()
    Ytrain = ((Dat_train[var_predict].iloc[1:] - med_sal) / std_sal).to_numpy()
    Xtest = ((Dat_test[var_train].iloc[:-1] - med_ent) / std_ent).to_numpy()
    Ytest = (Dat_test[var_predict].iloc[1:]).to_numpy()   # test SIN normalizar (para comparar en unidades reales)

    # --- Construccion del ESN de dos ramas ---
    data = Input()                                  # nodo de entrada

    # Reservorio 1: dinamica lenta (presion y temperatura). 500 neuronas.
    res_1 = Reservoir(units=500, lr=p["lr1"], sr=p["sr1"], input_scaling=p["iss1"],
                      rc_connectivity=0.05, input_connectivity=0.2, seed=42, name="res_1")
    readout_1 = Ridge(ridge=p["ridge1"], name="readout_1")   # salida entrenable 1

    # Reservorio 2: humedad relativa. 350 neuronas.
    res_2 = Reservoir(units=350, lr=p["lr2"], sr=p["sr2"], input_scaling=p["iss2"],
                      rc_connectivity=0.05, input_connectivity=0.2, seed=43, name="res_2")
    readout_2 = Ridge(ridge=p["ridge2"], name="readout_2")   # salida entrenable 2

    # Grafo del modelo. El operador >> conecta; & pone ramas en paralelo.
    # Cada rama tiene DOS caminos hacia su readout:
    #   data >> res >> readout : la entrada pasa por el reservorio (dinamica)
    #   data >> readout        : la entrada va DIRECTO al readout (skip connection,
    #                            ayuda a estabilizar y aprovechar relaciones lineales)
    ESN = (
        (data >> res_1 >> readout_1) & (data >> readout_1)
        & (data >> res_2 >> readout_2) & (data >> readout_2)
    )

    # Entrena los readouts. Cada uno aprende su parte de Y:
    #   readout_1 -> primeras n1 columnas (presion, temperatura)
    #   readout_2 -> el resto (humedad)
    # warmup=wp descarta los primeros wp estados (transiente del reservorio).
    ESN.fit(Xtrain, {"readout_1": Ytrain[:, :n1], "readout_2": Ytrain[:, n1:]}, warmup=wp)

    # Empaqueta todo lo necesario para simular despues.
    modelo = {"med_sal": med_sal, "std_sal": std_sal, "Dat_test": Dat_test,
              "Xtest": Xtest, "Ytest": Ytest, "ESN": ESN}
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

    # Validaciones: ventana valida y que haya datos suficientes en el test.
    if t_cal < 0 or ntrain <= wp + 10 or t_cal + wp + t_pred > len(Datos) - ntrain - 5:
        return None

    # Clave de cache para la simulacion completa (incluye t_cal y t_pred).
    clave_sim = (tuple(var_train),) + tuple(float(p[k]) for k in variables)
    if clave_sim in cache_simulaciones:
        return cache_simulaciones[clave_sim]

    # Recupera el modelo entrenado y sus datos.
    m = entrenar(p, var_train)
    med_sal, std_sal, Dat_test = m["med_sal"], m["std_sal"], m["Dat_test"]
    Xtest, Ytest, ESN = m["Xtest"], m["Ytest"], m["ESN"]

    # --- WARMUP: sincronizar el reservorio con datos reales antes de predecir ---
    ESN.reset()                                      # estado interno a cero
    res_wp = ESN.run(Xtest[t_cal : t_cal + wp])      # corre wp pasos reales
    # Estado inicial de la prediccion: ultima salida del warmup (ambas ramas).
    U_actual = np.concatenate([res_wp["readout_1"][-1].ravel(),
                               res_wp["readout_2"][-1].ravel()])

    # Limites fisicos de la humedad relativa (0 a 100 %), en escala normalizada.
    hr_min = (0.0 - med_sal['humedad_relativa']) / std_sal['humedad_relativa']
    hr_max = (100.0 - med_sal['humedad_relativa']) / std_sal['humedad_relativa']

    # --- LAZO CERRADO: la salida se realimenta como entrada, paso a paso ---
    predict = []
    for i in range(t_pred):
        ifut = t_cal + i + wp
        # Variables exogenas del futuro (viento, precipitacion, armonicos de hora):
        # NO se predicen, se toman de los datos reales (se asumen conocidas).
        Exog_fut = Xtest[ifut, len(var_predict):]
        # Entrada del paso = [prediccion actual] + [exogenas futuras].
        step_entrada = np.concatenate([U_actual, Exog_fut])

        paso_out = ESN(step_entrada)                 # un paso del ESN
        # Nueva prediccion (union de las dos ramas).
        U_actual = np.concatenate([paso_out["readout_1"].ravel(),
                                   paso_out["readout_2"].ravel()])
        # Restriccion fisica: la humedad (indice 2) se recorta a [0, 100] %.
        U_actual[2] = np.clip(U_actual[2], hr_min, hr_max)

        # Cortafuegos: si la prediccion explota (valores enormes) o es NaN, aborta.
        if np.any(np.abs(U_actual) > 12.0) or np.any(np.isnan(U_actual)):
            cache_simulaciones[clave_sim] = None
            return None
        predict.append(U_actual.copy())

    # --- Desnormalizar la prediccion a unidades reales ---
    predict = np.array(predict) * std_sal.to_numpy() + med_sal.to_numpy()
    predict[:, 2] = np.clip(predict[:, 2], 0, 100)   # humedad otra vez a [0,100]

    # Datos reales correspondientes al tramo predicho (para comparar).
    reales_cl = Ytest[t_cal + wp : t_cal + wp + t_pred]
    fechas_cl = Dat_test['valid_time'].iloc[t_cal + wp + 1 : t_cal + wp + 1 + t_pred]

    # --- Metricas por variable ---
    rmse_vars = np.sqrt(np.mean((reales_cl - predict) ** 2, axis=0))   # error en unidades reales
    nrmse_vars = rmse_vars / np.maximum(reales_cl.std(axis=0), 1e-9)   # error normalizado (adimensional)
    # R^2 por variable (1 = perfecto, 0 = como la media, <0 = peor que la media).
    r2_vars = np.array([float(rsquare(reales_cl[:, j].reshape(-1, 1), predict[:, j].reshape(-1, 1)))
                        for j in range(len(var_predict))])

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
    """Prueba n_iteraciones combinaciones aleatorias de parametros y devuelve
    una tabla ordenada por NRMSE medio (la mejor arriba).
    """
    rng = np.random.default_rng(2026)   # generador aleatorio con semilla fija (reproducible)
    resultados = []
    for trial in range(n_iteraciones):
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
                p[k] = float(rng.uniform(lo, hi))                         # decimal uniforme

        # t_cal: punto de arranque valido dentro del test, al azar.
        max_tcal = len(Datos) - p["ntrain"] - p["wp"] - p["t_pred"] - 5
        if max_tcal <= 0:
            continue                      # esta combinacion no deja espacio: se descarta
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
    """Devuelve la fila 0 (la mejor) de la tabla como diccionario de parametros,
    convirtiendo a int los que son enteros.
    """
    return {k: (int(tabla.loc[0, k]) if k in enteros else float(tabla.loc[0, k]))
            for k in variables}


# =============================================================================
# FUNCION: predecir con el optimo y graficar
# =============================================================================
def predecir(optimo, var_train, etiqueta):
    """Simula con los mejores parametros, imprime las metricas y grafica
    temperatura, humedad y presion (real vs prediccion).
    """
    print(etiqueta)
    print(optimo)

    r = simular(optimo, var_train)
    predict, reales_cl, fechas_cl = r["predict"], r["reales"], r["fechas"]

    # Imprime RMSE, NRMSE y R^2 por variable.
    print(f"Error, NRMSE y R^2")
    for i, nombre in enumerate(var_predict):
        print(f"{nombre:<18} {r['rmse_vars'][i]:9.3f} {r['nrmse_vars'][i]:7.3f} {r['r2_vars'][i]:7.3f}")

    # Tres paneles: temperatura, humedad, presion.
    fig, axes = plt.subplots(3, 1, figsize=(11, 8))

    axes[0].plot(fechas_cl, reales_cl[:, 1], label="Datos Reales (Temperatura)", color="black", lw=3)
    axes[0].plot(fechas_cl, predict[:, 1], label="Prediccion ESN", color="red", lw=3)
    axes[0].set_ylabel("Temperatura (°C)")
    axes[0].set_title(f"Pronostico {etiqueta}")
    axes[0].legend()

    axes[1].plot(fechas_cl, reales_cl[:, 2], label="Datos Reales (Humedad Relativa)", color="black", lw=3)
    axes[1].plot(fechas_cl, predict[:, 2], label="Prediccion ESN", color="royalblue", lw=3)
    axes[1].set_ylabel("Humedad Relativa (%)")
    axes[1].legend()

    axes[2].plot(fechas_cl, reales_cl[:, 0], label="Datos Reales (Presion)", color="black", lw=3)
    axes[2].plot(fechas_cl, predict[:, 0], label="Prediccion ESN", color="g", lw=3)
    axes[2].set_ylabel("Presion (hPa)")
    axes[2].legend()

    plt.tight_layout()
    plt.show()
    return r


# =============================================================================
# FUNCION: valores a probar al barrer UNA variable
# =============================================================================
def valores_variable(v_nombre, optimo):
    """Genera los valores a evaluar para el barrido de la variable v_nombre,
    dentro de su rango, mas el valor optimo (para marcarlo).
    """
    lo, hi = rangos[v_nombre]
    # Para enteros temporales, limita el tope para que la ventana quepa en los datos.
    if v_nombre in enteros:
        resto = sum(optimo[k] for k in enteros if k != v_nombre)
        tope = len(Datos) - resto - 5
        hi = tope if hi is None else min(hi, tope)
        lo = min(lo, hi)
    # ridge se recorre en escala logaritmica; el resto, lineal.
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
    NRMSE medio, y grafica el error en funcion de ese parametro.
    """
    resultados_barrido = {}
    for v_nombre in variables:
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
