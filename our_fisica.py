import numpy as np
from our_math import (
    my_LU,
    my_regresion,
    my_zero_hibrido,
    my_derivada_finita_2d,
    my_integral_trapecios,
    my_interpolacion
)


def imprimir_encabezado(titulo):
    print("\n" + "=" * 68)
    print(titulo)
    print("-" * 68)


def datos_cohete():
    voltaje_sensor = np.array([0.0, 1.25, 2.45, 3.80, 5.10])
    fuerza_real = np.array([0.0, 15.2, 31.0, 48.5, 65.3])

    matriz_estatica = np.array([
        [1.0, 1.0, 1.0],
        [0.0, 1.5, -1.5],
        [-2.0, 1.0, 1.0]
    ])
    vector_cargas = np.array([25000.0, 1500.0, -800.0])

    h_atm = np.array([0, 2000, 4000, 6000, 8000, 10000, 12000, 14000])
    T_atm = np.array([288.15, 275.15, 262.15, 249.15, 236.15, 223.15, 216.65, 216.65])
    P_atm = np.array([101325, 79501, 61660, 47217, 35651, 26499, 19399, 14170])

    t_vuelo = np.linspace(0, 60, 1200)
    v_vuelo = 800 * np.sin(np.pi * t_vuelo / 60) * np.exp(-0.02 * t_vuelo)

    return voltaje_sensor, fuerza_real, matriz_estatica, vector_cargas, h_atm, T_atm, P_atm, t_vuelo, v_vuelo


def balance_masas(A, b, imprimir=True):
    reacciones = my_LU(A, b)
    if imprimir:
        imprimir_encabezado("APARTADO 1 | Balance de masas (sistema lineal)")
        print(f"Reacción del apoyo 1: {reacciones[0]:.0f} N")
        print(f"Reacción del apoyo 2: {reacciones[1]:.0f} N")
        print(f"Reacción del apoyo 3: {reacciones[2]:.0f} N")
        print(f"Peso total: {np.sum(reacciones):.0f} N")
        print(
            "\nInterpretación física\n"
            "Los tres apoyos distribuyen el peso de forma relativamente homogénea; "
            "las pequeñas diferencias se deben a los momentos externos."
        )
    return reacciones


def calibracion_motor(V, F, imprimir=True):
    coef = my_regresion(V, F, 1)
    c = coef[0]
    m = coef[1]
    F_cal = m * V + c
    ss_res = np.sum((F - F_cal) ** 2)
    ss_tot = np.sum((F - np.mean(F)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else 1.0
    if imprimir:
        operador = "-" if c < 0 else "+"
        imprimir_encabezado("APARTADO 2 | Calibración del motor (regresión lineal)")
        print(f"Pendiente: {m:.3f} kN/V")
        print(f"Ordenada en el origen: {c:.3f} kN")
        print(f"Recta ajustada: F(V) = {m:.3f} V {operador} {abs(c):.3f} kN")
        print(f"Coeficiente de determinación: R² = {r2:.6f}")
        print(
            "\nInterpretación física\n"
            f"El empuje aumenta aproximadamente {m:.3f} kN por cada voltio."
        )
    return m, c, F_cal


def perfil_atmosferico(t, h_atm, T_atm, imprimir=True):
    h = 300 * t
    h = np.clip(h, h_atm[0], h_atm[-1])
    T = np.zeros(len(t))

    for k in range(len(h)):
        j = np.searchsorted(h_atm, h[k], side="right") - 1
        j = np.clip(j, 0, len(h_atm) - 2)

        h1 = h_atm[j]
        h2 = h_atm[j + 1]
        T1 = T_atm[j]
        T2 = T_atm[j + 1]

        T[k] = T1 + (T2 - T1) * (h[k] - h1) / (h2 - h1)

    temperaturas = np.zeros(4)
    altitudes_referencia = [0, 10000, 12000, 14000]

    for k, altura in enumerate(altitudes_referencia):
        j = np.searchsorted(h_atm, altura, side="right") - 1
        j = np.clip(j, 0, len(h_atm) - 2)
        temperaturas[k] = my_interpolacion(
            altura,
            h_atm[j:j + 2],
            T_atm[j:j + 2],
            1
        )
    if imprimir:
        imprimir_encabezado("APARTADO 3 | Perfil atmosférico (interpolación 1D)")

        for etiqueta, temperatura in zip(
            ["inicial", "a 10 km", "a 12 km", "a 14 km"],
            temperaturas
        ):
            print(f"Temperatura {etiqueta}: {temperatura:.2f} K")

        print(
            "\nInterpretación física\n"
            "La temperatura disminuye con la altitud hasta una zona isotérmica "
            "a partir de los 12 km, donde se mantiene en 216,65 K."
        )

    return T


def regimen_transonico(t, T, h_atm, T_atm, mach_critico=1.2, imprimir=True):
    gamma = 1.4
    R = 287
    v = 800 * np.sin(np.pi * t / 60) * np.exp(-0.02 * t)
    a = np.sqrt(gamma * R * T)
    mach = v / a

    residuo = mach - mach_critico
    i = np.flatnonzero(residuo[:-1] * residuo[1:] <= 0)[0]
    t0 = t[i]
    t1 = t[i + 1]

    def f(x):
        j = np.searchsorted(h_atm, np.clip(300 * x, h_atm[0], h_atm[-1]), side="right") - 1
        j = np.clip(j, 0, len(h_atm) - 2)
        h1 = h_atm[j]
        h2 = h_atm[j + 1]
        T1 = T_atm[j]
        T2 = T_atm[j + 1]
        h = np.clip(300 * x, h1, h2)
        Tx = T1 + (T2 - T1) * (h - h1) / (h2 - h1)
        vx = 800 * np.sin(np.pi * x / 60) * np.exp(-0.02 * x)
        ax = np.sqrt(gamma * R * Tx)
        return vx / ax - mach_critico

    def df(x):
        dx = 1e-5
        return (f(x + dx) - f(x - dx)) / (2 * dx)

    tc = my_zero_hibrido(f, df, t0, t1)

    if imprimir:
        imprimir_encabezado("APARTADO 4 | Régimen transónico (ecuación no lineal)")
        print(f"Número de Mach crítico: {mach_critico:.2f}")
        print(f"Instante de cruce: {tc:.2f} s")
        print(f"Altitud aproximada: {300 * tc / 1000:.2f} km")
        print(f"Mach máximo: {np.max(mach):.2f}")
        print(
            "\nInterpretación física\n"
            "El cohete atraviesa el régimen transónico al aproximarse a la "
            "velocidad local del sonido, con cambios importantes en la resistencia "
            "aerodinámica y las presiones."
        )
    return tc, mach


def acelerometro_virtual(t, v, imprimir=True):
    a = my_derivada_finita_2d(t, v)
    if imprimir:
        i_velocidad_maxima = np.argmax(v)
        imprimir_encabezado("APARTADO 5 | Acelerómetro virtual (derivación numérica)")
        print(f"Aceleración inicial: {a[0]:.2f} m/s^2")
        print(f"Aceleración a velocidad máxima: {a[i_velocidad_maxima]:.2f} m/s^2")
        print(f"Aceleración mínima: {np.min(a):.2f} m/s^2")
        print(f"Instante de velocidad máxima: {t[i_velocidad_maxima]:.2f} s")
        print(
            "\nInterpretación física\n"
            "El cohete comienza acelerando; la aceleración es casi nula al alcanzar "
            "la velocidad máxima y después desacelera."
        )
    return a


def altitud_apogeo(t, v, imprimir=True):
    h = my_integral_trapecios(t, v)
    if imprimir:
        i_velocidad_maxima = np.argmax(v)
        imprimir_encabezado("APARTADO 6 | Altitud de apogeo (integración numérica)")
        print(f"Altitud máxima: {h / 1000:.2f} km")
        print(f"Tiempo hasta el apogeo: {t[-1]:.0f} s")
        print(f"Velocidad máxima: {np.max(v):.2f} m/s")
        print(f"Instante de velocidad máxima: {t[i_velocidad_maxima]:.2f} s")
        print(
            "\nInterpretación física\n"
            "El cohete alcanza unos 17,35 km a los 60 s. Su velocidad máxima "
            "ocurre antes, aproximadamente a los 23 s."
        )
    return h


def ejecutar():
    datos = datos_cohete()
    V, F, A, b, h_atm, T_atm, P_atm, t, v = datos

    reacciones = balance_masas(A, b)
    calibracion = calibracion_motor(V, F)
    temperatura = perfil_atmosferico(t, h_atm, T_atm)
    transonico = regimen_transonico(t, temperatura, h_atm, T_atm)
    aceleracion = acelerometro_virtual(t, v)
    altitud = altitud_apogeo(t, v)

    return reacciones, calibracion, temperatura, transonico, aceleracion, altitud
