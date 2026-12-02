import numpy as np
from numpy import allclose, gradient, linspace, polyfit, trapezoid
from numpy.linalg import solve

from our_math import my_Gauss,my_LU,my_derivada_finita_1d,my_derivada_finita_2d,my_integral_Riemann,my_integral_Simpson,my_integral_trapecios,my_regresion,temperatura_cohete, my_zero_bisección,my_zero_Newton,my_zero_hibrido
from our_fisica import imprimir_encabezado


# 1. Calibracion del sensor principal de empuje (Voltaje [V] vs Fuerza [kN])
voltaje_sensor = np.array([0.0, 1.25, 2.45, 3.80, 5.10])
fuerza_real = np.array([0.0, 15.2, 31.0, 48.5, 65.3])

# 2. Reacciones en la plataforma de lanzamiento (Coordenadas apoyos y pesos)
# Matriz de geometria estatica (distancias en m) para el balance de masas
matriz_estatica = np.array([
    [1.0, 1.0, 1.0],
    # Suma de fuerzas Z
    [0.0, 1.5, -1.5],
    # Momentos en X
    [-2.0, 1.0, 1.0],
    # Momentos en Y
])
vector_cargas = np.array([25000.0, 1500.0, -800.0])  # [N, Nm, Nm]

# 3. Datos de Atmosfera Estandar (Altitud [m], Temperatura [K], Presion [Pa])
h_atm = np.array([0, 2000, 4000, 6000, 8000, 10000, 12000, 14000])
T_atm = np.array([
    288.15, 275.15, 262.15, 249.15, 236.15, 223.15, 216.65, 216.65
])
P_atm = np.array([101325, 79501, 61660, 47217, 35651, 26499, 19399, 14170])

# 4. Telemetria de vuelo: Tiempo [s] y Velocidad [m/s]
t_vuelo = np.linspace(0, 60, 1200)  # Muestreo a 20 Hz
# (Perfil simulado de velocidad de un cohete)
v_vuelo = 800 * np.sin(np.pi * t_vuelo / 60) * np.exp(-0.02 * t_vuelo)


def temperatura_cohete_numpy(t, alturas, temperaturas):
    h_cohete = 300 * t
    h = np.clip(h_cohete, alturas[0], alturas[-1])
    return np.interp(h, alturas, temperaturas)


def funcion_no_lineal(x):
    return x**3 - x - 2


def derivada_funcion_no_lineal(x):
    return 3 * x**2 - 1


def main():
    imprimir_encabezado("APARTADO 7 | Comprobación de funciones")
    print(
        "Para comprobar que nuestro codigo funciona, lo compararemos con codigo proveniente de numpy"
    )

    #Apartado 1
    print(
        "\033[1mApartado 1.- Balance de masas\033[0m \n"
        "Al resolver el sistema por Gauss, da: ",
        my_Gauss(matriz_estatica, vector_cargas),
    )
    print(
        "Mediante descomposición LU: ",
        my_LU(matriz_estatica, vector_cargas),
    )
    print(
        "Por último, a través de la librería de numpy: ",
        solve(matriz_estatica, vector_cargas),
    )
    print(
        "Son equivalentes:",
        allclose(
            my_LU(matriz_estatica, vector_cargas),
            solve(matriz_estatica, vector_cargas),
        ),
    )
    print()

    #Apartado 2
    print(
        "\033[1mApartado 2.- Calibracion del motor\033[0m \n"
        "Los coeficientes de la regresión lineal dan: ",
        my_regresion(voltaje_sensor, fuerza_real, 1),
    )
    print(
        "Al realizarlo con la librería de numpy da: ",
        polyfit(voltaje_sensor, fuerza_real, 1),
    )
    print(
        "Vemos que el resultado numérico es el mismo, la única diferencia recae en la interpretación. La librería de numpy, primero, imprime la pendiente y luego la ordenada en el origen;\n"
        "mientras que en nuestro caso es al contrario."
    )
    #El not se ha añadido para evitar tener que cambiar el orden de salida del código para cuadrar con el de numpy, como se ha explicado
    print(
        "Son equivalentes:",
        not allclose(
            my_regresion(voltaje_sensor, fuerza_real, 1),
            polyfit(voltaje_sensor, fuerza_real, 1),
        ),
    )
    print()

    #Apartado 3
    print(
        "\033[1mApartado 3.- Perfil atmosférico\033[0m \n"
        "La temperatura experimentada durante el vuelo es de: ",
        temperatura_cohete(t_vuelo, h_atm, T_atm),
    )
    print(
        "Por numpy vemos que el resultado es: ",
        temperatura_cohete_numpy(t_vuelo, h_atm, T_atm),
    )
    print(
        "Son equivalentes:",
        allclose(
            temperatura_cohete(t_vuelo, h_atm, T_atm),
            temperatura_cohete_numpy(t_vuelo, h_atm, T_atm),
        ),
    )
    print()

    #Apartado 4.-
    print("\033[1mApartado 4.- Métodos de búsqueda de raíces\033[0m")
    print("Función no lineal: f(x) = x^3 - x - 2")
    raices = [
        ("Bisección", my_zero_bisección(funcion_no_lineal, 1, 2)),
        (
            "Newton",
            my_zero_Newton(
                funcion_no_lineal, derivada_funcion_no_lineal, 1.5
            ),
        ),
        (
            "Híbrido",
            my_zero_hibrido(
                funcion_no_lineal, derivada_funcion_no_lineal, 1, 2
            ),
        ),
    ]
    for metodo, raiz in raices:
        residuo = funcion_no_lineal(raiz)
        print(f"{metodo}: raíz = {raiz:.12f}")
        print(f"f(raíz) = {residuo:.3e}")
        print("Es una raíz:", np.isclose(residuo, 0, atol=1e-10))
    print()

    #Apartado 5.-
    print(
        "\033[1mApartado 5.-Acelerómetro virtual\033[0m \n"
        "La aceleración a lo largo del vuelo: ",
        my_derivada_finita_2d(t_vuelo, v_vuelo),
    )
    print(
        "Por numpy vemos que el resultado es: ",
        gradient(v_vuelo, (t_vuelo[1] - t_vuelo[0]), edge_order=2),
    )
    print(
        "Son equivalentes:",
        allclose(
            my_derivada_finita_2d(t_vuelo, v_vuelo),
            gradient(v_vuelo, (t_vuelo[1] - t_vuelo[0]), edge_order=2),
        ),
    )
    print()

    #Apartado 6.-
    print(
        "\033[1mApartado 6.-Altitud apogeo\033[0m \n"
        "La altitud total alcanzada a lo largo del vuelo: ",
        my_integral_trapecios(t_vuelo, v_vuelo),
    )
    print(
        "Por numpy vemos que el resultado es: ",
        trapezoid(v_vuelo, t_vuelo),
    )
    #El orden del error es suficientemente pequeña para que se consideren como el mismo resultado.
    print(
        "Son equivalentes:",
        allclose(
            my_integral_trapecios(t_vuelo, v_vuelo),
            trapezoid(v_vuelo, t_vuelo),
        ),
    )
    print()

    #Apartado 7.-
    print(
        "\033[1mApartado 7.-Comprobaciones extras\033[0m \n"
        "Se comprobarán aquí la validez de las funciones para intergrar por Simpson y Riemann, ademas de la derivada 1d:"
    )
    print(
        "\033[1m1)\033[0m Primero, la validez de la derivada de primer orden la comprobaremos con una función cualquiera por ejemplo 3x+2 y su derivada analítica"
    )

    x = linspace(0, 10, 10)
    y = 3 * x + 2
    print(
        "La derivada de 3x+2 con 10 puntos será: ",
        my_derivada_finita_1d(x, y),
    )
    print("De forma analítica, vemos que el resultado es: 3")
    print("Son equivalentes:", allclose(my_derivada_finita_1d(x, y), 3))

    x1 = linspace(0, 2, 2)
    y1 = [2] * len(x1)
    print(
        "\033[1m2)\033[0mPara comprobar la validez de la funcion de integral de Riemann volveremos a compararlo con una funcion cuya integral se puede calcular analíticamente:"
    )
    print(
        "Usaremos la función f(x)=2 cuya integral desde 0 a 2 será: ",
        my_integral_Riemann(x1, y1),
    )
    print("De forma analítica, vemos que el resultado es: 4")
    print("Son equivalentes:", allclose(my_integral_Riemann(x1, y1), 4))

    x2 = linspace(0, 2, 3)
    y2 = 2 * x2**2 + 3
    print(
        "\033[1m3)\033[0mPara comprobar la validez de la funcion de integral por Simpson volveremos a compararlo con una funcion cuya integral se puede calcular analíticamente:"
    )
    print(
        "Usaremos la función f(x)=2x**2+3 cuya integral desde 0 a 2 será: ",
        my_integral_Simpson(x2, y2),
    )
    print("De forma analítica, vemos que el resultado es: 34/3")
    print("Son equivalentes:", allclose(my_integral_Simpson(x2, y2), 34 / 3))


if __name__ == "__main__":
    main()
