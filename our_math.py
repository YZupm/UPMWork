from math import prod
from numpy import dot, zeros, arange, newaxis, matmul, transpose, allclose, shape, ndim, array, clip, searchsorted, any, asarray, linspace
from numpy.linalg import cond, norm

# ==========================================
# 1. RESOLUCIÓN DE SISTEMAS DE ECUACIONES  =
# ==========================================

def my_Gauss(A, b):
    #Resuelve un sistema lineal A*x = b mediante Eliminación Gaussiana con vectorización.
    N = len(b)
    x = zeros(N)

    for i in range(N):
        factores = A[i+1:, i] / A[i, i]   # Vectorización para calcular factores de la columna
        A[i+1:, :] = A[i+1:, :] - factores[:, None] * A[i, :] # Resta vectorizada por filas
        b[i+1:] = b[i+1:] - factores * b[i]     

    for i in range(N-1, -1, -1):
        x[i] = (b[i] - dot(A[i, i+1:], x[i+1:])) / A[i, i]       
    return x


def my_LU(A, b):
    #Realiza la descomposición LU y resuelve el sistema lineal A*x = b.
    N = len(b)
    x = zeros(N)
    y = zeros(N)
    
    if cond(A) < 1e12 and len(A) == len(b):  
        L, U = zeros((N, N)), zeros((N, N))
        L[arange(N), arange(N)] = 1
        U[arange(N), arange(N)] = A[arange(N), arange(N)]
        
        for k in range(N):
            U[k, k:] = A[k, k:] - dot(L[k, :k], U[:k, k:])
            if U[k, k] == 0:
                 raise ValueError("Cero en la diagonal; Se necesita pivote")
            L[k + 1:, k] = (A[k + 1:, k] - dot(L[k + 1:, :k], U[:k, k])) / U[k, k]
    else: 
        raise ValueError("Validez comprometida o dimensiones incompatibles")

    if not allclose(matmul(L, U), A):
        raise ValueError("Error en el proceso de descomposición LU")
    else: 
        for i in range(N):
            y[i] = b[i] - dot(L[i, :i], y[:i])
        for i in range(N - 1, -1, -1):
            x[i] = (y[i] - dot(U[i, i + 1:], x[i + 1:])) / U[i, i]
    return x


def my_Jacobi(A, b):
    #Resuelve sistemas de ecuaciones mediante el método iterativo de Jacobi.
    max_iter = 100
    tol = 1e-12       #La tolerancia esta elegida para que sea suficientemente preciso. Cerca de 10^-15, la diferencia no suele llegar a menos de 10^-15, asi que recorre las 100 iteraciones
    N = len(b)
    x2, x1, R = zeros(N), zeros(N), zeros(N)
    LU = zeros((N, N))
    LU[:, :] = A[:, :]
    
    for i in range(N):
        LU[i, i] = 0
        
    diagonal = A[arange(N), arange(N)]

    if any(diagonal == 0):
        raise ValueError("La diagonal contiene ceros")
    else:
        for _ in range(max_iter):
            x2 = (b - matmul(LU, x1)) / diagonal
            if norm(x2 - x1) < tol:
                return x2
            x1 = x2.copy()
        return x1


def my_Gauss_Seidel(A, b):
    #Resuelve sistemas de ecuaciones mediante el método iterativo de Gauss-Seidel.
    max_iter = 100
    tol = 1e-12
    N = len(b)
    x2, x1, R = zeros(N), zeros(N), zeros(N)
    diagonal = A[arange(N), arange(N)]
    
    if any(diagonal == 0):
        raise ValueError("La diagonal contiene ceros")
        
    for _ in range(max_iter):
        for i in range(N):
            R[i] = b[i] - dot(A[i, i+1:], x1[i+1:])
        for i in range(N):
            x2[i] = ((R[i] - dot(A[i, :i], x2[:i])) / diagonal[i])
        if norm(x2 - x1) < tol:
            return x2
        x1 = x2.copy()

    return x1


# ==========================================
# 2. REGRESIÓN E INTERPOLACIÓN             =
# ==========================================

def my_Vandermonde(n, m, array_in):
    #Construye y devuelve una matriz de Vandermonde rectangular de tamaño n x m.
    N = max(n, m)
    x = array_in
    A = x[:, newaxis] ** arange(N)
    B = A[0:n, 0:m]
    return B


def my_regresion(x_datos, y_datos, degree):
    #Realiza una regresión polinómica por mínimos cuadrados utilizando matrices.
    if ndim(x_datos) != 1 or ndim(y_datos) != 1 or shape(x_datos) != shape(y_datos):
        raise ValueError("Los vectores de datos no cuadran o no están bien introducidos")
    if not isinstance(degree, int) or degree < 0:
        raise ValueError("El grado debe ser un entero positivo")
    if degree >= len(x_datos):
        raise ValueError("El grado debe ser menor que el número de datos")

    V = my_Vandermonde(len(x_datos), degree + 1, x_datos)
    normal_matrix = matmul(transpose(V), V)
    right_hand_side = matmul(transpose(V), y_datos)

    return my_Gauss(normal_matrix, right_hand_side)


def my_Lagrange_pol(x_punto, x_datos, j):
    #Calcula el término base j-ésimo para el polinomio de Lagrange.
    x_punto = asarray(x_punto, dtype=float)
    x_datos = asarray(x_datos, dtype=float)
    numerador = prod(x_punto - x_datos[i] for i in range(len(x_datos)) if i != j)
    denominador = prod(x_datos[j] - x_datos[i] for i in range(len(x_datos)) if i != j)
    return numerador / denominador


def my_interpolacion(x_punto, x_datos, y_datos, degree):
    #Realiza interpolación evaluando el polinomio de Lagrange.
    return sum(y_datos[j] * my_Lagrange_pol(x_punto, x_datos, j) for j in range(degree + 1))


def temperatura_cohete(t, h_atm, T_atm):
    #Calcula la temperatura atmosférica interpolada en función del tiempo de vuelo.
    h_cohete = 300 * t
    h = clip(h_cohete, h_atm[0], h_atm[-1])
    T = zeros(len(h))

    for k, h_k in enumerate(h):
        j = searchsorted(h_atm, h_k, side="right") - 1
        j = clip(j, 0, len(h_atm) - 2)
        T[k] = my_interpolacion(h_k, h_atm[j:j + 2], T_atm[j:j + 2], 1)

    return T


# ==========================================
# 3. MÉTODOS DE BÚSQUEDA DE RAÍCES         =
# ==========================================

def my_zero_Newton(f, dfdx, x0):
    #Calcula la raíz de una función no lineal mediante el método abierto de Newton-Raphson.
    x1 = x0
    dx = -f(x1) / dfdx(x1)
    n_iter = 0
    tolerance = 1e-12    
    while abs(dx) > tolerance and n_iter < 100:
        derivada = dfdx(x0)
        if derivada == 0:
            raise ZeroDivisionError("La derivada es cero; Newton-Raphson no puede continuar")
        dx = -f(x1) / dfdx(x1)
        x2 = x1 + dx
        x1 = x2
        n_iter += 1
    return x1


def my_zero_secante(f, x0, x1):
    #Calcula la raíz de una función no lineal mediante el método de la secante.
    dx = x0 - x1
    tolerance = 1e-12
    n_iter = 0
    while abs(dx) > tolerance and n_iter < 100:
        derivada = (x1 - x0) / (f(x1) - f(x0))
        if derivada == 0:
            raise ZeroDivisionError("La derivada es cero; el método de la secante no puede continuar")
        x2 = x0 - f(x0) * (x1 - x0) / (f(x1) - f(x0))
        x1 = x2
        n_iter += 1
    return x1


def my_zero_bisección(f, a, b):
    #Calcula la raíz de una función no lineal dentro del intervalo [a, b] usando bisección.
    x1, x2 = a, b
    n_iter = 0
    tolerance = 1e-12
    xm = 0
    if f(a) == 0:
            return a
    if f(b) == 0:
            return b
    while abs(x2 - x1) >= tolerance and n_iter < 100:
        n_iter += 1
        xm = (x1 + x2) / 2
        if f(xm) * f(x2) >= 0:
            x2 = xm
        else:
            x1 = xm
    return xm

def my_zero_hibrido(f, dfdx, a, b):
    
    #Aproxima una raíz usando Newton-Raphson, con bisección como método de respaldo.
    
    tolerancia = 1e-12
    max_iter = 100

    fa = f(a)
    fb = f(b)

    if fa == 0:
        return a
    if fb == 0:
        return b
    if fa * fb > 0:
        raise ValueError("La función debe tener signos opuestos en [a, b]")

    x1 = a
    x2 = b
    x = (a + b) / 2.0
    fx = f(x)

    for _ in range(max_iter):
        if abs(x2 - x1) <= tolerancia:
            return x

        derivada = dfdx(x)

        if derivada == 0:
            # No es seguro aplicar Newton
            xn = (x1 + x2) / 2.0
        else:
            xn = x - fx / derivada

            # Si Newton sale del intervalo o avanza demasiado poco,
            # usar bisección
            if xn <= x1 or xn >= x2:
                xn = (x1 + x2) / 2.0

        fn = f(xn)

        if fn == 0:
            return xn

        # Actualizar el intervalo manteniendo los signos opuestos
        if fa * fn < 0:
            x2 = xn
            fb = fn
        else:
            x1 = xn
            fa = fn

        x = xn
        fx = fn

    return x

# ==========================================
# 4. DERIVACIÓN E INTEGRACIÓN NUMÉRICA     =
# ==========================================

def my_derivada_finita_1d(x_datos, y_datos):
    #Calcula la derivada numérica mediante diferencias finitas progresivas.
    dx = x_datos[1] - x_datos[0]
    derivadas = zeros(len(x_datos) - 1)
    for i in range(len(x_datos) - 1):
        derivadas[i] = (y_datos[i + 1] - y_datos[i]) / dx
    return derivadas 


def my_derivada_finita_2d(x_datos, y_datos):
    #Calcula la derivada usando diferencias finitas y tres puntos de forma centrada; y adelantada y retrasada para los extremos.
    n = len(x_datos)
    dx = x_datos[1] - x_datos[0]
    derivadas = zeros(n)
    
    if n > 3:
        derivadas[0] = (-3 * y_datos[0] + 4 * y_datos[1] - y_datos[2]) / (2 * dx)
        derivadas[-1] = (3 * y_datos[-1] - 4 * y_datos[-2] + y_datos[-3]) / (2 * dx)

        for i in range(1, n - 1):
            derivadas[i] = (y_datos[i + 1] - y_datos[i - 1]) / (2 * dx)
    else:
        raise ValueError("No hay suficientes datos para una derivada finita de alta precisión")
    return derivadas


def my_integral_Riemann(x_datos, y_datos):
    #Calcula la integral numérica aproximada mediante la suma de Riemann.
    dx = x_datos[1] - x_datos[0]
    S = sum(dx * y_datos[i] for i in range((len(y_datos) - 1)))
    return S


def my_integral_trapecios(x_datos, y_datos):
    #Calcula la integral numérica aplicando la regla de los trapecios.
    dx = x_datos[1] - x_datos[0]
    n = len(y_datos)
    extremos = y_datos[0] + y_datos[-1]
    S = sum(2 * y_datos[i] for i in range(1, n - 1))
    return (dx / 2) * (S + extremos)


def my_integral_Simpson(x_datos, y_datos):
    #Calcula la integral numérica aplicando la regla de Simpson (requiere n impar).
    dx = x_datos[1] - x_datos[0]
    n = len(y_datos)

    if n % 2 == 1: 
        extremos = y_datos[0] + y_datos[-1]
        S1 = sum(4 * y_datos[i] for i in range(1, n - 1, 2))
        S2 = sum(2 * y_datos[i] for i in range(2, n - 1, 2))
        return (dx / 3) * (extremos + S1 + S2)
    else:
        raise ValueError("Introduce un número impar de datos para la regla de Simpson")