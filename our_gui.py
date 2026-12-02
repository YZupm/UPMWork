from pathlib import Path
from functools import partial
import subprocess
import sys
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Slider
import numpy as np

import our_fisica


APARTADOS = [
    "1. Balance",
    "2. Calibración",
    "3. Atmósfera",
    "4. Mach",
    "5. Aceleración",
    "6. Altitud",
    "7. Verificación",
]

FUNCIONES_VERIFICADAS = [
    "my_LU",
    "my_regresion",
    "temperatura_cohete",
    "my_derivada_finita_2d",
    "my_integral_trapecios",
    "my_derivada_finita_1d",
    "my_integral_Riemann",
    "my_integral_Simpson",
]


def texto_reporte(titulo, valores, interpretacion):
    lineas = [titulo, *valores, "", "Interpretación:"]
    lineas.append(fill(interpretacion, width=48))
    return "\n".join(lineas)


def cargar_datos():
    V, F, A, b, h_atm, T_atm, _, t, v = our_fisica.datos_cohete()

    return {
        "V": V,
        "F": F,
        "h_atm": h_atm,
        "T_atm": T_atm,
        "t": t,
        "v": v,
        "reacciones": our_fisica.balance_masas(A, b, imprimir=False),
        "calibracion": our_fisica.calibracion_motor(V, F, imprimir=False),
        "temperatura": our_fisica.perfil_atmosferico(
            t, h_atm, T_atm, imprimir=False
        ),
        "aceleracion": our_fisica.acelerometro_virtual(t, v, imprimir=False),
        "altitud": our_fisica.altitud_apogeo(t, v, imprimir=False),
    }


def preparar_ejes(ax, titulo, etiqueta_y, etiqueta_x=""):
    ax.set_title(titulo)
    ax.set_ylabel(etiqueta_y)
    if etiqueta_x:
        ax.set_xlabel(etiqueta_x)
    ax.set_axisbelow(True)
    ax.grid(True, color="#dce5eb", linestyle="--", linewidth=0.7)


def dibujar_balance(ax, datos):
    reacciones = datos["reacciones"]
    ax.bar(["Apoyo 1", "Apoyo 2", "Apoyo 3"], reacciones, color="#2a9d8f")
    preparar_ejes(ax, "Apartado 1: Balance de masas", "Fuerza [N]")
    return texto_reporte(
        "Balance de masas",
        [
            f"Apoyo 1: {reacciones[0]:.0f} N",
            f"Apoyo 2: {reacciones[1]:.0f} N",
            f"Apoyo 3: {reacciones[2]:.0f} N",
            f"Peso total: {np.sum(reacciones):.0f} N",
        ],
        "Los tres apoyos distribuyen el peso de forma relativamente homogénea, "
        "con pequeñas diferencias por los momentos externos.",
    )


def dibujar_calibracion(ax, datos):
    m, c, fuerza_calibrada = datos["calibracion"]
    ax.scatter(datos["V"], datos["F"], color="#e76f51", label="Datos")
    ax.plot(datos["V"], fuerza_calibrada, color="#457b9d", label="Recta ajustada")
    preparar_ejes(ax, "Apartado 2: Calibración del motor", "Fuerza [kN]", "Voltaje [V]")
    ax.legend()
    r2 = 1 - np.sum((datos["F"] - fuerza_calibrada) ** 2) / np.sum(
        (datos["F"] - np.mean(datos["F"])) ** 2
    )
    operador = "-" if c < 0 else "+"
    return texto_reporte(
        "Calibración del motor",
        [
            f"Pendiente: {m:.3f} kN/V",
            f"Ordenada: {c:.3f} kN",
            f"F(V) = {m:.3f} V {operador} {abs(c):.3f} kN",
        ],
        "El empuje aumenta aproximadamente 12,856 kN por cada voltio. "
        "La relación es prácticamente lineal y representa bien los datos "
        "experimentales.",
    )


def dibujar_atmosfera(ax, datos):
    t = datos["t"]
    temperatura = datos["temperatura"]
    ax.plot(t, temperatura, color="#277da1", linewidth=2)
    preparar_ejes(ax, "Apartado 3: Temperatura atmosférica", "Temperatura [K]", "Tiempo [s]")
    alturas = [0, 10000, 12000, 14000]
    temperaturas = np.interp(alturas, datos["h_atm"], datos["T_atm"])
    return texto_reporte(
        "Perfil atmosférico",
        [
            f"Temperatura inicial: {temperaturas[0]:.2f} K",
            f"A 10 km: {temperaturas[1]:.2f} K",
            f"A 12 km: {temperaturas[2]:.2f} K",
            f"A 14 km: {temperaturas[3]:.2f} K",
        ],
        "La temperatura disminuye con la altitud hasta una zona isotérmica "
        "a partir de los 12 km, donde se mantiene en 216,65 K, al alcanzar "
        "la baja estratosfera a unos 11 km.",
    )


def dibujar_mach(ax, datos, mach_critico):
    t = datos["t"]
    mach = datos["v"] / np.sqrt(1.4 * 287 * datos["temperatura"])
    mach_maximo = np.max(mach)

    ax.plot(t, mach, color="#7b2cbf", label="Mach")
    preparar_ejes(ax, "Apartado 4: Régimen transónico", "Número de Mach", "Tiempo [s]")
    ax.legend()

    if mach_critico > mach_maximo:
        return texto_reporte(
            "Régimen transónico",
            [
                f"Mach crítico: {mach_critico:.2f}",
                f"Mach máximo: {mach_maximo:.2f}",
            ],
            "El cohete no alcanza el Mach crítico seleccionado durante el vuelo.",
        )

    tc, _ = our_fisica.regimen_transonico(
        t,
        datos["temperatura"],
        datos["h_atm"],
        datos["T_atm"],
        mach_critico,
        imprimir=False,
    )
    ax.axhline(mach_critico, color="#f4a261", linestyle="--")
    ax.plot(tc, mach_critico, "o", color="#f4a261")
    return texto_reporte(
        "Régimen transónico",
        [
            f"Mach crítico: {mach_critico:.2f}",
            f"Instante de cruce: {tc:.2f} s",
            f"Altitud aproximada: {300 * tc / 1000:.2f} km",
            f"Mach máximo: {mach_maximo:.2f}",
        ],
        "El cohete atraviesa el régimen transónico al aproximarse a la "
        "velocidad local del sonido, con cambios importantes en la resistencia "
        "aerodinámica y las presiones.",
    )


def dibujar_aceleracion(ax, datos):
    t = datos["t"]
    aceleracion = datos["aceleracion"]
    ax.plot(t, aceleracion, color="#e76f51", linewidth=1.8)
    preparar_ejes(ax, "Apartado 5: Acelerómetro virtual", "Aceleración [m/s²]", "Tiempo [s]")
    indice_max_velocidad = np.argmax(datos["v"])
    return texto_reporte(
        "Acelerómetro virtual",
        [
            f"Aceleración inicial: {aceleracion[0]:.2f} m/s^2",
            f"Aceleración en velocidad máxima: "
            f"{aceleracion[indice_max_velocidad]:.2f} m/s^2",
            f"Aceleración mínima: {np.min(aceleracion):.2f} m/s^2",
            f"Velocidad máxima a los {t[indice_max_velocidad]:.2f} s",
        ],
        "El cohete comienza acelerando; la aceleración es casi nula al alcanzar "
        "la velocidad máxima y después desacelera.",
    )


def dibujar_altitud(ax, datos):
    t, velocidad = datos["t"], datos["v"]
    ax.plot(t, velocidad, color="#277da1")
    ax.fill_between(t, 0, velocidad, color="#90be6d", alpha=0.25)
    preparar_ejes(ax, "Apartado 6: Altitud apogeo", "Velocidad [m/s]", "Tiempo [s]")
    indice_max_velocidad = np.argmax(velocidad)
    return texto_reporte(
        "Altitud de apogeo",
        [
            f"Altitud máxima: {datos['altitud'] / 1000:.2f} km",
            f"Tiempo hasta el apogeo: {t[-1]:.0f} s",
            f"Velocidad máxima: {np.max(velocidad):.2f} m/s",
            f"Velocidad máxima a los {t[indice_max_velocidad]:.2f} s",
        ],
        "El cohete alcanza unos 17,35 km a los 60 s. Su velocidad máxima "
        "ocurre antes, aproximadamente a los 23 s.",
    )


def ejecutar_verificacion():
    ruta_pruebas = Path(__file__).with_name("our_math_test.py")
    resultado = subprocess.run(
        [sys.executable, str(ruta_pruebas)],
        cwd=ruta_pruebas.parent,
        capture_output=True,
        text=True,
    )
    comprobaciones = [
        linea.rsplit(":", 1)[-1].strip()
        for linea in resultado.stdout.splitlines()
        if "Son equivalentes:" in linea
    ]
    return [
        indice < len(comprobaciones) and comprobaciones[indice] == "True"
        for indice in range(len(FUNCIONES_VERIFICADAS))
    ]


def dibujar_verificacion(ax):
    resultados = ejecutar_verificacion()
    colores = ["#2a9d8f" if correcto else "#e63946" for correcto in resultados]
    posiciones = np.arange(len(FUNCIONES_VERIFICADAS))

    ax.scatter(posiciones, np.ones(len(posiciones)), s=150, c=colores)
    ax.set_xlim(-0.5, len(posiciones) - 0.5)
    ax.set_ylim(0, 1.5)
    ax.set_xticks(posiciones)
    ax.set_xticklabels(FUNCIONES_VERIFICADAS, rotation=60, ha="right", fontsize=8)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0)
    ax.set_title("Apartado 7: Verificación de funciones")
    for borde in ax.spines.values():
        borde.set_visible(False)
    return ""


DIBUJADORES = {
    APARTADOS[0]: dibujar_balance,
    APARTADOS[1]: dibujar_calibracion,
    APARTADOS[2]: dibujar_atmosfera,
    APARTADOS[3]: dibujar_mach,
    APARTADOS[4]: dibujar_aceleracion,
    APARTADOS[5]: dibujar_altitud,
    APARTADOS[6]: dibujar_verificacion,
}


def dibujar_apartado(ax, panel_resultado, fig, apartado, datos, mach_critico):
    ax.clear()
    ax.set_facecolor("#fbfdff")
    dibujador = DIBUJADORES[apartado]
    if apartado == "4. Mach":
        texto = dibujador(ax, datos, mach_critico)
    elif apartado == "7. Verificación":
        texto = dibujador(ax)
    else:
        texto = dibujador(ax, datos)
    panel_resultado.set_text(texto)
    fig.canvas.draw_idle()


def cambiar_apartado(label, ax, ax_slider, panel_resultado, fig, datos, estado):
    estado["apartado"] = label
    ax_slider.set_visible(label == "4. Mach")
    dibujar_apartado(
        ax, panel_resultado, fig, label, datos, estado["mach"]
    )


def cambiar_mach(valor, ax, panel_resultado, fig, datos, estado):
    estado["mach"] = valor
    if estado["apartado"] == "4. Mach":
        dibujar_apartado(
            ax, panel_resultado, fig, "4. Mach", datos, valor
        )


def crear_figura():
    fig, ax = plt.subplots(figsize=(12, 7))
    fig.canvas.manager.set_window_title("AeroPy-I - Dashboard")
    fig.set_facecolor("#f1f5f8")
    ax.set_facecolor("#fbfdff")
    plt.subplots_adjust(left=0.37, right=0.96, top=0.88, bottom=0.17)
    fig.suptitle("AeroPy | Análisis de vuelo", fontsize=15, fontweight="bold")
    return fig, ax


def crear_panel_lateral(fig):
    fig.text(0.03, 0.88, "SECCIONES", fontsize=10, fontweight="bold")
    ax_selector = plt.axes([0.03, 0.37, 0.23, 0.47])
    ax_selector.set_facecolor("#e4edf2")
    selector = RadioButtons(ax_selector, APARTADOS, activecolor="#2a9d8f")
    ax_info = plt.axes([0.03, 0.12, 0.25, 0.22])
    ax_info.set_axis_off()
    panel_resultado = ax_info.text(
        0.04,
        0.96,
        "",
        fontsize=7.5,
        transform=ax_info.transAxes,
        verticalalignment="top",
        bbox={
            "facecolor": "#fff3cd",
            "edgecolor": "#e9c46a",
            "boxstyle": "round,pad=0.45",
        },
    )
    return selector, panel_resultado


def crear_slider():
    ax_slider = plt.axes([0.39, 0.07, 0.50, 0.035])
    slider_mach = Slider(
        ax_slider, "Mach crítico", 0.8, 2.5, valinit=1.2, color="#2a9d8f"
    )
    ax_slider.set_visible(False)
    return ax_slider, slider_mach


def conectar_controles(
    selector, slider, ax, ax_slider, panel, fig, datos, estado
):
    selector.on_clicked(
        partial(
            cambiar_apartado,
            ax=ax,
            ax_slider=ax_slider,
            panel_resultado=panel,
            fig=fig,
            datos=datos,
            estado=estado,
        )
    )
    slider.on_changed(
        partial(
            cambiar_mach,
            ax=ax,
            panel_resultado=panel,
            fig=fig,
            datos=datos,
            estado=estado,
        )
    )


def launch_dashboard():
    datos = cargar_datos()
    estado = {"apartado": APARTADOS[0], "mach": 1.2}
    fig, ax = crear_figura()
    selector, panel = crear_panel_lateral(fig)
    ax_slider, slider = crear_slider()
    conectar_controles(
        selector, slider, ax, ax_slider, panel, fig, datos, estado
    )
    dibujar_apartado(
        ax, panel, fig, estado["apartado"], datos, estado["mach"]
    )
    plt.show()


if __name__ == "__main__":
    launch_dashboard()
