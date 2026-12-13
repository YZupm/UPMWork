from pathlib import Path
from functools import partial
import subprocess
import sys
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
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

ANCHO_REPORTE = 28
TAMANO_REPORTE = 14
RELLENO_REPORTE = 0.15
INTERLINEADO_REPORTE = 1.1


def texto_reporte(titulo, valores, interpretacion):
    lineas = [titulo, *valores, "", "Interpretación:", interpretacion]
    return "\n".join(
        fill(linea, width=ANCHO_REPORTE) if linea else "" for linea in lineas
    )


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
    ax.set_title(titulo, fontsize=20)
    ax.set_ylabel(etiqueta_y, fontsize=20)
    if etiqueta_x:
        ax.set_xlabel(etiqueta_x, fontsize=17)
    ax.tick_params(axis="both", labelsize=17)
    ax.set_axisbelow(True)
    ax.grid(True, color="#dce5eb", linestyle="--", linewidth=0.7)


def dibujar_balance(ax, datos):
    reacciones = datos["reacciones"]
    ax.bar(["Apoyo 1", "Apoyo 2", "Apoyo 3"], reacciones, color="#2a9d8f",)
    preparar_ejes(ax, "Apartado 1: Balance de masas (Sistema Lineal)", "Fuerza [N]")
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
    preparar_ejes(ax, "Apartado 2: Calibración del motor (Regresión Lineal)", "Fuerza [kN]", "Voltaje [V]")
    ax.legend()
    ss_res = np.sum((datos["F"] - fuerza_calibrada) ** 2)
    ss_tot = np.sum((datos["F"] - np.mean(datos["F"])) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else 1.0
    operador = "-" if c < 0 else "+"
    return texto_reporte(
        "Calibración del motor",
        [
            f"Pendiente: {m:.3f} kN/V",
            f"Ordenada: {c:.3f} kN",
            f"F(V) = {m:.3f} V {operador} {abs(c):.3f} kN",
            f"R² = {r2:.6f}",
        ],
        f"El empuje aumenta aproximadamente {m:.3f} kN por cada voltio. "
        "La relación es prácticamente lineal y representa bien los datos "
        "experimentales.",
    )


def dibujar_atmosfera(ax, datos):
    t = datos["t"]
    temperatura = datos["temperatura"]
    ax.plot(t, temperatura, color="#277da1", linewidth=2)
    preparar_ejes(ax, "Apartado 3: Temperatura atmosférica (Interpolación 1D) ", "Temperatura [K]", "Tiempo [s]")
    ax.scatter(
        datos["h_atm"] / 300,
        datos["T_atm"],
        color="#e76f51",
        edgecolors="black",
        label="Puntos de interpolación",
        zorder=3,
    )
    ax.legend()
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
    preparar_ejes(ax, "Apartado 4: Régimen transónico (Ecuación No Lineal)", "Número de Mach", "Tiempo [s]")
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
    preparar_ejes(ax, "Apartado 5: Acelerómetro virtual (Derivación Numérica)", "Aceleración [m/s²]", "Tiempo [s]")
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
    indices = np.linspace(0, len(t) - 1, num=31, dtype=int)
    tiempos_muestreados = t[indices]
    velocidades_muestreadas = velocidad[indices]
    for i in range(len(indices) - 1):
        ax.fill(
            [
                tiempos_muestreados[i],
                tiempos_muestreados[i + 1],
                tiempos_muestreados[i + 1],
                tiempos_muestreados[i],
            ],
            [
                0,
                0,
                velocidades_muestreadas[i + 1],
                velocidades_muestreadas[i],
            ],
            facecolor="#90be6d",
            edgecolor="black",
            linewidth=0.6,
            alpha=0.8,
            label="Trapecios de integración" if i == 0 else None,
            zorder=1,
        )
    ax.plot(t, velocidad, color="#277da1", zorder=2)
    ax.scatter(
        tiempos_muestreados,
        velocidades_muestreadas,
        color="#2a9d8f",
        edgecolors="black",
        s=22,
        label="Puntos de integración",
        zorder=3,
    )
    preparar_ejes(ax, "Apartado 6: Altitud apogeo (Integración Numérica)", "Velocidad [m/s]", "Tiempo [s]")
    ax.legend()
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
    ax.set_xticklabels(FUNCIONES_VERIFICADAS, rotation=60, ha="right", fontsize=11)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0)
    ax.set_title("Apartado 7: Verificación de funciones", fontsize=15)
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


def ajustar_panel_resultado(fig, panel_resultado):
    escala = min(fig.get_figwidth() / 12, fig.get_figheight() / 7)
    panel_resultado.set_fontsize(TAMANO_REPORTE * escala)
    if not panel_resultado.get_text():
        return

    lineas = len(panel_resultado.get_text().splitlines())
    alto_original_pt = panel_resultado.get_fontsize() * (
        INTERLINEADO_REPORTE * (lineas - 1)
        + 1
        + 2 * RELLENO_REPORTE
    )
    alto_ejes = panel_resultado.axes.get_position().height
    alto_cuadro = min(
        alto_ejes,
        max(0.29, 1.05 * alto_original_pt / (72 * fig.get_figheight())),
    )
    panel_resultado.axes.patches[0].set_bounds(
        0, 1 - alto_cuadro / alto_ejes, 1, alto_cuadro / alto_ejes
    )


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
    panel_resultado.axes.set_visible(bool(texto))
    ajustar_panel_resultado(fig, panel_resultado)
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
    plt.subplots_adjust(left=0.37, right=0.96, top=0.86, bottom=0.38)
    fig.suptitle("AeroPy | Análisis de vuelo", fontsize=30, fontweight="bold")
    return fig, ax


def crear_panel_lateral(fig):
    fig.text(0.03, 0.88, "SECCIONES", fontsize=20, fontweight="bold")
    ax_selector = plt.axes([0.03, 0.55, 0.25, 0.29])
    ax_selector.set_facecolor("#e4edf2")
    selector = RadioButtons(ax_selector, APARTADOS, activecolor="#2a9d8f")
    ax_info = plt.axes([0.03, 0.0, 0.256, 0.50])
    ax_info.set_axis_off()
    ax_info.add_patch(
        FancyBboxPatch(
            (0, 0),
            1,
            1,
            boxstyle="round,pad=0",
            facecolor="#fff3cd",
            edgecolor="#e9c46a",
            transform=ax_info.transAxes,
        )
    )
    panel_resultado = ax_info.text(
        0.012,
        0.99,
        "",
        fontsize=TAMANO_REPORTE,
        linespacing=INTERLINEADO_REPORTE,
        transform=ax_info.transAxes,
        verticalalignment="top",
    )

    def actualizar_reporte_en_redimensionado(_event):
        ajustar_panel_resultado(fig, panel_resultado)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("resize_event", actualizar_reporte_en_redimensionado)
    return selector, panel_resultado


def crear_slider():
    ax_slider = plt.axes([0.36, 0.1775, 0.60, 0.025])
    slider_mach = Slider(
        ax_slider, "Mach crítico", 0.8, 2.5, valinit=1.2, color="#2a9d8f"
    )
    slider_mach.label.set_fontsize(16)
    slider_mach.valtext.set_fontsize(14)
    slider_mach.label.set_position((0.0, 1.15))
    slider_mach.label.set_ha("left")
    slider_mach.label.set_va("bottom")
    slider_mach.valtext.set_position((1.0, 1.15))
    slider_mach.valtext.set_ha("right")
    slider_mach.valtext.set_va("bottom")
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
