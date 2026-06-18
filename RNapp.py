import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.title("Simulador del Perceptrón de Rosenblatt (1958)")
st.write("Explica de forma fácil cómo la aleatoriedad y el umbral (θ) generan Separabilidad Estadística.")

# 1. PARÁMETROS FÍSICOS DEL PAPER (Los 6 parámetros de Rosenblatt)
st.sidebar.header("Parámetros Físicos de la Red")
N_S = st.sidebar.slider("Tamaño de la Retina (S-points)", 100, 1000, 400)
N_A = st.sidebar.slider("Número de Unidades Asociativas (N_A)", 10, 500, 100)
theta = st.sidebar.slider("Umbral de Activación (θ)", 1, 10, 3)
x_conexiones = st.sidebar.slider("Conexiones excitatorias por celda (x)", 1, 10, 4)

# 2. SIMULACIÓN DEL ESTÍMULO
st.subheader("1. Fase Predominante: Activación de la Retina")
R_estimulo = st.slider("Proporción de la retina iluminada (R)", 0.1, 1.0, 0.5)

# Crear Retina aleatoria (1 = iluminado, 0 = oscuro)
retina = np.random.choice([1, 0], size=N_S, p=[R_estimulo, 1 - R_estimulo])

# 3. CONEXIONES ALEATORIAS A CAPA ASOCIATIVA (Arquitectura Figura 1)
conexiones = np.random.choice([1, 0], size=(N_A, N_S), p=[x_conexiones/N_S, 1 - x_conexiones/N_S])

# Calcular la excitación neta recibida por cada Unidad A
excitacion_neta = np.dot(conexiones, retina)

# Aplicar el Umbral Fijo Theta (θ) para obtener Pa
unidades_A_activas = (excitacion_neta >= theta).astype(int)
P_a_real = np.mean(unidades_A_activas)

# 4. RENDERIZADO DE RESULTADOS Y GRÁFICO OPTIMIZADO
st.metric(label="Proporción de Activación Real obtenida (P_a)", value=f"{P_a_real:.2%}")

# Generar un gráfico más grande y con etiquetas claras
fig, ax = plt.subplots(figsize=(8, 4))  # Se duplicó el ancho para mejor visibilidad en pantallas
barras = ax.bar(
    ["Unidades A Activas\n(e - i >= θ)", "Unidades A Inactivas\n(e - i < θ)"],
    [sum(unidades_A_activas), N_A - sum(unidades_A_activas)],
    color=["#2C3E50", "#BDC3C7"],
    edgecolor="black",
    width=0.5
)

# Añadir los valores numéricos encima de cada barra para facilitar la lectura rápida
for barra in barras:
    alto = barra.get_height()
    ax.annotate(f'{alto} celdas',
                xy=(barra.get_x() + barra.get_width() / 2, alto),
                xytext=(0, 3),  # Desplazamiento de 3 puntos hacia arriba
                textcoords="offset points",
                ha='center', va='bottom', fontsize=10, fontweight='bold')

# Configuración de etiquetas y leyendas de los ejes
ax.set_title("Distribución de Activación en la Capa Asociativa ($A_{II}$)", fontsize=12, fontweight='bold', pad=15)
ax.set_xlabel("Estado de las Neuronas Asociativas", fontsize=11, labelpad=10)
ax.set_ylabel("Cantidad Absoluta de Células ($N_A$)", fontsize=11, labelpad=10)
ax.set_ylim(0, N_A * 1.1)  # Deja un margen arriba para que no se corten las etiquetas de texto
ax.grid(axis='y', linestyle='--', alpha=0.7)  # Rejilla tenue de fondo para guiar la vista

# Mostrar en Streamlit ocupando el ancho completo de la diapositiva
st.pyplot(fig)

st.subheader("2. Fase Postdominante: Conclusión del Aprendizaje")
st.info(f"Con un P_a del {P_a_real:.2%}, las neuronas que lograron activarse transmiten sus 'Valores (V)' hacia la Unidad de Respuesta ($R$). "
        f"Por inhibición lateral (Fase Postdominante), la respuesta ganadora se auto-refuerza mediante la regla competitiva Gamma, consolidando la generalización.")