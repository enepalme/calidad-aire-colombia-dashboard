import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Dashboard Calidad del Aire - Colombia",
    layout="wide"
)

st.title("Monitoreo de Calidad del Aire en Colombia: Exploración Interactiva")
st.caption("Basado en el Análisis Exploratorio de Datos (EDA - Tarea 3) | Dataset: Calidad del Aire (Promedio Anual)")

@st.cache_data
def cargar_datos():
    df = pd.read_csv("calidad_aire.csv")
    df["Promedio"] = pd.to_numeric(df["Promedio"], errors="coerce")
    df = df.dropna(subset=["Promedio", "Nombre del Departamento"])
    df["Nombre del Departamento"] = (
        df["Nombre del Departamento"]
        .astype(str)
        .str.strip()
        .str.normalize("NFKD")
        .str.encode("ascii", errors="ignore")
        .str.decode("utf-8")
        .str.upper()
    )
    if "Categoria_Promedio" not in df.columns:
        df["Categoria_Promedio"] = pd.qcut(
            df["Promedio"],
            q=3,
            labels=["Baja", "Media", "Alta"],
            duplicates="drop",
        )
    return df

df = cargar_datos()

with st.sidebar:
    st.header("Filtros interactivos")
    departamentos = sorted(df["Nombre del Departamento"].astype(str).unique())
    depto_sel = st.multiselect(
        "Selecciona uno o más departamentos:",
        options=departamentos,
        default=departamentos[:5] if len(departamentos) >= 5 else departamentos
    )

    min_val = float(df["Promedio"].min())
    max_val = float(df["Promedio"].max())
    rango_prom = st.slider(
        "Rango de valor promedio:",
        min_value=min_val,
        max_value=max_val,
        value=(min_val, max_val)
    )

df_filtrado = df[
    (df["Promedio"] >= rango_prom[0]) &
    (df["Promedio"] <= rango_prom[1])
]
if depto_sel:
    df_filtrado = df_filtrado[df_filtrado["Nombre del Departamento"].isin(depto_sel)]

st.header("1. Exploración de datos")
c1, c2, c3 = st.columns(3)
c1.metric("Registros filtrados", f"{len(df_filtrado):,}")
c2.metric("Media (Promedio)", f"{df_filtrado['Promedio'].mean():.2f}" if len(df_filtrado) > 0 else "N/A")
c3.metric("Desviación estándar", f"{df_filtrado['Promedio'].std():.2f}" if len(df_filtrado) > 0 else "N/A")

cols_mostrar = [c for c in ["Nombre del Departamento", "Estación", "Variable", "Año", "Promedio", "Categoria_Promedio"] if c in df_filtrado.columns]
st.dataframe(df_filtrado[cols_mostrar].head(200), use_container_width=True)

st.header("2. Visualizaciones interactivas")
if len(df_filtrado) == 0:
    st.warning("No hay registros con los filtros seleccionados. Ajusta los controles en el panel lateral.")
else:
    col_g1, col_g2 = st.columns(2)

    with col_g1:
        fig1, ax1 = plt.subplots(figsize=(7, 4))
        top_deptos = df_filtrado["Nombre del Departamento"].value_counts().head(10)
        sns.barplot(x=top_deptos.index, y=top_deptos.values, hue=top_deptos.index, legend=False, palette="viridis", ax=ax1)
        ax1.set_title("Frecuencia de registros por departamento")
        ax1.set_xlabel("Departamento")
        ax1.set_ylabel("Cantidad de registros")
        ax1.tick_params(axis="x", rotation=45)
        plt.tight_layout()
        st.pyplot(fig1)

    with col_g2:
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        sns.boxplot(y=df_filtrado["Promedio"], color="skyblue", ax=ax2)
        ax2.set_title("Distribución y valores extremos del promedio")
        ax2.set_ylabel("Promedio")
        plt.tight_layout()
        st.pyplot(fig2)

    col_g3, col_g4 = st.columns(2)

    with col_g3:
        fig3, ax3 = plt.subplots(figsize=(7, 4))
        orden_cat = [c for c in ["Baja", "Media", "Alta"] if c in df_filtrado["Categoria_Promedio"].unique()]
        sns.violinplot(data=df_filtrado, x="Categoria_Promedio", y="Promedio", order=orden_cat, hue="Categoria_Promedio", legend=False, palette="muted", ax=ax3)
        ax3.set_title("Distribución del promedio por nivel de categoría")
        ax3.set_xlabel("Categoría del promedio")
        ax3.set_ylabel("Promedio")
        plt.tight_layout()
        st.pyplot(fig3)

    with col_g4:
        fig4, ax4 = plt.subplots(figsize=(7, 4))
        if "Latitud" in df_filtrado.columns:
            sns.scatterplot(data=df_filtrado, x="Latitud", y="Promedio", hue="Categoria_Promedio", alpha=0.7, ax=ax4)
            ax4.set_title("Relación entre latitud y promedio por categoría")
            ax4.set_xlabel("Latitud")
            ax4.set_ylabel("Promedio")
        plt.tight_layout()
        st.pyplot(fig4)

st.header("3. Validación estadística")
st.write(
    "En la revisión de relaciones numéricas del análisis exploratorio se observó una asociación positiva alta "
    "entre el **Promedio** y la **Mediana** (correlación cercana a 0.98), así como entre los **Días de excedencias** "
    "y las **Excedencias límite actual** (correlación cercana a 0.85). En lenguaje sencillo, esto significa que cuando "
    "aumentan los días con registros por encima del límite, también crece el volumen total de excedencias, y que los "
    "valores centrales se mueven de forma consistente; sin embargo, una correlación alta no demuestra por sí sola "
    "que una variable cause a la otra."
)

st.header("4. Hallazgos y recomendaciones para toma de decisiones")
st.markdown("""
**¿Qué analicé?**  
Revisé los registros historicos de la calidad del aire en Colombia para conocer como se encuentran distribuida las mediciones entre los departamnentos, cuales son los valores que aparecen en mayor frecuencia y en que lugares se presentan mediciones muy altas o fuera de lo habitual.

**¿Qué encontré?**  
Encontré que los registros no estan distribuidos por igual en todos los departamentos. Algunos cuentan con una cantidad mayor de mediciones, mientras que otro cuentan con pocos datos. Tambien observe que la mayoria de los valores se mantienen bajos o moderados, aunque hay algunas mediciones bastantes altas que hacen que el promedio general aumente y que los datos presenten diferencia importantes..

**¿Qué significa?**  
Esto quiere decir que no es suficiente con revisar solamente el promedio general de la calidad del aire, porque se pueden pasar por alto situaciones que ocurren en determinados lugares. por ejemplo, algunos puntos pueden presentar valores elevados, mientras que en otros no hay suficientes mediciones para conocer bien su situacion.

**¿Qué se recomendaría?**  
Considero que se deberia presentar mayor atencion a los departamentos y estaciones en donde se encontraron valores mas altos, ademas de revisar si estos aumentos se presentan con frecuencia. Tambien seria importante mejorar el monitoreo en los lugares donde existen pocos registros, para tener informacion mas completa y tomar mejores decisiones.
""")

n1, n2 = st.columns(2)
with n1:
    f_n1, a_n1 = plt.subplots(figsize=(6.5, 4))
    top_n = df_filtrado["Nombre del Departamento"].value_counts().head(8)
    sns.barplot(x=top_n.values, y=top_n.index, hue=top_n.index, legend=False, palette="Blues_r", ax=a_n1)
    a_n1.set_title("Departamentos con mayor cantidad de mediciones")
    a_n1.set_xlabel("Número de mediciones")
    a_n1.set_ylabel("Departamento")
    plt.tight_layout()
    st.pyplot(f_n1)

with n2:
    f_n2, a_n2 = plt.subplots(figsize=(6.5, 4))
    sns.histplot(df_filtrado["Promedio"], bins=25, color="teal", ax=a_n2)
    a_n2.set_title("Concentración habitual de los valores medidos")
    a_n2.set_xlabel("Valor medido (Promedio)")
    a_n2.set_ylabel("Cantidad de casos")
    plt.tight_layout()
    st.pyplot(f_n2)
