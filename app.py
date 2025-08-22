# --- LIBRERÍAS ---
# Para instalar las librerías necesarias, ejecuta los siguientes comandos en tu terminal:
# pip install pandasai
# pip install pandasai[litellm]  (o pip install litellm si ya tienes pandasai)
# pip install pandas
# pip install streamlit
# pip install Pillow
# pip install agents

# https://github.com/sinaptik-ai/pandas-ai
import pandasai as pai # Importa la biblioteca PandasAI, que permite interactuar con DataFrames de pandas usando lenguaje natural.
from pandasai_openai import OpenAI
import pandas as pd # Importa la biblioteca pandas, fundamental para la manipulación y análisis de datos en Python, especialmente con estructuras como DataFrames.
import streamlit as st # Importa la biblioteca Streamlit, utilizada para crear aplicaciones web interactivas de forma rápida y sencilla, ideal para visualización de datos y dashboards.
import io # Importa el módulo io, que proporciona herramientas para trabajar con flujos de E/S (entrada/salida), como flujos de bytes en memoria.
from PIL import Image # Importa la clase Image de la biblioteca Pillow (PIL Fork), que permite abrir, manipular y guardar diversos formatos de archivos de imagen.
import os # Importa el módulo os, que proporciona una forma de usar funcionalidades dependientes del sistema operativo, como interactuar con el sistema de archivos (crear, eliminar archivos/directorios).
import asyncio
from typing import Any
from agents import Agent, function_tool, RunContextWrapper

# --- CONFIGURACIÓN DEL MODELO DE LENGUAJE GRANDE (LLM) ---
# Configura el modelo de lenguaje grande (LLM) que PandasAI utilizará.
# LiteLLM permite conectar con varios proveedores de LLM.
llm = OpenAI(BaseModel='gpt-4.1',api_token=os.getenv("OPENAI_API_KEY"))

# --- CONFIGURACIÓN DE PANDASAI ---
# Establece configuraciones globales para PandasAI.
pai.config.set({
    "llm": llm, # Asigna el LLM configurado previamente para que PandasAI lo utilice.
    'history_size': 10, # Define cuántas interacciones previas (preguntas y respuestas) se recordarán en la conversación para mantener el contexto.
    'system_prompt': "You are a helpful assistant that answers questions about data always in the same language as the question. If the question is in Spanish, you answer in Spanish. If the question is in English, you answer in English.",
    # 'system_prompt': Define un mensaje de sistema que guía el comportamiento general del LLM. Aquí se le instruye para responder en el mismo idioma de la pregunta.
})

# --- CONFIGURACIÓN DE LA PÁGINA DE STREAMLIT ---
# Configura la página de la aplicación Streamlit (título en la pestaña del navegador, ícono, y layout).
st.set_page_config(
    page_title="Streamlit PandasAI Agent", # Título que aparece en la pestaña del navegador.
    page_icon=":bar_chart:", # Ícono que aparece en la pestaña del navegador (emoji de gráfico de barras).
    layout="wide", # Define el layout de la página como "ancho" para usar más espacio horizontal.
)

# --- TÍTULO DE LA APLICACIÓN ---
# Establece el título principal que se mostrará en la aplicación Streamlit.
st.title(":material/robot: Streamlit PandasAI Agent") # Título principal de la aplicación con un ícono de robot.

# --- CONFIGURACIÓN DEL AGENTE PARA INFORMES ---
@function_tool
def query_database(ctx: RunContextWrapper[Any], query: str) -> str:
    """Query the database using natural language and return results.
    
    Args:
        query: Natural language query to ask the database
    """
    try:
        # Obtener el DataFrame desde el contexto de la aplicación
        if 'df' in st.session_state:
            df = st.session_state.df
            response = df.chat(query)
            
            if response.type == 'dataframe':
                return f"Data result:\n{response.value.to_string()}"
            elif response.type == "chart":
                # Guardar la ruta del gráfico en session_state para mostrarlo después
                if 'chart_paths' not in st.session_state:
                    st.session_state.chart_paths = []
                st.session_state.chart_paths.append(response.value)
                return f"Chart generated successfully. A visualization has been created for your query: {query}"
            else:
                return str(response.value)
        else:
            return "No database loaded. Please upload a file first."
    except Exception as e:
        return f"Error querying database: {str(e)}"

# Crear el agente para informes
report_agent = Agent(
    name="Report Assistant",
    instructions="""You are an expert report writer specializing in data analysis reports. 
    Your task is to generate comprehensive, well-structured reports in Markdown format.
    
    When creating reports:
    1. Use clear headers and subheaders
    2. Include data insights and analysis
    3. Add visualizations when relevant by requesting charts
    4. Structure the report logically with introduction, analysis, and conclusions
    5. Write in the same language as the user's request
    6. Be thorough but concise
    7. Use bullet points and tables when appropriate
    
    Always respond in Markdown format with proper formatting.""",
    tools=[query_database],
)

# --- CARGA DE DATOS ---
# Crea un "expander" en Streamlit, que es una sección colapsable.
# 'expanded=True' significa que estará abierto por defecto.
with st.expander("Datos cargados", expanded=True):
    # Crea un widget en Streamlit para que el usuario pueda cargar archivos.
    # 'label' es el texto que se muestra al usuario.
    # 'type' especifica los tipos de archivo permitidos (CSV y XLSX en este caso).
    uploaded_file = st.file_uploader("Escoger archivo para cargar", type=["csv", "xlsx"])

# --- PROCESAMIENTO DEL ARCHIVO CARGADO ---
# Verifica si un archivo ha sido cargado por el usuario.
if uploaded_file is not None:
    # Si el archivo cargado es un CSV:
    if uploaded_file.name.endswith('.csv'):
        # Lee el archivo CSV y lo carga en un DataFrame de pandas.
        # 'uploaded_file' es un objeto tipo archivo que pandas puede leer directamente.
        dfArchivo = pd.read_csv(uploaded_file)
    # Si el archivo cargado es un XLSX (Excel):
    elif uploaded_file.name.endswith('.xlsx'):
        # Lee el archivo XLSX y lo carga en un DataFrame de pandas.
        dfArchivo = pd.read_excel(uploaded_file)

    # Convierte el DataFrame de pandas (`dfArchivo`) en un DataFrame inteligente de PandasAI (`df`).
    # Este DataFrame de PandasAI es el que puede procesar consultas en lenguaje natural.
    df = pai.DataFrame(dfArchivo)
    
    # Guardar el DataFrame en session_state para el agente
    st.session_state.df = df
    
    # Crear tabs para Chat y Informe
    tab_chat, tab_informe = st.tabs(["Chat", "Informe"])
    
    with tab_chat:
        # Crea un campo de entrada de chat en Streamlit para que el usuario ingrese su consulta.
        par_prompt = st.chat_input("Qué deseas consultar de los datos")
    
        # Si el usuario ha ingresado un prompt (una pregunta/consulta):
        if par_prompt:
            # Muestra el mensaje del usuario en la interfaz de chat.
            with st.chat_message("human"):
                st.write(par_prompt)
            
            # Muestra un contenedor para la respuesta de la IA.
            with st.chat_message("ai"):
                # Envía el prompt del usuario al DataFrame de PandasAI para obtener una respuesta.
                # PandasAI interpretará la pregunta, generará código Python (si es necesario),
                # lo ejecutará sobre el DataFrame y devolverá el resultado.
                response = df.chat(par_prompt)
                
                # Verifica el tipo de respuesta obtenida de PandasAI.
                if response.type == 'dataframe':
                    # Si la respuesta es un DataFrame (por ejemplo, una tabla filtrada o resumida).
                    # Crea dos pestañas: "Resultado" y "Código".
                    tabResultado, tabCodigo = st.tabs(["Resultado", "Código"])
                    with tabResultado:
                        # Muestra el DataFrame resultante en la pestaña "Resultado".
                        # 'use_container_width=True' hace que la tabla ocupe todo el ancho disponible.
                        # 'hide_index=True' oculta el índice del DataFrame en la visualización.
                        st.dataframe(response.value, use_container_width=True, hide_index=True)
                    with tabCodigo:
                        # Muestra el último código Python ejecutado por PandasAI para generar la respuesta.
                        st.code(response.last_code_executed, language='python')
                
                elif response.type == "chart":
                    # Si la respuesta es un gráfico.
                    # 'response.value' contiene la ruta al archivo de imagen del gráfico generado.
                    # Abre el archivo de imagen en modo lectura binaria ("rb").
                    with open(response.value, "rb") as f:
                        # Lee los bytes de la imagen.
                        img_bytes = f.read()
                    # Crea un objeto Imagen de Pillow a partir de los bytes leídos.
                    # 'io.BytesIO' crea un flujo de bytes en memoria.
                    img = Image.open(io.BytesIO(img_bytes))
                    
                    # Crea dos pestañas: "Resultado" y "Código".
                    tabResultado, tabCodigo = st.tabs(["Resultado", "Código"])
                    with tabResultado:
                        # Muestra la imagen (gráfico) en la pestaña "Resultado".
                        st.image(img)
                    with tabCodigo:
                        # Muestra el último código Python ejecutado por PandasAI para generar el gráfico.
                        st.code(response.last_code_executed, language='python')
                    
                    # Elimina el archivo de imagen temporal generado por PandasAI después de mostrarlo
                    # para no acumular archivos en el servidor.
                    os.remove(response.value)
                
                else:
                    # Si la respuesta es de otro tipo (generalmente texto plano).
                    # Muestra el valor de la respuesta directamente.
                    # Crea dos pestañas: "Resultado" y "Código".
                    tabResultado, tabCodigo = st.tabs(["Resultado", "Código"])
                    with tabResultado:
                        st.write(response.value)
                    with tabCodigo:
                        # Muestra el último código Python ejecutado por PandasAI para generar la respuesta.
                        st.code(response.last_code_executed, language='python')
    
    with tab_informe:
        st.subheader("Generador de Informes")
        report_prompt = st.text_area(
            "Describe el informe que deseas generar:",
            placeholder="Ej: Hazme un informe sobre las facultades de la universidad, incluyendo análisis de estudiantes por facultad y gráficos"
        )
        
        if st.button("Generar Informe"):
            if report_prompt:
                # Limpiar gráficos previos
                if 'chart_paths' in st.session_state:
                    st.session_state.chart_paths = []
                    
                with st.spinner("Generando informe..."):
                    try:
                        # Ejecutar el agente de forma asíncrona
                        async def run_agent():
                            from agents import Runner
                            result = await Runner.run(report_agent, report_prompt)
                            return result.final_output
                        
                        # Crear un loop de evento si no existe
                        try:
                            loop = asyncio.get_event_loop()
                        except RuntimeError:
                            loop = asyncio.new_event_loop()
                            asyncio.set_event_loop(loop)
                        
                        # Ejecutar el agente
                        report_output = loop.run_until_complete(run_agent())
                        
                        # Mostrar el informe
                        st.markdown("### Informe Generado")
                        st.markdown(report_output)
                        
                        # Mostrar gráficos generados durante la ejecución del agente
                        if 'chart_paths' in st.session_state and st.session_state.chart_paths:
                            st.markdown("### Gráficos Generados")
                            for chart_path in st.session_state.chart_paths:
                                try:
                                    if os.path.exists(chart_path):
                                        # Usar la misma lógica que en el chat normal
                                        with open(chart_path, "rb") as f:
                                            img_bytes = f.read()
                                        img = Image.open(io.BytesIO(img_bytes))
                                        st.image(img)
                                        os.remove(chart_path)  # Limpiar archivo temporal
                                except Exception as e:
                                    st.error(f"Error mostrando gráfico: {str(e)}")
                            
                            # Limpiar la lista después de mostrar
                            st.session_state.chart_paths = []
                        
                    except Exception as e:
                        st.error(f"Error generando informe: {str(e)}")
            else:
                st.warning("Por favor, describe el informe que deseas generar.")
                