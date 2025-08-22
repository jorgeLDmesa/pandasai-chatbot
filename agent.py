#!/usr/bin/env python3
"""
Script independiente para ejecutar el agente de informes por terminal.
Permite cargar datos y generar informes usando el agente especializado.
"""

import pandasai as pai
from pandasai_openai import OpenAI
import pandas as pd
import asyncio
import os
from typing import Any
from agents import Agent, function_tool, RunContextWrapper, Runner
import io
from PIL import Image

# --- CONFIGURACIÓN DEL MODELO DE LENGUAJE GRANDE (LLM) ---
llm = OpenAI(BaseModel='gpt-4.1', api_token=os.getenv("OPENAI_API_KEY"))

# --- CONFIGURACIÓN DE PANDASAI ---
pai.config.set({
    "llm": llm,
    'history_size': 10,
    'system_prompt': "You are a helpful assistant that answers questions about data always in the same language as the question. If the question is in Spanish, you answer in Spanish. If the question is in English, you answer in English.",
})

# Variable global para almacenar el DataFrame
df_global = None
generated_charts = []

# --- CONFIGURACIÓN DEL AGENTE PARA INFORMES ---
@function_tool
def query_database(ctx: RunContextWrapper[Any], query: str) -> str:
    """Query the database using natural language and return results.
    
    Args:
        query: Natural language query to ask the database
    """
    global df_global, generated_charts
    
    print(f"🔍 Ejecutando consulta: {query}")
    
    try:
        if df_global is not None:
            print("📊 Procesando consulta con PandasAI...")
            response = df_global.chat(query)
            print(response)
            
            if response.type == 'dataframe':
                print("✅ Consulta exitosa - Resultado: DataFrame")
                result_str = response.value.to_string()
                print(f"📋 Datos obtenidos ({len(response.value)} filas)")
                return f"Data result:\n{result_str}"
            elif response.type == "chart":
                print("📈 Consulta exitosa - Resultado: Gráfico generado")
                generated_charts.append(response.value)
                print(f"🖼️  Gráfico guardado en: {response.value}")
                return f"Chart generated successfully. A visualization has been created for your query: {query}"
            else:
                print("✅ Consulta exitosa - Resultado: Texto")
                return str(response.value)
        else:
            print("❌ Error: No hay datos cargados")
            return "No database loaded. Please load a file first."
    except Exception as e:
        print(f"❌ Error en la consulta: {str(e)}")
        return f"Error querying database: {str(e)}"

# Crear el agente para informes
report_agent = Agent(
    name="Report Assistant",
    instructions="""Eres un agente cuya tarea es crear informes en formato markdown según lo solicite el usuario. El usuario te indicará sobre qué tema o consulta hacer el informe.

Tienes acceso a la herramienta query_database, que te permite:

Hacer cualquier consulta sobre la base de datos.

Generar gráficas de los datos cuando sea necesario.

Instrucciones:

Si necesitas información para el informe, utiliza query_database para preguntar lo que requieras sobre la base de datos.

Si el usuario solicita gráficas, utiliza query_database y pide explícitamente que se genere la gráfica requerida sobre el tema indicado. 

Debes de llamar a la herramienta query_database pr query es decir en la misma query no puede poner dos cosas, por ejemplo en la misma query no puede decir haz grafica y tabla si no que debe de llamar a la herramienta query_database dos veces.

Entrega el informe final en formato markdown.""",
    model="gpt-4.1",
    tools=[query_database],
)

def load_data_file(file_path: str):
    """Carga un archivo de datos (CSV o XLSX) y lo convierte en DataFrame de PandasAI"""
    global df_global
    
    print(f"📁 Cargando archivo: {file_path}")
    
    try:
        if not os.path.exists(file_path):
            print(f"❌ Error: El archivo {file_path} no existe")
            return False
            
        if file_path.endswith('.csv'):
            print("📄 Detectado archivo CSV")
            df_pandas = pd.read_csv(file_path)
        elif file_path.endswith('.xlsx'):
            print("📊 Detectado archivo Excel")
            df_pandas = pd.read_excel(file_path)
        else:
            print("❌ Error: Formato de archivo no soportado. Use CSV o XLSX")
            return False
        
        # Convertir a DataFrame de PandasAI
        df_global = pai.DataFrame(df_pandas)
        
        print(f"✅ Archivo cargado exitosamente")
        print(f"📈 Dimensiones: {df_pandas.shape[0]} filas, {df_pandas.shape[1]} columnas")
        print(f"📋 Columnas: {list(df_pandas.columns)}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error cargando archivo: {str(e)}")
        return False

def show_generated_charts():
    """Muestra información sobre los gráficos generados"""
    global generated_charts
    
    if generated_charts:
        print("\n📊 GRÁFICOS GENERADOS:")
        print("=" * 50)
        for i, chart_path in enumerate(generated_charts, 1):
            if os.path.exists(chart_path):
                print(f"{i}. Gráfico guardado en: {chart_path}")
                try:
                    # Mostrar información básica del archivo
                    file_size = os.path.getsize(chart_path)
                    print(f"   📊 Tamaño: {file_size} bytes")
                except Exception as e:
                    print(f"   ⚠️  Error obteniendo info: {e}")
            else:
                print(f"{i}. ⚠️  Archivo no encontrado: {chart_path}")
        
        # Limpiar archivos temporales
        print("\n🧹 Limpiando archivos temporales...")
        for chart_path in generated_charts:
            try:
                if os.path.exists(chart_path):
                    os.remove(chart_path)
                    print(f"🗑️  Eliminado: {chart_path}")
            except Exception as e:
                print(f"⚠️  Error eliminando {chart_path}: {e}")
        
        generated_charts.clear()
    else:
        print("\n📊 No se generaron gráficos en este informe")

async def generate_report(prompt: str):
    """Genera un informe usando el agente"""
    global generated_charts
    
    print("\n" + "="*60)
    print("🤖 INICIANDO GENERACIÓN DE INFORME")
    print("="*60)
    print(f"📝 Solicitud: {prompt}")
    print("\n🔄 Ejecutando agente...")
    
    # Limpiar gráficos previos
    generated_charts.clear()
    
    try:
        result = await Runner.run(report_agent, prompt)
        
        print("\n✅ INFORME GENERADO EXITOSAMENTE")
        print("="*60)
        print(result.final_output)
        print("="*60)
        
        # Mostrar gráficos generados
        show_generated_charts()
        
        return result.final_output
        
    except Exception as e:
        print(f"\n❌ ERROR GENERANDO INFORME: {str(e)}")
        return None

def main():
    """Función principal del script"""
    print("🤖 AGENTE DE INFORMES - INTERFAZ DE TERMINAL")
    print("="*60)
    
    # Solicitar archivo de datos
    while True:
        file_path = input("\n📁 Ingrese la ruta del archivo de datos (CSV/XLSX): ").strip()
        if file_path.lower() in ['exit', 'quit', 'salir']:
            print("👋 ¡Hasta luego!")
            return
        
        if load_data_file(file_path):
            break
        else:
            print("⚠️  Intente nuevamente o escriba 'exit' para salir")
    
    print("\n" + "="*60)
    print("📊 DATOS CARGADOS - LISTO PARA GENERAR INFORMES")
    print("="*60)
    print("💡 Consejos:")
    print("   • Sea específico en su solicitud")
    print("   • Puede pedir gráficos y análisis")
    print("   • El informe se generará en formato Markdown")
    print("   • Escriba 'exit' para salir")
    
    # Loop principal para generar informes
    while True:
        print("\n" + "-"*60)
        prompt = input("🎯 Describa el informe que desea generar: ").strip()
        
        if prompt.lower() in ['exit', 'quit', 'salir']:
            print("👋 ¡Hasta luego!")
            break
        
        if not prompt:
            print("⚠️  Por favor, describa el informe que desea generar")
            continue
        
        # Ejecutar el agente de forma asíncrona
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        
        report = loop.run_until_complete(generate_report(prompt))
        
        if report:
            # Preguntar si quiere generar otro informe
            print("\n" + "-"*60)
            continue_choice = input("¿Desea generar otro informe? (s/n): ").strip().lower()
            if continue_choice not in ['s', 'si', 'sí', 'y', 'yes']:
                print("👋 ¡Hasta luego!")
                break

if __name__ == "__main__":
    main()