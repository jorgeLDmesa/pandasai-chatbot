import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
import pandasai as pai
from pandasai_openai import OpenAI

load_dotenv()

app = FastAPI(title="PandasAI Chatbot API", version="1.0.0")

llm = OpenAI(BaseModel='gpt-4.1',api_token=os.getenv("OPENAI_API_KEY"))
pai.config.set({"llm": llm})

class ChatQuery(BaseModel):
    query: str

@app.post("/chat")
async def chat_with_data(request: ChatQuery):
    try:
        # Load CSV file
        file = pai.read_csv("/Users/jorgedavidmesa/Downloads/registro_horas_calculado.csv")
        
        # Print column names for debugging
        print("Columnas disponibles:", file.columns.tolist())
        
        # Create semantic layer
        df = pai.create(
            path="data/horas",
            df=file,
            description="Registro de horas trabajadores"
            #columns=Columnas disponibles: {'Año liquidación', 'Año de creación', 'Código QUIPU', 'TIPO', 'Nombre del Proyecto', 'Nombre Director de proyecto', 'Documento del Director', 'Género', 'Departamento', 'Docente Director H/S ', 'Modalidad y submodalidad extensión', 'Tipo de modalidad y submodalidad', ' Convocatoria', 'Código Hermes', 'Código Aval', 'Grupo de investigacIón', 'Gestor', 'Estado Proyecto Hermes', 'Tipo de inicio proyecto', 'Fecha inicio proyecto', 'Duración en meses proyecto', 'Duración en meses Otro sí', 'Fecha Fin proyecto', 'Estado Proyecto contractual', 'Estado Liquidación', 'Fecha inicio - QUIPU', 'Fecha finalización - QUIPU', 'Coordinador de Seguimiento VIE', 'Acta CIE ', 'Acta CF ', 'Oficio Remisores ', 'Resolución de Creación', 'Fecha de resolución ', 'Consecutivo Conv/Cont', 'Convenio/Contrato', 'Tipo (Contrato - convenio)', 'Tipo de convenio (internacional- nacional) ', 'Objeto/objetivo', 'Objeto contrato', 'Palabras claves', 'Productos Comprometidos', 'MUNICIPIO / CIUDAD ', 'DEPARTAMENTO / PAIS', 'MARCA DE CONOCIMIENTO', 'RUP', 'TRL', 'Fecha Legalización contrato', 'Tipo de Financiación', 'Rol de la U', 'Adicion valor', 'Valor total del Convenio/Contrato o proyecto', 'Valor Efectivo a ejecutar UN ', 'Valor especie UN', 'Contrapartida horas docente UN', 'Contrapartida efectivo UN', 'Valor especie entidades participantes', ' Valor Efectivo entidades participantes', ' Valor Efectivo a ejecutar otras entidades', ' Seguimiento y evaluación', 'Valor  desembolso #1', 'Fecha del Primer desembolso', 'Valor  desembolso #2', 'Fecha del Segundo desembolso', 'Valor desembolso #3', 'Fecha del tercer desembolso', 'Valor desembolso #4', 'Fecha del Cuarto desembolso', 'Valor desembolso #5', 'Fecha del Quinto desembolso', 'Valor desembolso #6', 'Fecha del Quinto desembolso.1', '0', 'Fecha del Quinto desembolso.2', 'Valor desembolso #8', 'Fecha del Quinto desembolso.3', 'Valor desembolso #9', 'Fecha del Quinto desembolso.4', 'Entidad  Financiadora', 'NIT', 'Responsable/Supervisor', 'Cargo', 'Correo', 'Teléfono', 'Entidad  2', 'Entidad  3', 'Entidad  4', 'No. Total de docentes', 'No de estudiantes de Pregrado', 'No de estudiantes de Posgrado', 'Conteo Prórrogas', 'Tipo de modificación 1', 'Acta CIE 1', 'Acta CF 1', 'Oficio Remisores 1', 'Resolución de modificación 1', 'Justificación 1', 'Tipo de modificación 2', 'Acta CIE 2', 'Acta CF 2', 'Oficio Remisores 2', 'Resolución de modificación 2', 'Justificación 2', 'Tipo de modificación 3', 'Acta CIE 3', 'Acta CF 3', 'Oficio Remisores 3', 'Resolución de modificación 3', 'Justificación 3', 'Tipo de modificación 4', 'Acta CIE 4', 'Acta CF 4', 'Oficio Remisores 4', 'Resolución de modificación 4', 'Justificación 4', 'Tipo de modificación 5', 'Acta CIE 5', 'Acta CF 5', 'Oficio Remisores 5', 'Resolución de modificación 5', 'Justificación 5', 'Tipo de modificación 6', 'Acta CIE 6', 'Acta CF 6', 'Oficio Remisores 6', 'Resolución de modificación 6', 'Justificación 6', 'Tipo de modificación 7', 'Acta CIE 7', 'Acta CF 7', 'Oficio Remisores 7', 'Resolución de modificación 7', 'Justificación 7', 'Tipo de modificación 8', 'Acta CIE 8', 'Acta CF 8', 'Oficio Remisores 8', 'Resolución de modificación 8', 'Justificación 8', 'Tipo de modificación 9', 'Acta CIE 9', 'Acta CF 9', 'Oficio Remisores 9', 'Resolución de modificación 9', 'Justificación 9', 'Solicitud de Liquidación', 'Acta CIE Liquidación', 'Acta CF Liquidación', 'Oficio Remisores Liquidación', 'Resolución de Liquidación', 'Fecha de resolución de liquidación', 'Resolución de Restitución', 'Valor Ejecutado real', ' Transferencias Facultad ', ' Educación Formal ', ' Excedentes por actividades generadoras de recursos - Facultad ', 'Transferencia Fondo Común', 'Transferencia Decanatura', 'Aporte Posgrados', 'Transferencia Vicedecanatura Académica', 'Transferencia Vicedecanatura de inv y ext', 'Transferencia Dirección de Bienestar Universitario', 'Transferencia UAB (Departamentos)', ' Transferencia Nivel Nación/Sede ', 'Transferencia Área Curricular', 'Oficio o acta de recibo a satisfacción, liquidación o finalización - Entidad', 'Fecha acta de recibo a satisfacción, liquidación o finalización', 'Productos Entregados en Fisico', 'Productos Confidenciales', 'OTROS DOCUMENTOS DE ARCHIVO', 'OBSERVACIONES AL PROYECTO', 'UBICACIÓN VIRTUAL', 'Tipo de proyecto Archivo', 'CAJA', 'CARPETA', 'FOLIOS', 'CLASIFICACIÓN UNSPSC', 'CLASIFICACIÓN UNSPSC2', 'CLASIFICACIÓN UNSPSC3', 'CLASIFICACIÓN UNSPSC4', 'CLASIFICACIÓN UNSPSC5', 'CLASIFICACIÓN UNSPSC6', 'INGRESOS', 'Unnamed: 182', 'Unnamed: 183', 'Unnamed: 184'}
        )
        
        response = df.chat(request.query)
        
        return {
            "query": request.query,
            "response": response,
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")

@app.get("/")
async def root():
    return {"message": "PandasAI Chatbot API is running"}

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)