# Guía informativa de análisis de sangre — Llama + RAG

Este proyecto es un asistente informativo que responde preguntas sobre
glucosa, lípidos, biometría hemática, función renal, función hepática y
electrolitos usando exclusivamente los documentos cargados en `data/`.

El sistema usa FastAPI, búsqueda TF-IDF con scikit-learn y Llama mediante
Hugging Face Inference.

## Notebook de fine-tuning

`colab_finetune_lora.ipynb` es un ejercicio independiente para ajustar con LoRA
un asistente del curso UTZAC. No forma parte de la API de análisis de sangre;
esta usa RAG y Hugging Face Inference.

## Aviso importante

Este asistente no realiza diagnósticos ni sustituye la atención médica.
Los rangos pueden variar por laboratorio, edad, sexo, embarazo y método de
medición. Debe usarse siempre el rango impreso en el reporte y los resultados
deben interpretarse con un profesional de salud.

## Cómo está organizado

```text
guia-sangre-rag/
├── app.py
├── rag_utils.py
├── test_e2e.py
├── requirements.txt
├── Dockerfile
└── data/
    └── guia_examenes_sangre.txt
```

## Ejecutarlo en local

1. Instala las dependencias:

```bash
pip install -r requirements.txt
```

2. En PowerShell configura el token de Hugging Face:

```powershell
$env:HF_TOKEN="tu_token_hugging_face"
```

Opcionalmente, puedes fijar un modelo:

```powershell
$env:LLAMA_MODEL="meta-llama/Llama-3.2-1B-Instruct"
```

3. Inicia el servicio:

```bash
uvicorn app:app --reload --port 7860
```

Abre `http://localhost:7860/docs` para probar el endpoint.

## Variables de entorno

- `HF_TOKEN`: token de Hugging Face; es obligatorio para generar respuestas.
- `LLAMA_MODEL`: modelo específico opcional.
- `DATA_DIR`: directorio de documentos; usa `data` por defecto.
- `API_URL`: URL usada por `test_e2e.py`; usa `http://localhost:7860` por defecto.

## Despliegue

Al desplegar con Render u otra plataforma Docker:

1. Sube el proyecto a un repositorio.
2. Selecciona el `Dockerfile`.
3. Agrega `HF_TOKEN` en Environment Variables.
4. Opcionalmente agrega `LLAMA_MODEL`.
5. Publica el servicio.

## Ejecutar las pruebas

Con el servicio local:

```bash
python test_e2e.py
```

O contra una URL desplegada:

```powershell
$env:API_URL="https://tu-servicio.onrender.com"
python test_e2e.py
```

Las pruebas cubren glucosa, lípidos, hemoglobina, potasio y función renal,
además de temas fuera de la guía, errores ortográficos y verificaciones de
que el sistema no invente información.

## Agregar o cambiar la referencia

Coloca archivos `.txt` o `.md` dentro de `data/`. El sistema carga
automáticamente todos los documentos al iniciar y los divide en fragmentos
para búsquedas TF-IDF.
