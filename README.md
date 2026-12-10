# Guía informativa de análisis de sangre — Llama + RAG

Este proyecto es un asistente informativo que responde preguntas sobre
glucosa, lípidos, biometría hemática, función renal, función hepática y
electrolitos usando exclusivamente los documentos cargados en `data/`.

El sistema usa FastAPI, búsqueda TF-IDF con scikit-learn y un modelo Llama
mediante una API compatible con OpenAI. El proveedor es configurable; por
defecto usa OpenRouter y también admite el router de Hugging Face.

## Notebook de fine-tuning

`colab_finetune_lora.ipynb` es un ejercicio independiente para ajustar con LoRA
un asistente del curso UTZAC. No forma parte de la API de análisis de sangre;
esta usa RAG y un proveedor LLM externo.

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
├── test_app.py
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

2. En PowerShell configura una clave del proveedor de inferencia. OpenRouter
   se usa por defecto:

```powershell
$env:LLM_API_KEY="tu_clave_del_proveedor"
```

Para usar Hugging Face Router en lugar de OpenRouter:

```powershell
$env:LLM_API_KEY="tu_token_hugging_face"
$env:LLM_BASE_URL="https://router.huggingface.co/v1"
$env:LLM_MODEL="meta-llama/Llama-3.2-1B-Instruct"
```

3. Inicia el servicio:

```bash
uvicorn app:app --reload --port 7860
```

Abre `http://localhost:7860/docs` para probar el endpoint.

## Variables de entorno

- `LLM_API_KEY`: clave del proveedor; también acepta `OPENROUTER_API_KEY`.
- `LLM_BASE_URL`: endpoint compatible con OpenAI; por defecto usa OpenRouter.
- `LLM_MODEL`: uno o más modelos separados por comas. Si un modelo falla,
  se prueba el siguiente. `LLAMA_MODEL` sigue aceptándose como alias anterior.
- `LLM_TIMEOUT`: tiempo máximo en segundos para cada llamada (30 por defecto).
- `HF_TOKEN`: compatibilidad con el despliegue anterior; si no se define
  `LLM_BASE_URL` ni otra clave, se usa automáticamente Hugging Face Router.
- `META_TOKEN`: token de acceso de WhatsApp Cloud API.
- `META_PHONE_ID`: Phone Number ID asociado al número de WhatsApp.
- `META_VERIFY_TOKEN`: valor secreto elegido para verificar el webhook.
- `META_APP_SECRET`: App Secret de Meta; es obligatorio para habilitar el
  webhook POST y validar la firma SHA-256.
- `META_API_URL`: base de Graph API; usa `https://graph.facebook.com/v23.0`
  por defecto.
- `DATA_DIR`: directorio de documentos; usa `data` por defecto.
- `API_URL`: URL usada por `test_e2e.py`; usa `http://localhost:7860` por defecto.

Si `/health` informa `llm_configured: false`, las preguntas sin información
en la guía aún reciben la respuesta de fallback, pero las que requieren
generación devolverán `503` hasta configurar la clave.

## Conectar WhatsApp Cloud API de Meta

El webhook `/meta-whatsapp` usa el mismo RAG y el mismo prompt clínico de
`/ask`; no incorpora los datos de clínica de ejemplo. Acepta mensajes de
texto, ignora actualizaciones de estado y responde a otros tipos de mensaje
con una indicación para enviar texto. Las respuestas se envían mediante
Graph API en segundo plano.

1. En Meta for Developers, configura WhatsApp y copia el **Phone Number ID**,
   el **Access Token** y el **App Secret**.
2. Agrega `META_TOKEN`, `META_PHONE_ID`, `META_VERIFY_TOKEN` y `META_APP_SECRET`
   en las variables de entorno de Render.
3. En la configuración del webhook, usa
   `https://tu-servicio.onrender.com/meta-whatsapp` como Callback URL y el
   mismo valor de `META_VERIFY_TOKEN` como Verify Token. Confirma la
   verificación y suscríbete al campo `messages`.
4. Comprueba `/health`: `meta_configured` debe ser `true` y
   `meta_signature_validation` debe ser `true`.

No publiques los tokens en el repositorio. El POST se rechaza si falta
`META_APP_SECRET` o si la firma de Meta no coincide.

## Despliegue

Al desplegar con Render u otra plataforma Docker:

1. Sube el proyecto a un repositorio.
2. Selecciona el `Dockerfile`.
3. Agrega `LLM_API_KEY` en Environment Variables.
4. Opcionalmente agrega `LLM_BASE_URL` y `LLM_MODEL` para seleccionar otro proveedor o modelo.
5. Publica el servicio.

## Ejecutar las pruebas

Las pruebas unitarias no llaman a proveedores externos:

```bash
python -m unittest -v test_app
```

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
que el sistema no invente información. Las preguntas con contexto y la
validación del proveedor requieren que `LLM_API_KEY` esté configurada en el
entorno donde corre el servicio.

## Agregar o cambiar la referencia

Coloca archivos `.txt` o `.md` dentro de `data/`. El sistema carga
automáticamente todos los documentos al iniciar y los divide en fragmentos
para búsquedas TF-IDF.
