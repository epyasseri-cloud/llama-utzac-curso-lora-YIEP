"""
app.py — Endpoint FastAPI del asistente informativo de análisis de sangre (RAG + Llama).

Flujo de una petición:
1. Recibe una pregunta en POST /ask
2. Busca el fragmento más relevante de la guía médica (rag_utils.RAGIndex)
3. Si no hay nada relevante -> responde con un mensaje claro (no inventa)
4. Si hay contexto -> arma un prompt y llama a Llama vía Hugging Face Inference
5. Devuelve la respuesta en un formato JSON estándar

Nota de arquitectura — historial de proveedores probados en este proyecto:
- Groq: sus modelos Llama de propósito general quedaron restringidos a
  cuentas Enterprise.
- GitHub Models: fue RETIRADO POR COMPLETO el 30 de julio de 2026.
- Cerebras Cloud: retiró los modelos Llama de su catálogo (solo GPT-OSS/Qwen).
- OpenRouter: capa gratuita vigente, pero su registro tuvo fallos técnicos
  persistentes al intentar crear la cuenta.
- SambaNova Cloud: sí tiene Llama 3.3 70B, pero pide método de pago
  registrado incluso para la capa gratuita.
- Hugging Face Inference (actual): no requiere tarjeta. El plan gratis da
  muy pocos créditos, así que se usan los modelos Llama más pequeños
  (1B/3B) para que alcancen para las pruebas de esta práctica.
"""

import os
import time
import logging
import hmac
import hashlib
import json
import urllib.error
import urllib.request
from urllib.parse import quote
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from openai import OpenAI
from pydantic import BaseModel, Field

from rag_utils import RAGIndex

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("blood-analysis-assistant")

DATA_DIR = os.environ.get("DATA_DIR", "data")
HF_TOKEN = os.environ.get("HF_TOKEN")
LLM_API_KEY = (
    os.environ.get("LLM_API_KEY")
    or os.environ.get("OPENROUTER_API_KEY")
    or HF_TOKEN
)
if os.environ.get("LLM_BASE_URL"):
    LLM_BASE_URL = os.environ["LLM_BASE_URL"]
elif HF_TOKEN and not (os.environ.get("LLM_API_KEY") or os.environ.get("OPENROUTER_API_KEY")):
    LLM_BASE_URL = "https://router.huggingface.co/v1"
else:
    LLM_BASE_URL = "https://openrouter.ai/api/v1"

if "router.huggingface.co" in LLM_BASE_URL:
    DEFAULT_MODELS = "meta-llama/Llama-3.2-1B-Instruct,meta-llama/Llama-3.2-3B-Instruct"
else:
    DEFAULT_MODELS = "meta-llama/llama-3.3-70b-instruct:free,meta-llama/llama-3.2-3b-instruct:free"
LLM_MODELS = [
    model.strip()
    for model in os.environ.get("LLM_MODEL", os.environ.get("LLAMA_MODEL", DEFAULT_MODELS)).split(",")
    if model.strip()
]
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "30"))
META_TOKEN = os.environ.get("META_TOKEN")
META_PHONE_ID = os.environ.get("META_PHONE_ID")
META_VERIFY_TOKEN = os.environ.get("META_VERIFY_TOKEN")
META_APP_SECRET = os.environ.get("META_APP_SECRET")
META_API_URL = os.environ.get("META_API_URL", "https://graph.facebook.com/v23.0")
META_MAX_WEBHOOK_BYTES = 1_000_000
META_SEEN_MESSAGE_IDS: set[str] = set()

SYSTEM_PROMPT = (
    "Eres un asistente informativo de análisis de sangre. Responde SOLO con base "
    "en el CONTEXTO proporcionado. "
    "Si el contexto no alcanza para responder con certeza, dilo explícitamente "
    "en vez de inventar información. No hagas diagnósticos ni sustituyas una "
    "consulta médica. Indica que los rangos pueden variar y que debe usarse el "
    "rango impreso en el reporte. Responde en español, de forma breve y clara."
)

app = FastAPI(
    title="Guía informativa de análisis de sangre (Llama + RAG)",
    description="Explica rangos de referencia y conceptos básicos usando exclusivamente el material de referencia proporcionado.",
    version="1.0.0",
)

rag_index: RAGIndex | None = None
llm_client: OpenAI | None = None


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000, description="Pregunta sobre análisis de sangre")


class AskResponse(BaseModel):
    answer: str
    found_context: bool
    sources: list[str]
    model: str | None
    latency_seconds: float


@app.on_event("startup")
def startup():
    global rag_index, llm_client
    if not LLM_API_KEY:
        logger.warning("LLM_API_KEY no está configurada; solo responderán las preguntas sin contexto.")
    else:
        llm_client = OpenAI(
            api_key=LLM_API_KEY,
            base_url=LLM_BASE_URL,
            timeout=LLM_TIMEOUT,
            max_retries=0,
        )
        logger.info(f"LLM configurado: {LLM_BASE_URL} -> {LLM_MODELS}")
    if META_TOKEN and META_PHONE_ID and META_VERIFY_TOKEN and not META_APP_SECRET:
        logger.warning("META_APP_SECRET no está configurado; se rechazarán los POST de Meta.")
    rag_index = RAGIndex(DATA_DIR)
    logger.info(f"RAG listo con {len(rag_index.chunks)} fragmentos de '{DATA_DIR}'.")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "chunks_loaded": len(rag_index.chunks) if rag_index else 0,
        "llm_configured": llm_client is not None,
        "llm_provider": LLM_BASE_URL,
        "models": LLM_MODELS,
        "model": LLM_MODELS[0] if llm_client and LLM_MODELS else None,
        "meta_configured": bool(META_TOKEN and META_PHONE_ID and META_VERIFY_TOKEN and META_APP_SECRET),
        "meta_signature_validation": bool(META_APP_SECRET),
    }


def generate_answer(question: str, context: str) -> tuple[str, str]:
    if llm_client is None:
        raise HTTPException(status_code=503, detail="Configura LLM_API_KEY para responder preguntas con contexto.")

    user_prompt = f"CONTEXTO DE REFERENCIA:\n{context}\n\nPREGUNTA DEL USUARIO:\n{question}"
    last_error: Exception | None = None
    for model in LLM_MODELS:
        try:
            completion = llm_client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,
                max_tokens=400,
            )
            answer = (completion.choices[0].message.content or "").strip()
            if answer:
                return answer, model
            last_error = ValueError(f"El modelo '{model}' devolvió una respuesta vacía.")
        except Exception as exc:
            logger.warning("Modelo '%s' no disponible: %s: %s", model, type(exc).__name__, exc)
            last_error = exc

    if last_error is None:
        raise HTTPException(status_code=503, detail="No hay modelos configurados en LLM_MODEL.")
    raise HTTPException(
        status_code=502,
        detail=f"No se pudo generar una respuesta con los modelos configurados ({type(last_error).__name__}).",
    )


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest):
    if rag_index is None:
        raise HTTPException(status_code=503, detail="El índice RAG aún no está listo.")

    start = time.time()
    question = payload.question.strip()

    result = rag_index.search(question)

    if not result["found"]:
        # Caso borde clave del caso práctico: no fallar en silencio ni inventar.
        return AskResponse(
            answer=(
                "No encontré información suficiente sobre eso en la guía de análisis "
                "de sangre cargada. Reformula la pregunta e incluye el nombre del "
                "examen o componente. Para interpretar un resultado real, consulta al "
                "médico o al laboratorio que emitió el reporte."
            ),
            found_context=False,
            sources=[],
            model=None,
            latency_seconds=round(time.time() - start, 3),
        )

    answer, model = generate_answer(question, result["context"])

    return AskResponse(
        answer=answer,
        found_context=True,
        sources=result["sources"],
        model=model,
        latency_seconds=round(time.time() - start, 3),
    )


@app.get("/")
def root():
    return {
        "message": "Asistente informativo de análisis de sangre. Usa POST /ask con {'question': '...'}",
        "docs": "/docs",
    }


def enviar_meta(numero: str, mensaje: str) -> None:
    if not META_TOKEN or not META_PHONE_ID:
        raise RuntimeError("META_TOKEN y META_PHONE_ID deben estar configurados para enviar mensajes.")

    body = json.dumps({
        "messaging_product": "whatsapp",
        "to": numero,
        "type": "text",
        "text": {"body": mensaje[:4000]},
    }).encode("utf-8")
    request = urllib.request.Request(
        f"{META_API_URL.rstrip('/')}/{quote(META_PHONE_ID, safe='')}/messages",
        data=body,
        headers={
            "Authorization": f"Bearer {META_TOKEN}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            response.read()
    except urllib.error.HTTPError as exc:
        exc.read()
        logger.error("Meta rechazó el envío (HTTP %s).", exc.code)
    except OSError as exc:
        logger.error("No se pudo conectar con Meta: %s: %s", type(exc).__name__, exc)


def atender_meta(wa_id: str, texto: str | None) -> None:
    if texto is None:
        respuesta = (
            "Por ahora solo puedo leer mensajes de texto. Envíame una pregunta "
            "sobre análisis de sangre."
        )
    elif not texto.strip():
        respuesta = "Escribe una pregunta sobre análisis de sangre y te responderé con la información disponible."
    elif len(texto) > 1000:
        respuesta = "La pregunta es muy larga. Envíala en un máximo de 1000 caracteres."
    else:
        try:
            respuesta = ask(AskRequest(question=texto.strip())).answer
        except HTTPException as exc:
            if exc.status_code not in (502, 503):
                raise
            logger.warning("No se pudo responder el mensaje de Meta (HTTP %s).", exc.status_code)
            respuesta = (
                "No puedo generar una respuesta ahora. Inténtalo más tarde; para "
                "interpretar un resultado real, consulta al médico o al laboratorio."
            )

    enviar_meta(wa_id, respuesta)


@app.get("/meta-whatsapp")
def meta_verificar(request: Request):
    if not META_VERIFY_TOKEN:
        raise HTTPException(status_code=503, detail="META_VERIFY_TOKEN no está configurado.")

    params = request.query_params
    supplied_token = params.get("hub.verify_token", "")
    if (
        params.get("hub.mode") == "subscribe"
        and hmac.compare_digest(supplied_token.encode("utf-8"), META_VERIFY_TOKEN.encode("utf-8"))
    ):
        return PlainTextResponse(params.get("hub.challenge", ""))
    raise HTTPException(status_code=403, detail="Token de verificación inválido.")


@app.post("/meta-whatsapp")
async def meta_whatsapp(request: Request, background: BackgroundTasks):
    if not (META_TOKEN and META_PHONE_ID and META_VERIFY_TOKEN and META_APP_SECRET):
        raise HTTPException(status_code=503, detail="La integración de WhatsApp no está configurada.")

    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > META_MAX_WEBHOOK_BYTES:
            raise HTTPException(status_code=413, detail="El webhook excede el tamaño permitido.")
    body_bytes = bytes(body)

    signature = request.headers.get("X-Hub-Signature-256", "")
    expected_signature = "sha256=" + hmac.new(
        META_APP_SECRET.encode("utf-8"),
        body_bytes,
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(signature.encode("utf-8"), expected_signature.encode("utf-8")):
        raise HTTPException(status_code=403, detail="Firma inválida.")

    try:
        payload = json.loads(body_bytes)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="JSON inválido.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="JSON inválido.")
    if payload.get("object") != "whatsapp_business_account":
        return {"status": "ignored"}

    entries = payload.get("entry", [])
    if not isinstance(entries, list):
        raise HTTPException(status_code=400, detail="Estructura de webhook inválida.")

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        changes = entry.get("changes", [])
        if not isinstance(changes, list):
            continue
        for change in changes:
            if not isinstance(change, dict):
                continue
            value = change.get("value", {})
            if not isinstance(value, dict):
                continue
            metadata = value.get("metadata", {})
            if not isinstance(metadata, dict) or metadata.get("phone_number_id") != META_PHONE_ID:
                continue
            messages = value.get("messages", [])
            if not isinstance(messages, list):
                continue
            for message in messages:
                if not isinstance(message, dict):
                    continue
                message_id = message.get("id")
                wa_id = message.get("from")
                if (
                    not isinstance(message_id, str)
                    or not message_id
                    or message_id in META_SEEN_MESSAGE_IDS
                    or not isinstance(wa_id, str)
                    or not wa_id.isdigit()
                ):
                    continue
                if len(META_SEEN_MESSAGE_IDS) >= 1000:
                    META_SEEN_MESSAGE_IDS.clear()
                META_SEEN_MESSAGE_IDS.add(message_id)

                text = None
                if message.get("type") == "text":
                    text_payload = message.get("text", {})
                    if isinstance(text_payload, dict):
                        body_text = text_payload.get("body")
                        text = body_text if isinstance(body_text, str) else ""
                background.add_task(atender_meta, wa_id, text)

    return {"status": "accepted"}
