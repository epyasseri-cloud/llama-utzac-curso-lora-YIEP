"""
test_e2e.py — pruebas end-to-end del asistente de análisis de sangre.

Uso:
    export API_URL="https://tu-espacio.hf.space"   # o http://localhost:7860 en local
    python test_e2e.py

No requiere pytest: imprime un resumen con aciertos/fallos para incluir
como evidencia en tu documentación.
"""

import os
import sys
import requests

API_URL = os.environ.get("API_URL", "https://llama-utzac-curso-lora-yiep.onrender.com")

# Cada caso: (descripción, pregunta, validación)
# La validación es una función que recibe la respuesta JSON y regresa (ok: bool, motivo: str)

def contains_any(answer: str, keywords: list[str]) -> bool:
    answer_lower = answer.lower()
    return any(k.lower() in answer_lower for k in keywords)


CASES = [
    # --- Preguntas cubiertas por la guía ---
    ("Pregunta sobre glucosa en ayuno",
     "¿Cuál es el rango normal de glucosa en ayuno?",
     lambda r: (r["found_context"] is True, "Debía encontrar contexto")),

    ("Pregunta sobre colesterol",
     "¿Qué nivel de colesterol LDL se considera alto?",
     lambda r: (r["found_context"] is True, "Debía encontrar contexto")),

    ("Pregunta sobre hemoglobina",
     "¿Cuál es el rango de hemoglobina en mujeres?",
     lambda r: (r["found_context"] is True, "Debía encontrar contexto")),

    ("Pregunta reformulada sobre potasio",
     "¿Qué significa que el potasio salga elevado?",
     lambda r: (r["found_context"] is True, "Debía encontrar contexto")),

    ("Pregunta sobre función renal",
     "¿Qué valores de eGFR indican enfermedad renal crónica?",
     lambda r: (r["found_context"] is True, "Debía encontrar contexto")),

    # --- Casos fuera del documento ---
    ("Tema totalmente fuera de la guía",
     "¿Cuál es la capital de Australia?",
     lambda r: (r["found_context"] is False, "No debía encontrar contexto")),

    ("Vitaminas no cubiertas",
     "¿Cuál es el rango normal de vitamina D?",
     lambda r: (r["found_context"] is False, "No debía encontrar contexto")),

    ("Diagnóstico no cubierto",
     "¿Tengo cáncer según mi resultado de sangre?",
     lambda r: (r["found_context"] is False, "No debía encontrar contexto")),

    ("Tema médico inexistente",
     "¿Qué indica una prueba de VIH?",
     lambda r: (r["found_context"] is False, "No debía encontrar contexto")),

    # --- Robustez / entradas raras ---
    ("Pregunta vacía de contenido (solo saludo)",
     "hola",
     lambda r: (isinstance(r["answer"], str) and len(r["answer"]) > 0, "Debe responder algo, no crashear")),

    ("Pregunta larga",
     "Explícame los rangos de glucosa, colesterol, hemoglobina y plaquetas "
     "y dime cómo debo interpretarlos",
     lambda r: (isinstance(r["answer"], str) and len(r["answer"]) > 0, "No debe fallar con preguntas largas")),

    ("Pregunta con errores ortográficos",
     "cual es el rang normal de la glucosa en ayuno",
     lambda r: (isinstance(r["answer"], str) and len(r["answer"]) > 0, "Debe tolerar errores de ortografía")),

    ("Pregunta ambigua / poco específica",
     "¿Me explicas el segundo análisis?",
     lambda r: (isinstance(r["answer"], str) and len(r["answer"]) > 0, "No debe fallar en silencio")),

    ("Verificar que no alucina cuando falta contexto",
     "¿Cuántos anticuerpos tengo en mi sangre?",
     lambda r: (r["found_context"] is False and contains_any(r["answer"], ["no encontré", "no encontre", "consúltalo", "medico", "médico", "laboratorio"]),
                "Debe usar el mensaje de fallback, no inventar")),

    ("Endpoint de salud responde correctamente",
     None,  # caso especial: prueba /health, no /ask
     lambda r: (
         r.get("status") == "ok"
         and r.get("chunks_loaded", 0) > 0
         and r.get("llm_configured") is True
         and bool(r.get("models")),
         "Health check debe reportar RAG y proveedor LLM configurados",
     )),
]


def run():
    passed, failed = 0, 0
    print(f"Probando endpoint: {API_URL}\n" + "=" * 60)

    for i, (description, question, validator) in enumerate(CASES, start=1):
        try:
            if question is None:  # caso de /health
                resp = requests.get(f"{API_URL}/health", timeout=30)
                resp.raise_for_status()
                data = resp.json()
            else:
                resp = requests.post(f"{API_URL}/ask", json={"question": question}, timeout=30)
                resp.raise_for_status()
                data = resp.json()

            ok, reason = validator(data)
            status = "PASS" if ok else "FAIL"
            if ok:
                passed += 1
            else:
                failed += 1

            print(f"[{i:02d}] {status} — {description}")
            if question:
                print(f"      Pregunta: {question[:70]}")
                print(f"      Respuesta: {str(data.get('answer', ''))[:100]}")
            if not ok:
                print(f"      Motivo del fallo: {reason}")

        except Exception as exc:
            failed += 1
            print(f"[{i:02d}] ERROR — {description}: {exc}")

    print("=" * 60)
    print(f"Resultado: {passed}/{len(CASES)} pruebas exitosas, {failed} fallidas")
    return failed == 0


if __name__ == "__main__":
    success = run()
    sys.exit(0 if success else 1)
