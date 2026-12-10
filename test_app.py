import hashlib
import hmac
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

import app


EXPECTED_SYSTEM_PROMPT = (
    "Eres un asistente informativo de análisis de sangre. Responde SOLO con base "
    "en el CONTEXTO proporcionado. "
    "Si el contexto no alcanza para responder con certeza, dilo explícitamente "
    "en vez de inventar información. No hagas diagnósticos ni sustituyas una "
    "consulta médica. Indica que los rangos pueden variar y que debe usarse el "
    "rango impreso en el reporte. Responde en español, de forma breve y clara."
)


class BloodAssistantAppTests(unittest.TestCase):
    def setUp(self):
        self.previous_index = app.rag_index
        self.previous_client = app.llm_client
        app.rag_index = app.RAGIndex(app.DATA_DIR)

    def tearDown(self):
        app.rag_index = self.previous_index
        app.llm_client = self.previous_client

    def test_out_of_scope_question_works_without_provider_key(self):
        index = Mock()
        index.search.return_value = {"found": False, "context": "", "sources": []}
        with patch.object(app, "rag_index", index), patch.object(app, "llm_client", None):
            response = app.ask(app.AskRequest(question="¿Cuál es la capital de Australia?"))

        self.assertFalse(response.found_context)
        self.assertIsNone(response.model)
        self.assertIn("No encontré", response.answer)

    def test_context_question_without_provider_key_returns_503(self):
        with patch.object(app, "llm_client", None):
            with self.assertRaises(HTTPException) as raised:
                app.ask(app.AskRequest(question="¿Cuál es el rango normal de glucosa en ayuno?"))

        self.assertEqual(raised.exception.status_code, 503)

    def test_rag_rejects_questions_matching_only_generic_clinical_terms(self):
        unsupported_questions = [
            "¿Qué indica una prueba de VIH?",
            "¿Cuál es la capital de Australia?",
            "¿Cuál es el rango normal de vitamina D?",
            "¿Tengo cáncer según mi resultado de sangre?",
            "¿Cuántos anticuerpos tengo en mi sangre?",
            "¿Me explicas el segundo análisis?",
        ]
        supported_questions = [
            "¿Cuál es el rango normal de glucosa en ayuno?",
            "¿Qué nivel de colesterol LDL se considera alto?",
            "¿Cuál es el rango de hemoglobina en mujeres?",
            "¿Qué significa que el potasio salga elevado?",
            "¿Qué valores de eGFR indican enfermedad renal crónica?",
            "cual es el rang normal de la glucosa en ayuno",
            "Explícame los rangos de glucosa, colesterol, hemoglobina y plaquetas y dime cómo debo interpretarlos",
        ]

        for question in unsupported_questions:
            with self.subTest(question=question):
                self.assertFalse(app.rag_index.search(question)["found"])

        for question in supported_questions:
            with self.subTest(question=question):
                self.assertTrue(app.rag_index.search(question)["found"])

    def test_model_fallback_preserves_the_clinical_system_prompt(self):
        completion = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Respuesta de prueba."))]
        )
        client = Mock()
        client.chat.completions.create.side_effect = [
            RuntimeError("first model unavailable"),
            completion,
        ]

        with patch.object(app, "llm_client", client), patch.object(
            app, "LLM_MODELS", ["unavailable", "working"]
        ):
            answer, model = app.generate_answer("glucosa", "contexto de prueba")

        self.assertEqual(answer, "Respuesta de prueba.")
        self.assertEqual(model, "working")
        self.assertEqual(
            client.chat.completions.create.call_args_list[1].kwargs["messages"][0]["content"],
            EXPECTED_SYSTEM_PROMPT,
        )
        self.assertEqual(app.SYSTEM_PROMPT, EXPECTED_SYSTEM_PROMPT)

    def test_meta_verification_and_signed_webhook_dispatch(self):
        payload = {
            "object": "whatsapp_business_account",
            "entry": [{
                "changes": [{
                    "value": {
                        "metadata": {"phone_number_id": "phone-id"},
                        "messages": [{
                            "id": "test-meta-message",
                            "from": "5211234567890",
                            "type": "text",
                            "text": {"body": "Pregunta sobre glucosa"},
                        }],
                    }
                }]
            }],
        }
        body = json.dumps(payload).encode("utf-8")
        signature = "sha256=" + hmac.new(b"app-secret", body, hashlib.sha256).hexdigest()

        with patch.multiple(
            app,
            LLM_API_KEY=None,
            llm_client=None,
            META_TOKEN="access-token",
            META_PHONE_ID="phone-id",
            META_VERIFY_TOKEN="verify-token",
            META_APP_SECRET="app-secret",
        ), patch.object(app, "META_SEEN_MESSAGE_IDS", set()):
            with TestClient(app.app) as client:
                health = client.get("/health")
                self.assertTrue(health.json()["meta_configured"])
                self.assertTrue(health.json()["meta_signature_validation"])

                verification = client.get(
                    "/meta-whatsapp",
                    params={
                        "hub.mode": "subscribe",
                        "hub.verify_token": "verify-token",
                        "hub.challenge": "challenge-value",
                    },
                )
                self.assertEqual(verification.status_code, 200)
                self.assertEqual(verification.text, "challenge-value")

                with patch.object(app, "atender_meta") as handler:
                    accepted = client.post(
                        "/meta-whatsapp",
                        content=body,
                        headers={"X-Hub-Signature-256": signature},
                    )
                    self.assertEqual(accepted.status_code, 200)
                    handler.assert_called_once_with("5211234567890", "Pregunta sobre glucosa")

                    rejected = client.post(
                        "/meta-whatsapp",
                        content=body,
                        headers={"X-Hub-Signature-256": "sha256=invalid"},
                    )
                    self.assertEqual(rejected.status_code, 403)

                    with patch.object(app, "META_APP_SECRET", None):
                        unconfigured = client.post("/meta-whatsapp", content=body)
                    self.assertEqual(unconfigured.status_code, 503)

    def test_meta_sends_messages_through_graph_api(self):
        with (
            patch.object(app, "META_TOKEN", "access-token"),
            patch.object(app, "META_PHONE_ID", "phone-id"),
            patch.object(app, "META_API_URL", "https://graph.example.test/v23.0"),
            patch("app.urllib.request.urlopen") as urlopen,
        ):
            app.enviar_meta("5211234567890", "Respuesta de prueba")

        request = urlopen.call_args.args[0]
        self.assertEqual(
            request.full_url,
            "https://graph.example.test/v23.0/phone-id/messages",
        )
        self.assertEqual(request.get_header("Authorization"), "Bearer access-token")
        self.assertEqual(
            json.loads(request.data),
            {
                "messaging_product": "whatsapp",
                "to": "5211234567890",
                "type": "text",
                "text": {"body": "Respuesta de prueba"},
            },
        )

    def test_meta_message_uses_the_blood_assistant_response(self):
        with patch.object(app, "ask", return_value=SimpleNamespace(answer="Respuesta clínica")) as responder:
            with patch.object(app, "enviar_meta") as send:
                app.atender_meta("5211234567890", "¿Qué indica mi resultado?")

        responder.assert_called_once()
        self.assertEqual(
            responder.call_args.args[0].question,
            "¿Qué indica mi resultado?",
        )
        send.assert_called_once_with("5211234567890", "Respuesta clínica")


if __name__ == "__main__":
    unittest.main()
