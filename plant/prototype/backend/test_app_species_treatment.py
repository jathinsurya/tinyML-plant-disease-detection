import io
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock, patch

import app as backend
from treatment_lookup import get_treatment_info


class SpeciesMismatchTreatmentTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "test.db")
        self.upload_dir = os.path.join(self.temp_dir.name, "uploads")
        os.makedirs(self.upload_dir)
        self.db_path_patch = patch.object(backend, "DB_PATH", self.db_path)
        self.upload_dir_patch = patch.object(backend, "UPLOAD_DIR", self.upload_dir)
        self.db_path_patch.start()
        self.upload_dir_patch.start()
        backend.init_db()

        with sqlite3.connect(self.db_path) as db:
            db.execute(
                "INSERT INTO plants (plant_id, nickname, species, registered_at) "
                "VALUES (?, ?, ?, ?)",
                ("P2", "Hallway", "p2", "2026-01-01T00:00:00"),
            )

    def tearDown(self):
        self.upload_dir_patch.stop()
        self.db_path_patch.stop()
        self.temp_dir.cleanup()

    def test_prediction_with_species_mismatch_returns_model_treatment(self):
        with patch.object(
            backend, "classify_image", return_value=("Tomato", "Late Blight", 0.9)
        ):
            with patch.object(backend, "send_telegram_notification") as notify:
                client = backend.app.test_client()
                response = client.post(
                    "/predict",
                    data={
                        "plant_id": "P2",
                        "image": (io.BytesIO(b"test image"), "leaf.jpg"),
                    },
                    content_type="multipart/form-data",
                )
                latest_response = client.get("/latest")

        result = response.get_json()
        latest = latest_response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(result["status"], "unsupported_species")
        self.assertTrue(result["species_warning"])
        self.assertEqual(result["treatment"]["source"], "local_database")
        self.assertTrue(result["treatment"]["organic_treatment"])
        self.assertTrue(result["treatment"]["chemical_treatment"])
        self.assertEqual(latest["treatment"]["source"], "local_database")
        self.assertTrue(latest["treatment"]["chemical_treatment"])
        notify.assert_called_once()
        self.assertEqual(notify.call_args.args[4], result["treatment"])

    def test_species_mismatch_telegram_includes_guidance_and_warning(self):
        treatment = get_treatment_info("Late Blight")
        warning = "The model identified a Tomato class, but this plant is registered as p2."
        response = Mock(ok=True)

        with backend.app.test_request_context(), patch.dict(
            os.environ,
            {"TELEGRAM_BOT_TOKEN": "test-token", "TELEGRAM_CHAT_ID": "test-chat"},
        ), patch.object(backend.requests, "post", return_value=response) as post:
            backend.send_telegram_notification(
                "P2",
                "Late Blight",
                0.9,
                "unsupported_species",
                treatment,
                species_warning=warning,
            )

        message = post.call_args.kwargs["data"]["text"]
        self.assertIn(warning, message)
        self.assertIn(treatment["organic_treatment"][0], message)
        self.assertIn(treatment["chemical_treatment"][0], message)
        self.assertIn("verify this is a tomato plant", message)


if __name__ == "__main__":
    unittest.main()
