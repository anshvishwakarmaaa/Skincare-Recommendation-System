"""Integration checks for the photo check-in flow using an isolated SQLite database."""

import json
import os
from unittest.mock import patch
import unittest
from io import BytesIO

from PIL import Image

os.environ["DATABASE_URL"] = "sqlite://"
os.environ["DEBUG"] = "true"

from app import analyzer, app
from models import Analysis, RoutineNote, User, db


def csrf_headers(client):
    return {"X-CSRFToken": client.get("/api/auth/csrf").json["csrf_token"]}


def register(client, email):
    password = "a-longer-demo-password-42"
    response = client.post("/api/auth/signup", headers=csrf_headers(client), json={
        "name": "Check-in tester", "email": email,
        "password": password, "confirm_password": password,
    })
    assert response.status_code == 201, response.get_data(as_text=True)
    response = client.post("/api/auth/login", headers=csrf_headers(client), json={
        "email": email, "password": password,
    })
    assert response.status_code == 200, response.get_data(as_text=True)


def photo(brightness=None):
    image = Image.new("RGB", (160, 160))
    image.putdata([
        (v, v, v)
        for y in range(160) for x in range(160)
        for v in [brightness if brightness is not None else (80 if (x // 8 + y // 8) % 2 else 170)]
    ])
    content = BytesIO()
    image.save(content, format="PNG")
    content.seek(0)
    return {"image": (content, "check-in.png")}


class CheckInTest(unittest.TestCase):
    @patch("skincare_rag.HTTPConnection")
    def test_chat_uses_local_guides(self, connection):
        transport = connection.return_value
        transport.request.side_effect = ConnectionRefusedError
        client = app.test_client()
        register(client, "chat@example.test")
        headers = csrf_headers(client)

        def ask(message, history=None):
            return client.post("/api/chat", headers=headers, json={
                "message": message, "history": history or [],
            })

        self.assertEqual(ask("How do I change a car tire?").json["sources"], [])
        self.assertEqual(ask(["bad input"]).status_code, 400)
        sunscreen = ask("How often should I reapply sunscreen?").json
        self.assertIn("every two hours", sunscreen["response"])
        self.assertIn("how-to-apply-sunscreen", sunscreen["sources"][0]["url"])
        follow_up = ask("And how often?", [{"role": "user", "content": "Tell me about sunscreen."}])
        self.assertEqual(follow_up.json["sources"], sunscreen["sources"])
        self.assertEqual(ask("How do I change a car tire?", [{"role": "user", "content": "Sunscreen"}]).json["sources"], [])
        products = ask("hey which prducts should i used").json
        self.assertIn("basic routine", products["response"])
        self.assertTrue(products["sources"])
        invalid = ask("Hello", [{"role": "system", "content": "Invalid role"}])
        self.assertEqual(invalid.status_code, 400)

        transport.request.side_effect = None
        response = transport.getresponse.return_value
        response.status = 200

        def model_says(answer):
            response.read.return_value = json.dumps({"message": {"content": answer}}).encode()

        model_says("Reapply every two hours outdoors. [1]")
        generated = ask("How often should I reapply sunscreen?").json
        self.assertEqual(generated["kind"], "grounded")
        self.assertEqual(generated["sources"], sunscreen["sources"])
        connection.assert_called_with("127.0.0.1", 11434, timeout=45)
        method, endpoint, body, _ = transport.request.call_args.args
        self.assertEqual((method, endpoint), ("POST", "/api/chat"))
        prompt = json.loads(body)
        self.assertFalse(prompt["stream"])
        self.assertIn("water-resistant sunscreen", prompt["messages"][0]["content"])

        model_says("Unverified answer. [99]")
        self.assertEqual(ask("Sunscreen").json["kind"], "guide_summary")
        model_says("INSUFFICIENT")
        self.assertEqual(ask("Sunscreen").json["kind"], "no_match")

        model_says("A haiku has three lines.")
        general = client.post("/api/chat", headers=headers, json={
            "mode": "general",
            "message": "How many lines?",
            "history": [{"role": "user", "content": "Tell me about haiku."}],
        }).json
        self.assertEqual(general["kind"], "general")
        self.assertEqual(general["response"], "A haiku has three lines.")
        self.assertEqual(general["sources"], [])
        prompt = json.loads(transport.request.call_args.args[2])
        self.assertEqual(prompt["messages"][1]["content"], "Tell me about haiku.")
        automatic = client.post("/api/chat", headers=headers, json={
            "mode": "auto", "message": "Hey",
        }).json
        self.assertEqual(automatic["kind"], "general")
        model_says("Reapply every two hours outdoors. [1]")
        automatic = client.post("/api/chat", headers=headers, json={
            "mode": "auto", "message": "How often should I reapply sunscreen?",
        }).json
        self.assertEqual(automatic["kind"], "grounded")
        self.assertEqual(automatic["sources"], sunscreen["sources"])
        transport.request.side_effect = ConnectionRefusedError
        self.assertEqual(client.post("/api/chat", headers=headers, json={
            "mode": "general", "message": "Tell me about haiku.",
        }).json["kind"], "unavailable")

    def test_photo_history_notes_and_deletion(self):
        self.assertIsNotNone(analyzer)
        owner = app.test_client()
        other = app.test_client()
        register(owner, "owner@example.test")
        register(other, "other@example.test")
        headers = csrf_headers(owner)

        self.assertEqual(owner.post("/api/analyze", data=photo()).status_code, 400)
        self.assertEqual(owner.post("/api/analyze", headers=headers, data=photo(0)).status_code, 422)
        response = owner.post("/api/analyze", headers=headers, data=photo())
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        check_in_id = response.json["id"]
        path = f"/api/analyses/{check_in_id}"
        saved = owner.get(path).json["analysis"]
        self.assertEqual(saved["conditions"], response.json["analysis"])
        self.assertEqual(owner.get("/api/history").json["history"][0]["id"], check_in_id)
        with owner.get("/results", query_string={"id": check_in_id}) as page:
            self.assertEqual(page.status_code, 200)
        self.assertEqual(other.get(path).status_code, 404)
        other_headers = csrf_headers(other)
        self.assertEqual(other.put(path + "/routine", headers=other_headers, json={"note": "no"}).status_code, 404)
        self.assertEqual(other.delete(path, headers=other_headers).status_code, 404)
        self.assertEqual(owner.put(path + "/routine", headers=headers, json={"note": "New moisturizer"}).status_code, 200)
        self.assertEqual(owner.get(path).json["analysis"]["routine_note"], "New moisturizer")

        with app.app_context():
            owner_id = User.query.filter_by(email="owner@example.test").one().id
            other_id = User.query.filter_by(email="other@example.test").one().id
            db.session.add_all([Analysis(user_id=owner_id) for _ in range(105)])
            db.session.add(Analysis(user_id=other_id))
            db.session.commit()

        self.assertEqual(owner.get("/api/analyses?page=6&limit=20").json["total"], 106)
        self.assertEqual(owner.delete("/api/analyses", headers=headers).json["deleted"], 106)
        self.assertEqual(owner.get("/api/history").json["history"], [])
        self.assertEqual(len(other.get("/api/history").json["history"]), 1)
        with app.app_context():
            self.assertEqual(RoutineNote.query.count(), 0)
        self.assertEqual(owner.post("/api/auth/logout", headers=headers).status_code, 200)
        self.assertEqual(owner.get("/api/auth/me").status_code, 401)


if __name__ == "__main__":
    unittest.main()
