"""Release-gate tests; use synthetic sessions, never production data."""
import os
import unittest
from unittest.mock import patch

os.environ['APP_ENV'] = 'development'
os.environ.pop('DATABASE_URL', None)
os.environ.pop('GEMINI_API_KEY', None)
from app import app


class SecurityContract(unittest.TestCase):
    def setUp(self):
        app.config.update(TESTING=True, SESSION_COOKIE_SECURE=False)
        self.client = app.test_client()

    def test_logout_rejects_get(self):
        self.assertEqual(self.client.get('/logout').status_code, 405)

    def test_login_rejects_missing_csrf(self):
        self.assertIn(self.client.post('/login', data={}).status_code, (400, 403))

    def test_prediction_requires_authentication(self):
        self.assertIn(self.client.get('/prediction').status_code, (302, 303, 401, 403))

    def test_health_endpoint(self):
        self.assertEqual(self.client.get('/healthz').status_code, 200)


if __name__ == '__main__':
    unittest.main()
