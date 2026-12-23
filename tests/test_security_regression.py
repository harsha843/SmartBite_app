"""Security acceptance tests; run against a disposable local configuration only."""
import os
import unittest
from unittest.mock import patch


class SecurityRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = patch.dict(os.environ, {'APP_ENV': 'development', 'DATABASE_URL': '', 'GEMINI_API_KEY': '', 'SECRET_KEY': 'test-only-not-for-production'})
        cls.env.start()
        cls.addClassCleanup(cls.env.stop)
        from app import app
        app.config.update(TESTING=True)
        cls.app = app

    def test_logout_disallows_get(self):
        with self.app.test_client() as client:
            self.assertEqual(client.get('/logout').status_code, 405)

    def test_protected_pages_redirect_anonymous(self):
        with self.app.test_client() as client:
            for path in ('/profile', '/prediction', '/tracking', '/ai-dietary-plan'):
                with self.subTest(path=path):
                    self.assertIn(client.get(path).status_code, (302, 303))

    def test_logout_rejects_missing_csrf(self):
        with self.app.test_client() as client:
            with client.session_transaction() as session:
                session['user'] = {'id': -1}
            self.assertIn(client.post('/logout').status_code, (400, 403))


if __name__ == '__main__':
    unittest.main()
