import os
import tempfile
import unittest
from unittest.mock import patch


class AuthSecurityTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {'APP_ENV': 'development', 'PORTFOLIO_DEMO': '0', 'DATABASE_URL': '', 'GEMINI_API_KEY': ''})
        self.env.start()
        self.addCleanup(self.env.stop)
        from app import app
        self.app = app
        self.client = app.test_client()

    def test_anonymous_protected_pages(self):
        for path in ('/profile', '/prediction', '/tracking'):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 302)
                self.assertIn('/login', response.location)

    def test_face_login_disabled(self):
        response = self.client.get('/face_login')
        self.assertEqual(response.status_code, 302)
        self.assertIn('/login', response.location)

    def test_logout_must_not_accept_get(self):
        with self.client.session_transaction() as session:
            session['user'] = {'id': 999999}
        self.assertEqual(self.client.get('/logout').status_code, 405)
        with self.client.session_transaction() as session:
            self.assertIn('user', session)

    def test_cross_site_post_without_token_rejected(self):
        response = self.client.post('/login', data={'email': 'synthetic@example.invalid', 'password': 'synthetic'}, headers={'Origin': 'https://example.invalid'})
        self.assertIn(response.status_code, (400, 403))


if __name__ == '__main__':
    unittest.main()
