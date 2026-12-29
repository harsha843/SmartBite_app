"""Run with python -m unittest discover -s tests; no production database or API calls."""
import os
import tempfile
import unittest
from unittest.mock import patch

with patch.dict(os.environ, {'APP_ENV': 'development', 'SECRET_KEY': 'test-only-not-production', 'DATABASE_URL': '', 'GEMINI_API_KEY': '', 'PORTFOLIO_DEMO': '0'}):
    from app import app


class AccessRegression(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = patch.dict(app.config, {'TESTING': True, 'DATABASE': os.path.join(self.tmp.name, 'test.db')})
        self.config.start()
        self.addCleanup(self.config.stop)
        self.env = patch.dict(os.environ, {'DATABASE_URL': '', 'GEMINI_API_KEY': '', 'PORTFOLIO_DEMO': '0'})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.client = app.test_client()

    def test_anonymous_pages_redirect(self):
        for path in ('/profile', '/prediction', '/tracking', '/ai-dietary-plan'):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertIn(response.status_code, (302, 303))
                self.assertIn('/login', response.headers['Location'])

    def test_demo_blocks_account_mutations(self):
        with patch.dict(os.environ, {'PORTFOLIO_DEMO': '1'}):
            for path in ('/register', '/login', '/tracking', '/delete_entry/0'):
                with self.subTest(path=path):
                    self.assertEqual(self.client.post(path).status_code, 403)

    def test_logout_get_must_not_mutate_session(self):
        with self.client.session_transaction() as session:
            session['user'] = {'id': 1}
        self.client.get('/logout')
        with self.client.session_transaction() as session:
            self.assertIn('user', session)
