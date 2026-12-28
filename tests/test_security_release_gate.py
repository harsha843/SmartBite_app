"""Release gates; run only with synthetic local data, never production credentials."""
import os
import tempfile
import unittest
from unittest.mock import patch


class SecurityReleaseGate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = patch.dict(os.environ, {'DATABASE_URL': '', 'DATABASE_PATH': os.path.join(self.tmp.name, 'test.db'), 'GEMINI_API_KEY': '', 'APP_ENV': 'development', 'SECRET_KEY': 'synthetic-test-only'})
        env.start()
        self.addCleanup(env.stop)
        from app import app, setup_database
        self.app = app
        config = patch.dict(app.config, {'TESTING': True, 'DATABASE': os.environ['DATABASE_PATH']})
        config.start()
        self.addCleanup(config.stop)
        setup_database()
        self.client = app.test_client()

    def test_health(self):
        self.assertEqual(self.client.get('/healthz').status_code, 200)

    def test_anonymous_prediction_redirects(self):
        self.assertEqual(self.client.get('/prediction').status_code, 302)

    def test_logout_get_cannot_change_session(self):
        with self.client.session_transaction() as s:
            s['user'] = {'id': 999, 'username': 'synthetic'}
        self.client.get('/logout')
        with self.client.session_transaction() as s:
            self.assertIn('user', s)

    def test_missing_csrf_rejected(self):
        response = self.client.post('/login', data={'username': 'synthetic', 'password': 'invalid'})
        self.assertIn(response.status_code, (400, 403))

    def test_upload_directory_not_public(self):
        from pathlib import Path
        root = Path(self.app.static_folder).resolve()
        uploads = Path(self.app.config['UPLOAD_FOLDER']).resolve()
        self.assertFalse(uploads == root or root in uploads.parents)


if __name__ == '__main__':
    unittest.main()
