# SmartBite

Flask application for Indian food recognition using PyTorch ResNet50, nutrition estimates, calorie tracking and Gemini-assisted meal planning.

## Local setup

Use Python 3.10 or 3.11 in a virtual environment. Install requirements, copy .env.example to .env, set GEMINI_API_KEY and a random SECRET_KEY, then run python app.py. Keep the trained resnet50_finetuned_model.pth in the project root.

## Security and deployment

Use HTTPS, APP_ENV=production, a persistent secret key and a production WSGI server (Gunicorn on Linux). Initialize a fresh database before starting Gunicorn. Never commit credentials, user databases or uploaded photos. Rotate any previously committed keys; deleting files does not remove Git history. Review historical user data exposure. Nutrition values are estimates, not medical advice.

This hardening branch is not yet production certified. Runtime tests, private upload storage, CSRF protection, rate limiting, biometric authentication review and dependency cleanup remain necessary.
