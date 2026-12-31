# cartoon-character-identifier

A small Flask web app that identifies cartoon characters from uploaded JPG, PNG, or WEBP photos (up to 12 MB) using Pillow and Gemini (`gemini-3.5-flash-lite`).

## Setup & Run (Windows)

1. Add your `GEMINI_API_KEY` to a `.env` file in the project root (never commit `.env`).
2. Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

3. Run the app:

```powershell
python app.py
```

Open `http://127.0.0.1:5000` in your browser.
