# Sports Voice Assistant (Python `aiohttp` + Gemini AI + White & Blue UI)

A Python `aiohttp` web application with a clean **White & Blue** interface featuring:
- **Free Gemini API support** (`gemini-2.5-flash`, `gemini-2.5-flash-lite`, and live model discovery via async `aiohttp`)
- **Interactive Voice Assistant** (Push-to-talk 🎤, continuous **Hands-Free** voice mode, and spoken replies via Web Speech API)
- **Model Accuracy Score Dashboard** (16-question ground-truth sports benchmark, per-sport accuracy %, custom test cases, and 👍/👎 live session ratings)
- **Offline Local NLP Baseline** (`nlp_engine.py`, preserved for offline fallback and accuracy comparison)

## How to Run

```powershell
cd D:\chatbot
.\.venv\Scripts\python.exe app.py
```

Then open **http://localhost:3000** in **Google Chrome** or **Microsoft Edge**.

## Running Tests

```powershell
cd D:\chatbot
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
