# Hamdard -- Full Web App (Flask + Auth + Offline Models)

## 1. IMPORTANT things to do before running

### a) The video file
I can't generate an actual video file, so `static/video.mp4` is **not**
included in this zip. You need to add your own video there, named exactly
`video.mp4`, at:
```
final_webapp/static/video.mp4
```
Any short mp4 works (a calm background loop, stock footage, anything you
like) -- `video.html` already references this exact filename.

### b) Check the model path in app.py
Near the top of `app.py`:
```python
LOCAL_MODELS_DIR = r"C:\Users\AL REHMAN LAPTOPS\OneDrive\Desktop\python\projects\emtional atachment chat bot"
```
This must be the folder that **directly contains** your two folders:
```
models--malichanna--mh-emotion-classifier
models--malichanna--mh-response-generator
```
You said this is already the case, so it should work as-is -- just double
check the path matches your actual folder if you move anything.

## 2. Install and run

```bash
pip install -r requirements.txt
python app.py
```
Then open **http://127.0.0.1:5000** in your browser.

First run:
- Loads both your models from your local cache (offline, forced via
  `local_files_only=True` on those specific calls -- so they'll never
  silently try the network).
- Downloads `all-MiniLM-L6-v2` (small, for the RAG grounding index) and the
  two Helsinki-NLP translation models (`opus-mt-en-ur`, `opus-mt-ur-en`) if
  not already cached -- needs internet the first time only, then works
  fully offline from the normal Hugging Face cache after that.
- Creates `instance/user.db` (SQLite) automatically -- this is where
  signup/login accounts are stored, locally, on your machine.

## 3. How the app flows

```
/ (video.html)        -> "Let's Start Chat" button
  -> /login (login.html) -> new user? "Sign up" link -> /signup (signup.html)
     -> successful signup redirects back to /login
  -> successful login -> /chat (index.html), the main chat page
     -> /logout clears the session, sends you back to /login
```

- **Signup** happens once per user (creates a row in `user.db`).
- **Login** is required every time you open the app in a new browser
  session (the Flask session cookie is a normal, non-persistent session
  cookie -- it doesn't survive closing the browser, by design).
- Only logged-in users can reach `/chat` and `/api/chat` -- both are
  protected by a `login_required` check.

## 4. What shows where (as you asked)

- **Chat generation logic is an exact match of the notebook's Phase 19** --
  same beam search settings (5 beams, 3 sequences), same distilgpt2 grammar-
  quality scorer, same sampling-retry-as-last-resort, same RAG retrieval
  fallback, same near-best random pick for turn-to-turn variety. Nothing
  simplified for speed -- it's the trained model + the same algorithm,
  not custom logic.
- **Main chat page**: only the user's message and the chatbot's final
  reply (which includes the coping suggestion folded into the same
  message) -- nothing else.
- **Terminal / console** (wherever you ran `python app.py`): the full
  diagnostic trace for every message -- detected emotion, confidence,
  strategy, grounding example used, and whether the reply was
  `generated` or `retrieved` (from the RAG fallback). Useful for your
  supervisor/defense to see the "thinking" actually happening, without
  cluttering the user's view.

## 5. Roman Urdu handling

- English input: no translation step at all -- straight to the models.
- Roman Urdu / Urdu input (detected by a lightweight heuristic, not
  `langdetect`): translated to English using **Helsinki-NLP's MarianMT
  models** (`opus-mt-ur-en` / `opus-mt-en-ur`) -- real, evaluated open-
  source translation models (not a cloud API), loaded the same way as
  your other two models via `transformers`. Fully offline after the
  one-time download. The model replies in English, and that reply is
  converted to **Roman Urdu** using a rule-based Urdu-script -> Roman-
  Urdu character table (also fully offline -- there is no reliable pip
  library that does this conversion natively, so this is a practical
  approximation, not a perfect transliteration).
- Note: these MarianMT models were trained on actual Urdu-script text
  (Tatoeba data), not informal Roman Urdu -- so input written in Roman
  Urdu (Latin letters) may translate less accurately than input written
  in real Urdu script. This is an inherent limitation of the available
  offline model, not a bug in the integration.

## 6. Known limitations (be upfront about these)

- Roman Urdu output is a best-effort character-mapping approximation, not
  perfect grammar-aware transliteration.
- The RAG retrieval fallback means some replies are a real sentence pulled
  from the training data rather than freshly generated -- this is
  intentional (guarantees fluency when the generator's own output is weak)
  but means occasional replies won't be perfectly tailored to your exact
  wording.
- `app.secret_key` in `app.py` is a placeholder string -- fine for a local
  FYP demo, but change it to a proper random secret if this is ever
  deployed anywhere reachable by others.
- No password reset flow, no email verification -- matches "just needs
  login/signup" scope; add these only if your project requirements ask for them.
