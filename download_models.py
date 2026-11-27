# ============================================================
# DOWNLOAD COMPLETE MENTAL HEALTH CHATBOT V4
# ============================================================
# Run:
#     python download_models.py
#
# Downloads:
#   1. Fine-tuned emotion classifier
#   2. Fine-tuned FLAN-T5 response generator
#   3. Label encoder
#   4. FAISS RAG index
#   5. RAG dialogue pairs
#   6. all-MiniLM-L6-v2 embedding model
#   7. distilgpt2 grammar scorer
#
# IMPORTANT:
# This version avoids importing sentence-transformers during
# download, preventing torchaudio compatibility errors.
# ============================================================

import os
import sys
import subprocess
from pathlib import Path


# ============================================================
# CONFIG
# ============================================================

HF_USERNAME = "malichanna"

EMOTION_REPO = f"{HF_USERNAME}/mh-emotion-classifier"
GENERATOR_REPO = f"{HF_USERNAME}/mh-response-generator"

BASE_DIR = Path(__file__).resolve().parent

MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

EMOTION_DIR = MODELS_DIR / "emotion_model"
GENERATOR_DIR = MODELS_DIR / "response_generator"

HELPER_DIR = MODELS_DIR / "helper_models"

MINILM_DIR = HELPER_DIR / "all-MiniLM-L6-v2"
DISTILGPT2_DIR = HELPER_DIR / "distilgpt2"

RAG_DIR = ASSETS_DIR / "rag"


# ============================================================
# CREATE DIRECTORIES
# ============================================================

print("\n" + "=" * 70)
print("MENTAL HEALTH CHATBOT V4 - MODEL DOWNLOADER")
print("=" * 70)

for folder in [
    MODELS_DIR,
    ASSETS_DIR,
    RAG_DIR,
    EMOTION_DIR,
    GENERATOR_DIR,
    HELPER_DIR,
    MINILM_DIR,
    DISTILGPT2_DIR,
]:
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# STEP 1 - INSTALL REQUIRED PACKAGES
# ============================================================

print("\n" + "=" * 70)
print("STEP 1/5 - INSTALLING REQUIRED PACKAGES")
print("=" * 70)

packages = [
    "torch",
    "transformers",
    "huggingface_hub",
    "faiss-cpu",
    "scikit-learn",
    "deep-translator",
    "nltk",
    "emoji",
    "contractions",
]

print("\nInstalling/updating required packages...\n")

subprocess.check_call(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-U",
    ] + packages
)

print("\n✓ Required packages installed.")


# ============================================================
# IMPORT HUGGING FACE
# ============================================================

from huggingface_hub import snapshot_download, hf_hub_download


# ============================================================
# HELPER FUNCTION
# ============================================================

def download_repo(repo_id, local_dir, name):
    print("\n" + "=" * 70)
    print(f"DOWNLOADING: {name}")
    print("=" * 70)

    print(f"Repository : {repo_id}")
    print(f"Local path : {local_dir}")

    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            local_dir=str(local_dir),
            resume_download=True,
        )

        print(f"\n✓ {name} downloaded successfully.")
        return True

    except Exception as e:
        print(f"\n✗ ERROR downloading {name}")
        print(f"Error: {e}")
        return False


# ============================================================
# STEP 2 - EMOTION CLASSIFIER
# ============================================================

print("\n" + "=" * 70)
print("STEP 2/5 - TRAINED MODELS")
print("=" * 70)

emotion_ok = download_repo(
    EMOTION_REPO,
    EMOTION_DIR,
    "FINE-TUNED EMOTION CLASSIFIER",
)


# ============================================================
# STEP 3 - RESPONSE GENERATOR
# ============================================================

generator_ok = download_repo(
    GENERATOR_REPO,
    GENERATOR_DIR,
    "FINE-TUNED RESPONSE GENERATOR",
)


# ============================================================
# STEP 4 - LABEL ENCODER + RAG
# ============================================================

print("\n" + "=" * 70)
print("STEP 4/5 - LABEL ENCODER + RAG ASSETS")
print("=" * 70)


# ------------------------------------------------------------
# LABEL ENCODER
# ------------------------------------------------------------

label_encoder_path = ASSETS_DIR / "label_encoder.pkl"

print("\nDownloading label_encoder.pkl...")

try:

    hf_hub_download(
        repo_id=EMOTION_REPO,
        repo_type="model",
        filename="label_encoder.pkl",
        local_dir=str(ASSETS_DIR),
    )

    print("✓ label_encoder.pkl")

except Exception as e:

    print("✗ Failed to download label_encoder.pkl")
    print(f"Error: {e}")


# ------------------------------------------------------------
# FAISS INDEX
# ------------------------------------------------------------

grounding_index_path = RAG_DIR / "grounding.index"

print("\nDownloading grounding.index...")

try:

    hf_hub_download(
        repo_id=GENERATOR_REPO,
        repo_type="model",
        filename="grounding.index",
        local_dir=str(RAG_DIR),
    )

    print("✓ grounding.index")

except Exception as e:

    print("✗ Failed to download grounding.index")
    print(f"Error: {e}")


# ------------------------------------------------------------
# RAG PAIRS
# ------------------------------------------------------------

grounding_pairs_path = RAG_DIR / "grounding_pairs.pkl"

print("\nDownloading grounding_pairs.pkl...")

try:

    hf_hub_download(
        repo_id=GENERATOR_REPO,
        repo_type="model",
        filename="grounding_pairs.pkl",
        local_dir=str(RAG_DIR),
    )

    print("✓ grounding_pairs.pkl")

except Exception as e:

    print("✗ Failed to download grounding_pairs.pkl")
    print(f"Error: {e}")


# ============================================================
# STEP 5 - HELPER MODELS
# ============================================================

print("\n" + "=" * 70)
print("STEP 5/5 - BACKEND HELPER MODELS")
print("=" * 70)

print("""
These are pretrained models used by the chatbot backend.

1. all-MiniLM-L6-v2
   -> RAG embeddings

2. distilgpt2
   -> grammar/perplexity scoring

IMPORTANT:
We download these directly from Hugging Face.
We DO NOT import sentence-transformers here.

This avoids the torchaudio compatibility problem.
""")


# ============================================================
# 5A - ALL-MINILM-L6-V2
# ============================================================

print("\n" + "-" * 70)
print("5A - all-MiniLM-L6-v2")
print("-" * 70)

minilm_ok = False

try:

    snapshot_download(
        repo_id="sentence-transformers/all-MiniLM-L6-v2",
        repo_type="model",
        local_dir=str(MINILM_DIR),
        resume_download=True,
    )

    print("\n✓ all-MiniLM-L6-v2 downloaded.")
    print(f"Location: {MINILM_DIR}")

    minilm_ok = True

except Exception as e:

    print("\n✗ Failed to download all-MiniLM-L6-v2")
    print(f"Error: {e}")


# ============================================================
# 5B - DISTILGPT2
# ============================================================

print("\n" + "-" * 70)
print("5B - distilgpt2")
print("-" * 70)

distilgpt2_ok = False

try:

    snapshot_download(
        repo_id="distilgpt2",
        repo_type="model",
        local_dir=str(DISTILGPT2_DIR),
        resume_download=True,
    )

    print("\n✓ distilgpt2 downloaded.")
    print(f"Location: {DISTILGPT2_DIR}")

    distilgpt2_ok = True

except Exception as e:

    print("\n✗ Failed to download distilgpt2")
    print(f"Error: {e}")


# ============================================================
# VERIFY FILE / FOLDER
# ============================================================

print("\n" + "=" * 70)
print("VERIFYING DOWNLOADED FILES")
print("=" * 70)


all_ok = True


# ============================================================
# VERIFY TRAINED MODEL DIRECTORIES
# ============================================================

def verify_directory(folder, name):

    global all_ok

    print(f"\nChecking {name}:")

    if not folder.exists():

        print(f"✗ MISSING: {folder}")
        all_ok = False
        return

    files = [
        f for f in folder.rglob("*")
        if f.is_file()
    ]

    if not files:

        print(f"✗ Folder is empty: {folder}")
        all_ok = False
        return

    print(f"✓ Folder exists: {folder}")
    print(f"  Files found: {len(files)}")

    for file in files:

        size_mb = file.stat().st_size / (
            1024 * 1024
        )

        print(
            f"    ✓ {file.relative_to(folder)} "
            f"({size_mb:.2f} MB)"
        )


verify_directory(
    EMOTION_DIR,
    "Emotion classifier",
)

verify_directory(
    GENERATOR_DIR,
    "Response generator",
)

verify_directory(
    MINILM_DIR,
    "all-MiniLM-L6-v2",
)

verify_directory(
    DISTILGPT2_DIR,
    "distilgpt2",
)


# ============================================================
# VERIFY REQUIRED FILES
# ============================================================

print("\nChecking required asset files...")

required_files = [

    ASSETS_DIR / "label_encoder.pkl",

    RAG_DIR / "grounding.index",

    RAG_DIR / "grounding_pairs.pkl",
]


for file in required_files:

    if file.exists():

        size_mb = file.stat().st_size / (
            1024 * 1024
        )

        print(
            f"✓ {file.relative_to(BASE_DIR)} "
            f"({size_mb:.2f} MB)"
        )

    else:

        print(
            f"✗ MISSING: "
            f"{file.relative_to(BASE_DIR)}"
        )

        all_ok = False


# ============================================================
# CHECK IMPORTANT MODEL FILES
# ============================================================

print("\n" + "=" * 70)
print("CHECKING IMPORTANT MODEL FILES")
print("=" * 70)


def find_model_weights(folder):

    possible_weights = [
        "model.safetensors",
        "pytorch_model.bin",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    ]

    for filename in possible_weights:

        matches = list(
            folder.rglob(filename)
        )

        if matches:
            return matches

    return []


emotion_weights = find_model_weights(
    EMOTION_DIR
)

generator_weights = find_model_weights(
    GENERATOR_DIR
)


if emotion_weights:

    print("✓ Emotion classifier weight file found.")

    for f in emotion_weights:
        print(
            f"  {f.relative_to(BASE_DIR)}"
        )

else:

    print(
        "✗ WARNING: No obvious emotion model "
        "weight file found."
    )

    all_ok = False


if generator_weights:

    print("✓ Response generator weight file found.")

    for f in generator_weights:
        print(
            f"  {f.relative_to(BASE_DIR)}"
        )

else:

    print(
        "✗ WARNING: No obvious generator model "
        "weight file found."
    )

    all_ok = False


# ============================================================
# FINAL DIRECTORY STRUCTURE
# ============================================================

print("\n" + "=" * 70)
print("FINAL DEPLOYMENT STRUCTURE")
print("=" * 70)

print(
f"""
{BASE_DIR}

├── models/
│   │
│   ├── emotion_model/
│   │   ├── config.json
│   │   ├── model.safetensors
│   │   └── tokenizer files...
│   │
│   ├── response_generator/
│   │   ├── config.json
│   │   ├── model.safetensors
│   │   ├── generation_config.json
│   │   └── tokenizer files...
│   │
│   └── helper_models/
│       │
│       ├── all-MiniLM-L6-v2/
│       │   ├── config.json
│       │   ├── model files...
│       │   └── tokenizer files...
│       │
│       └── distilgpt2/
│           ├── config.json
│           ├── model.safetensors
│           └── tokenizer files...
│
├── assets/
│   ├── label_encoder.pkl
│   │
│   └── rag/
│       ├── grounding.index
│       └── grounding_pairs.pkl
│
└── download_models.py
"""
)


# ============================================================
# FINAL RESULT
# ============================================================

print("\n" + "=" * 70)

if all_ok:

    print("SUCCESS ✓")
    print("=" * 70)

    print(
"""
ALL REQUIRED CHATBOT V4 ASSETS ARE READY.

✓ Emotion classifier
✓ Response generator
✓ Label encoder
✓ FAISS RAG index
✓ RAG dialogue pairs
✓ all-MiniLM-L6-v2
✓ distilgpt2

No retraining is required.

The torchaudio/sentence-transformers import problem
was avoided during the download process.
"""
    )

else:

    print("WARNING - SOME FILES NEED ATTENTION ✗")
    print("=" * 70)

    print(
"""
One or more required files/models are missing.

Review the verification output above.

You can safely run this script again.
Already downloaded files will be reused/resumed.
"""
    )


print("\nDone.")
print("=" * 70)