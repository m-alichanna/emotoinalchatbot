import sys
from pathlib import Path
import os

TRANSLATOR_DIR = Path(
    r"C:\Users\AL REHMAN LAPTOPS\OneDrive\Desktop\python\projects\emtional atachment chat bot\models\roman-urdu-translator"
)

sys.path.insert(0, str(TRANSLATOR_DIR))
os.chdir(TRANSLATOR_DIR)

from translate import main

print("\n=== Roman Urdu → English ===")
main([
    "mujhy aj bohat udaas lg rha ha",
    "--to",
    "en"
])

print("\n=== English → Roman Urdu ===")
main([
    "I am feeling very sad today",
    "--to",
    "ur"
])