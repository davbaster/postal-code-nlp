# app/config.py
import os


MODEL_DIR = os.getenv("MODEL_DIR", "artifacts")
PORT = int(os.getenv("PORT", "8000"))