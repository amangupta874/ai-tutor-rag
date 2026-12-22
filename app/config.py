"""Central configuration loaded from environment variables."""
import os

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
# Uses models already pulled locally on this Mac (override via env vars anytime)
EMBED_MODEL = os.getenv("EMBED_MODEL", "mxbai-embed-large")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
FAKE_MODELS = os.getenv("FAKE_MODELS", "0") == "1"  # offline dry-run for plumbing tests

TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIM = float(os.getenv("MIN_SIM", "0.45"))  # below this => "not in this chapter"
# Calibrated for mxbai-embed-large where generic same-chapter pairs already score ~0.60-0.68
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.66"))
IMG_MIN_KEYWORD_HITS = int(os.getenv("IMG_MIN_KEYWORD_HITS", "1"))
MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "20"))
DATA_DIR = os.getenv("DATA_DIR", "data")
STATIC_IMAGES_DIR = os.getenv("STATIC_IMAGES_DIR", "static/images")
