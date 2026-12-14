import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
MODELS = Path(os.environ.setdefault("HF_HOME", str(ROOT / "models")))  # кеш моделей Hugging Face
os.environ.setdefault("LITEPARSE_MODEL_DIR", str(MODELS / "liteparse"))  # OCRia-nano для разбора PDF
# Ядра Gated DeltaNet берём из пакета flash-linear-attention, а не загружаем код с Hub
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

# Видеокарту занимает LLM; эмбеддинги вопросов и реранкер по умолчанию считаются на CPU
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cpu")
RERANK_DEVICE = os.environ.get("RERANK_DEVICE", "cpu")

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"

DATASET_URL = "https://raw.githubusercontent.com/geemi725/ChemLit-QA/main/ChemLit-QA-Main/{name}.csv"
SPLITS = {"train": "chemlit_qa_train_0.8_split", "test": "chemlit_qa_test_0.2_split"}

SYSTEM_PROMPT = (
    "You are a chemistry assistant. Answer the question using only the numbered documents. "
    "Some documents are irrelevant distractors. Give a short, precise answer and cite the document "
    "you used as [n]. If the documents do not contain the answer, say that the answer is not in the documents."
)
