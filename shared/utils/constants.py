import os
from dotenv import load_dotenv

load_dotenv()

# OpenAI model identifiers
GPT4O = "gpt-4o"           # Vision + complex tasks (ingestion image descriptions, TOC)
GPT4O_MINI = "gpt-4o-mini" # High-throughput tasks (KG extraction, summaries, Q&A)

# Embedding settings
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536  # OpenAI text-embedding-3-small

# LLM settings
TEMP_TEXT = 0
TEMP_IMG = 0.5

# Configurable taxonomy levels (defaults preserve backward compatibility)
TAXONOMY_L0 = os.getenv("TAXONOMY_L0", "Book")
TAXONOMY_L1 = os.getenv("TAXONOMY_L1", "Chapter")
TAXONOMY_L2 = os.getenv("TAXONOMY_L2", "LearningObjective")
TAXONOMY_SKIP_LABELS = [TAXONOMY_L0, TAXONOMY_L1, TAXONOMY_L2]
COLLECTION_NAME = os.getenv("COLLECTION_NAME", os.getenv("BOOK_NAME", "Knowledge Base"))
DEAL_NAME = os.getenv("DEAL_NAME", COLLECTION_NAME)
