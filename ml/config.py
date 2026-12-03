"""
ml/config.py — shared paths and constants for the ML pipeline.
"""
import os

_HERE = os.path.dirname(os.path.abspath(__file__))

# Directories
STEP_LOGS_DIR    = os.path.join(_HERE, "step_logs")
DATASETS_DIR     = os.path.join(_HERE, "datasets")
MODELS_DIR       = os.path.join(_HERE, "models")
EXTERNAL_DATA_DIR = os.path.join(_HERE, "external_data")

for _d in (STEP_LOGS_DIR, DATASETS_DIR, MODELS_DIR, EXTERNAL_DATA_DIR):
    os.makedirs(_d, exist_ok=True)

# Universal model path (single model for all challenge types)
UNIVERSAL_MODEL_PATH    = os.path.join(MODELS_DIR, "universal_classifier.pkl")
UNIVERSAL_DATASET_PATH  = os.path.join(DATASETS_DIR, "universal_dataset.npz")
UNIVERSAL_EMBED_CACHE   = os.path.join(DATASETS_DIR, "universal_embed_cache.pkl")

# CLIP embedding dimension for ViT-L-14
CLIP_DIM = 768

# Combined feature dimension: tile_emb + query_emb + elementwise_product
FEATURE_DIM = CLIP_DIM * 3  # 2304

# Minimum labeled samples per class before a classifier is trained
MIN_SAMPLES_PER_CLASS = 10

# Classifier probability threshold — tiles above this are selected
CLASSIFIER_THRESHOLD = 0.50

# Blend weight: 0 = use only classifier prob; 1 = use only CLIP cosine score.
SCORE_BLEND_WEIGHT = 0.8
