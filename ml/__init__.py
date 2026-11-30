"""
ml/ — Universal CLIP-embedding binary classifier pipeline for hCaptcha tile scoring.

Public API (imported by the main solver script):

    from ml import save_step_log, finalize_step_log
    from ml import predict_from_embeddings, is_trained

Offline tools (run directly):

    python -m ml.external_data_importer       # download + embed external datasets
    python -m ml.universal_dataset_builder    # build universal .npz dataset
    python -m ml.universal_trainer            # train universal MLP classifier

The universal model answers "does this tile match the challenge query?" for
ANY challenge type — no per-challenge classifier needed.
"""
from .step_logger import save_step_log, finalize_step_log, count_logs
from .inference import predict_from_embeddings, is_trained

__all__ = [
    "save_step_log",
    "finalize_step_log",
    "count_logs",
    "predict_from_embeddings",
    "is_trained",
]
