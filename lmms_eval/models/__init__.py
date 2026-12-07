import importlib
import sys

from loguru import logger

logger.remove()
logger.add(sys.stdout, level="WARNING")

AVAILABLE_MODELS = {"sia_qge": "SIAQGE"}


def get_model(model_name):
    if model_name not in AVAILABLE_MODELS:
        raise ValueError(f"Model {model_name} not found in available models {list(AVAILABLE_MODELS)}.")
    model_class = AVAILABLE_MODELS[model_name]
    module = importlib.import_module(f"lmms_eval.models.{model_name}")
    return getattr(module, model_class)
