"""
Ground-truth DACD Implementation
Reference: Qi et al., Applied Intelligence, 2026 (s10489-026-07520-7)
"""
from .preprocessing import standardize, compute_class_weights, LabelRemapper
from .cusum_detector import MultivariateWindowCUSUM, DriftDetectionResult
from .adaptive_sampler import adaptive_sample_processing, compute_phi
from .model_nn import DACDNet, DACDModelWrapper, ClassWeightedBCELoss, ClassWeightedCrossEntropyLoss
from .evaluator import DACDEvaluator, EvaluationSummary, ChunkRecord

__all__ = [
    "standardize",
    "compute_class_weights",
    "LabelRemapper",
    "MultivariateWindowCUSUM",
    "DriftDetectionResult",
    "adaptive_sample_processing",
    "compute_phi",
    "DACDNet",
    "DACDModelWrapper",
    "ClassWeightedBCELoss",
    "ClassWeightedCrossEntropyLoss",
    "DACDEvaluator",
    "EvaluationSummary",
    "ChunkRecord",
]
