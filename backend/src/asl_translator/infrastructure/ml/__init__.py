"""Model-loading and inference adapters implementing recognition ports."""

from asl_translator.infrastructure.ml.geometric_feature_extractor import (
    SCHEMA_VERSION_V1,
    SCHEMA_VERSION_V2,
    SCHEMA_VERSION_V3,
    SCHEMA_VERSION_V4,
    TOTAL_FEATURE_DIM,
    TOTAL_FEATURE_DIM_V1,
    TOTAL_FEATURE_DIM_V2,
    TOTAL_FEATURE_DIM_V3,
    TOTAL_FEATURE_DIM_V4,
    GeometricFeatureExtractor,
    GeometricFeatureExtractorV1,
    GeometricFeatureExtractorV2,
    GeometricFeatureExtractorV3,
    GeometricFeatureExtractorV4,
)
from asl_translator.infrastructure.ml.compact_mlp import (
    build_compact_mlp_pipeline,
    count_mlp_parameters,
    get_fitted_mlp_parameter_count,
    get_mlp_architecture_metadata,
)
from asl_translator.infrastructure.ml.model_bundle import load_model_bundle, save_model_bundle
from asl_translator.infrastructure.ml.sklearn_sign_classifier import SklearnSignClassifierAdapter

__all__ = [
    "GeometricFeatureExtractor",
    "GeometricFeatureExtractorV1",
    "GeometricFeatureExtractorV2",
    "GeometricFeatureExtractorV3",
    "GeometricFeatureExtractorV4",
    "SCHEMA_VERSION_V1",
    "SCHEMA_VERSION_V2",
    "SCHEMA_VERSION_V3",
    "SCHEMA_VERSION_V4",
    "TOTAL_FEATURE_DIM",
    "TOTAL_FEATURE_DIM_V1",
    "TOTAL_FEATURE_DIM_V2",
    "TOTAL_FEATURE_DIM_V3",
    "TOTAL_FEATURE_DIM_V4",
    "SklearnSignClassifierAdapter",
    "build_compact_mlp_pipeline",
    "count_mlp_parameters",
    "get_fitted_mlp_parameter_count",
    "get_mlp_architecture_metadata",
    "load_model_bundle",
    "save_model_bundle",
]
