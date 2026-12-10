"""sqpipe: mesh -> LCD convex decomposition -> per-part samples -> your superquadric fitter."""
__version__ = "0.1.0"

from .superquadric import Superquadric
from .part_samples import CanonicalFrame, PartSample, sample_part, stack_samples
from .fitter import PrimitiveFitter, PCABaselineFitter, load_fitter
from .segmentation import (ConvexDecompSegmenter, GeometricDebugSegmenter, Segmentation,
                           SegmentationParams, load_mesh)
from .pipeline import PipelineParams, PipelineResult, prepare_parts, run_pipeline

__all__ = ["Superquadric", "CanonicalFrame", "PartSample", "sample_part", "stack_samples",
           "PrimitiveFitter", "PCABaselineFitter", "load_fitter", "ConvexDecompSegmenter",
           "GeometricDebugSegmenter", "Segmentation", "SegmentationParams", "load_mesh",
           "PipelineParams", "PipelineResult", "prepare_parts", "run_pipeline"]
