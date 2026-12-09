"""Optional rigid-assembly recipe modules (`cad`, `visual`, `animated`, `preview`, `world`, `scene_preview`)."""

from .rigid_glb import bind_clip, pose_code, read_glb, samples, write_glb
from .rigid_stack import (
    CONDITION,
    DEPENDENCIES,
    LIGHTS,
    SOURCE_FIELDS,
    TOOLS,
    ConditioningError,
    Request,
    Stack,
    VerifiedStack,
    schema,
    validate_animated_asset,
)
from .verification import verify_asset, verify_preview

__all__ = [
    "CONDITION",
    "DEPENDENCIES",
    "LIGHTS",
    "SOURCE_FIELDS",
    "TOOLS",
    "ConditioningError",
    "Request",
    "Stack",
    "VerifiedStack",
    "bind_clip",
    "pose_code",
    "read_glb",
    "samples",
    "schema",
    "validate_animated_asset",
    "verify_asset",
    "verify_preview",
    "write_glb",
]
