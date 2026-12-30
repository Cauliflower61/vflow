"""Pure-PyTorch white-box models for MAGI-2 (zero diffusers dependency)."""

from .audio_vae import EarVAE, Magi2AudioVAE
from .dit import AUDIO, NUM_MODALITY, TEXT, VIDEO, Magi2Transformer
from .packing import (
    Magi2PackedSequence,
    Magi2References,
    build_packed_sequence,
    patchify_video_latents,
    sinusoidal_embedding_1d,
    unpatchify_video_latents,
)
from .vae import Magi2VideoVAE, Wan2_2_VAEModel

__all__ = [
    "AUDIO",
    "EarVAE",
    "Magi2AudioVAE",
    "Magi2PackedSequence",
    "Magi2References",
    "Magi2Transformer",
    "Magi2VideoVAE",
    "NUM_MODALITY",
    "TEXT",
    "VIDEO",
    "Wan2_2_VAEModel",
    "build_packed_sequence",
    "patchify_video_latents",
    "sinusoidal_embedding_1d",
    "unpatchify_video_latents",
]
