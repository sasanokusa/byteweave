"""ByteWeave: Tokenizer-Free 2-Stage H-Net x Gated DeltaNet / Sparse MoE x MoD x Varlen JEPA."""

from .dataset import (
    BOS_BYTE,
    EOS_BYTE,
    PAD_BYTE,
    VOCAB_SIZE,
    AsyncPinnedBytePrefetcher,
    FastMultiDomainByteDataset,
    FixedByteEvalSuite,
)
from .modeling import (
    AuxLossFreeRouterController,
    ByteWeaveBackbone,
    ByteWeaveConfig,
    ByteWeaveForCausalLM,
    PixelV4Backbone2B,
    PixelV4MoE2B,
    PixelV4MoEConfig,
)
from .muon import MuonWithAuxAdamW, split_params_for_muon

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BOS_BYTE",
    "EOS_BYTE",
    "PAD_BYTE",
    "VOCAB_SIZE",
    "ByteWeaveConfig",
    "ByteWeaveBackbone",
    "ByteWeaveForCausalLM",
    "AuxLossFreeRouterController",
    "MuonWithAuxAdamW",
    "split_params_for_muon",
    "FastMultiDomainByteDataset",
    "AsyncPinnedBytePrefetcher",
    "FixedByteEvalSuite",
    # Backward-compatible aliases
    "PixelV4MoEConfig",
    "PixelV4Backbone2B",
    "PixelV4MoE2B",
]
