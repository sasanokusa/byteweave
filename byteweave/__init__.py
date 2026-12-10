"""ByteWeave: Tokenizer-Free 2-Stage H-Net x Gated DeltaNet / Sparse MoE x MoD x Varlen JEPA."""

from .dataset import (
    BOS_BYTE,
    EOS_BYTE,
    PAD_BYTE,
    VOCAB_SIZE,
    AsyncPinnedBytePrefetcher,
    FastMultiDomainByteDataset,
    FixedByteEvalSuite,
    build_subdoc_cu_seqlens,
)
from .modeling import (
    AuxLossFreeRouterController,
    ByteWeaveBackbone,
    ByteWeaveConfig,
    ByteWeaveForCausalLM,
    ByteWeaveIncrementalCache,
    PixelV4Backbone2B,
    PixelV4MoE2B,
    PixelV4MoEConfig,
    get_utf8_dfa_tables,
)
from .muon import (
    MuonWithAuxAdamW,
    SRGradAccumulator,
    compute_grad_norm_and_scale,
    split_params_for_muon,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "BOS_BYTE",
    "EOS_BYTE",
    "PAD_BYTE",
    "VOCAB_SIZE",
    "ByteWeaveConfig",
    "ByteWeaveBackbone",
    "ByteWeaveForCausalLM",
    "ByteWeaveIncrementalCache",
    "AuxLossFreeRouterController",
    "get_utf8_dfa_tables",
    "MuonWithAuxAdamW",
    "SRGradAccumulator",
    "compute_grad_norm_and_scale",
    "split_params_for_muon",
    "FastMultiDomainByteDataset",
    "AsyncPinnedBytePrefetcher",
    "FixedByteEvalSuite",
    "build_subdoc_cu_seqlens",
    # Backward-compatible aliases
    "PixelV4MoEConfig",
    "PixelV4Backbone2B",
    "PixelV4MoE2B",
]
