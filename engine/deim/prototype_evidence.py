"""Image-conditioned prototype evidence for query classification."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["PrototypeEvidenceHead"]


class PrototypeEvidenceHead(nn.Module):
    """Create semantic prototypes and return a residual class-logit delta."""

    def __init__(
        self,
        hidden_dim: int,
        num_classes: int,
        num_prototypes: int = 8,
        num_heads: int = 4,
        relation_dim: int = 56,
        gain_init: float = 1.0e-3,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0 or num_classes <= 0 or num_prototypes <= 0:
            raise ValueError("hidden_dim, num_classes, and num_prototypes must be positive")
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if relation_dim <= 0:
            raise ValueError("relation_dim must be positive")
        if not math.isfinite(gain_init):
            raise ValueError("gain_init must be finite")

        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.num_prototypes = int(num_prototypes)

        self.token_norm = nn.LayerNorm(hidden_dim)
        self.prototype_assignment = nn.Linear(hidden_dim, num_prototypes)
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.prototype_norm = nn.LayerNorm(hidden_dim)
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=0.0, batch_first=True
        )
        self.relation = nn.Sequential(
            nn.Linear(hidden_dim * 3, relation_dim),
            nn.SiLU(inplace=False),
            nn.Linear(relation_dim, hidden_dim),
            nn.SiLU(inplace=False),
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.class_gain = nn.Parameter(
            torch.full((num_classes,), float(gain_init))
        )

        # Break symmetry between prototype assignments.
        nn.init.xavier_uniform_(self.prototype_assignment.weight)
        nn.init.zeros_(self.prototype_assignment.bias)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def build_prototypes(
        self, memory: torch.Tensor, first_level_tokens: int
    ) -> torch.Tensor:
        """Compress only the high-resolution P4 memory into K prototypes."""

        if memory.ndim != 3 or memory.shape[-1] != self.hidden_dim:
            raise ValueError(
                "memory must have shape [batch, tokens, hidden_dim], got "
                f"{tuple(memory.shape)}"
            )
        first_level_tokens = int(first_level_tokens)
        if first_level_tokens <= 0 or first_level_tokens > memory.shape[1]:
            raise ValueError(
                f"invalid P4 token count {first_level_tokens} for {memory.shape[1]} tokens"
            )
        if first_level_tokens < self.num_prototypes:
            raise ValueError(
                "P4 must contain at least as many tokens as requested prototypes"
            )

        tokens = memory[:, :first_level_tokens]
        normalized = self.token_norm(tokens)
        assignment = self.prototype_assignment(normalized).softmax(dim=1)
        prototypes = torch.einsum("bnk,bnc->bkc", assignment, tokens)
        return prototypes

    def forward(
        self, queries: torch.Tensor, prototypes: torch.Tensor
    ) -> torch.Tensor:
        if queries.ndim != 3 or queries.shape[-1] != self.hidden_dim:
            raise ValueError(
                "queries must have shape [batch, queries, hidden_dim], got "
                f"{tuple(queries.shape)}"
            )
        if prototypes.ndim != 3 or prototypes.shape != (
            queries.shape[0],
            self.num_prototypes,
            self.hidden_dim,
        ):
            raise ValueError(
                "prototype shape mismatch: expected "
                f"({queries.shape[0]}, {self.num_prototypes}, {self.hidden_dim}), "
                f"got {tuple(prototypes.shape)}"
            )

        query = self.query_norm(queries)
        prototype = self.prototype_norm(prototypes)
        evidence, _ = self.cross_attention(
            query, prototype, prototype, need_weights=False
        )
        relation = torch.cat(
            (query, evidence, torch.abs(query - evidence)), dim=-1
        )
        evidence_logits = self.classifier(self.relation(relation))
        gain = torch.tanh(self.class_gain).view(1, 1, -1)
        return gain * evidence_logits
