from dataclasses import dataclass, field
from typing import Any, Optional
import torch


@dataclass
class Client:
    """One factory. Everything in here stays inside the factory; only model updates are communicated."""
    name: str
    Xtr: torch.Tensor
    ytr: torch.Tensor
    Xva: Optional[torch.Tensor] = None      # validation (used only for locally choosing a decision threshold)
    yva: Optional[torch.Tensor] = None
    Xte: Optional[torch.Tensor] = None      # local test set
    yte: Optional[torch.Tensor] = None
    kg: Any = None                          # local knowledge graph
    extra: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.Xtr)
