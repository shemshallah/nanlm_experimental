"""Exact-interface transport replacement for the incumbent hybrid.

This module deliberately does not construct a model, train Fusion, or touch
checkpoint state. Call install_disjoint_transport(integrated) only after the
incumbent hybrid (including its trained transport365.Fusion) has been built.
The returned handle restores the original Transport object exactly.
"""
from dataclasses import dataclass

from transport365 import DisjointTransportView, Integrated


@dataclass
class TransportSwap:
    integrated: Integrated
    legacy_transport: object
    repaired_view: DisjointTransportView

    def restore_legacy(self):
        self.integrated.transport = self.legacy_transport

    def install_repaired(self):
        self.integrated.transport = self.repaired_view


def install_disjoint_transport(integrated: Integrated) -> TransportSwap:
    """Swap only Integrated.transport.read; retain every learned hybrid weight.

    The existing Integrated.forward continues to call the same trained Fusion
    with the same [B,T,3,3] retrieval feature contract. The only changed
    operation is how those features are retrieved.
    """
    if not isinstance(integrated, Integrated):
        raise TypeError("expected the incumbent transport365.Integrated instance")
    legacy = integrated.transport
    if isinstance(legacy, DisjointTransportView):
        raise ValueError("integrated model is already using repaired transport")
    if not callable(getattr(legacy, "read", None)):
        raise TypeError("incumbent transport does not expose read(x, state)")
    view = DisjointTransportView(legacy)
    integrated.transport = view
    return TransportSwap(integrated, legacy, view)
