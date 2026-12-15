"""Exact-interface transport replacement for the incumbent hybrid.

This module deliberately does not construct a model, train Fusion, or touch
checkpoint state. Call install_disjoint_transport(integrated) only after the
incumbent hybrid (including its trained transport365.Fusion) has been built.
The returned handle restores the original Transport object exactly.
"""
from dataclasses import dataclass

from transport365 import (HybridDisjointTransportView,
                           HybridParallelDisjointTransportView, Integrated)


@dataclass
class TransportSwap:
    integrated: Integrated
    legacy_transport: object
    repaired_view: HybridDisjointTransportView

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
    if isinstance(legacy, HybridDisjointTransportView):
        raise ValueError("integrated model is already using repaired transport")
    if not callable(getattr(legacy, "read", None)):
        raise TypeError("incumbent transport does not expose read(x, state)")
    view = HybridDisjointTransportView(legacy)
    integrated.transport = view
    return TransportSwap(integrated, legacy, view)


def compare_transport_views(integrated: Integrated, evaluate):
    """Run one caller-supplied panel evaluator under both retrieval laws.

    The evaluator must reset its recurrent evaluation state for each call.
    Its learned model/Fusion/checkpoint objects are shared and never modified.
    The legacy transport is restored even if the repaired evaluation raises.
    """
    legacy_result = evaluate()
    swap = install_disjoint_transport(integrated)
    try:
        repaired_result = evaluate()
    finally:
        swap.restore_legacy()
    return {"legacy": legacy_result, "repaired": repaired_result}


@dataclass
class ParallelTransportInstall:
    integrated: Integrated
    legacy_transport: object
    parallel_view: HybridParallelDisjointTransportView

    def restore_legacy(self):
        self.integrated.transport = self.legacy_transport


def install_parallel_disjoint_transport(
    integrated: Integrated, before_start=None, seed_history=None,
    positions_are_source_offsets=False
) -> ParallelTransportInstall:
    """Expose repaired shells without changing a single incumbent Fusion input.

    before_start is the absolute raw-byte offset of the first bit in the
    calibration/evaluation stream when it overlaps the indexed corpus.
    If the index is a strict prefix ending immediately before calibration,
    leave it None; every indexed byte is then historical. Mere disjointness
    is insufficient if the index also contains a later suffix. When using a
    source-coordinate cutoff, positions_are_source_offsets must be explicitly
    true; never use source offsets against concatenated/compressed index positions.
    The view advances its byte clock across chunks.
    """
    if not isinstance(integrated, Integrated):
        raise TypeError("expected the incumbent transport365.Integrated instance")
    legacy = integrated.transport
    if isinstance(legacy, (HybridDisjointTransportView, HybridParallelDisjointTransportView)):
        raise ValueError("integrated model already has a repaired transport view")
    if not callable(getattr(legacy, "read", None)) or not callable(
        getattr(legacy, "read_disjoint", None)
    ):
        raise TypeError("transport must expose read and read_disjoint")
    view = HybridParallelDisjointTransportView(
        legacy, before_start=before_start, seed_history=seed_history,
        positions_are_source_offsets=positions_are_source_offsets,
    )
    integrated.transport = view
    return ParallelTransportInstall(integrated, legacy, view)
