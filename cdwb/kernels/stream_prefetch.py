"""Async double-buffered host offload and reverse-order prefetch manager for `stream_cpu` mode.

Each forward offload returns a unique integer handle so multiple concurrent or back-to-back
forward passes never overwrite each other's saved inactive KV tensors. On CUDA, transfers run
on dedicated D2H/H2D streams with explicit event synchronization and `record_stream` lifetime
tracking; on CPU, the same handle lifecycle runs synchronously for testing.

Note: Offloaded buffers are consumed once during backward (first-order autograd only;
`retain_graph=True` across a second backward pass is not supported and raises `RuntimeError`).
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch


@dataclass
class _OffloadedEntry:
    k_cpu: torch.Tensor
    v_cpu: torch.Tensor
    nbytes: int
    d2h_event: Optional[torch.cuda.Event] = None


@dataclass
class _PrefetchedEntry:
    k_dev: torch.Tensor
    v_dev: torch.Tensor
    h2d_event: Optional[torch.cuda.Event] = None


class OffloadLease:
    """Graph-scoped lease owning one prefetcher handle; releases buffers and metadata on GC."""

    def __init__(self, prefetcher: "CDWBStreamPrefetcher", handle: int) -> None:
        self.prefetcher = prefetcher
        self.handle = handle
        self._consumed: bool = False
        self._finalizer = weakref.finalize(self, prefetcher.release, handle)

    def fetch(self, auto_prefetch_prev: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._consumed:
            raise RuntimeError(
                f"Offload handle {self.handle} was already consumed by an earlier backward pass "
                "(retain_graph=True is not supported with stream_cpu offloading)."
            )
        self._consumed = True
        return self.prefetcher.fetch(self.handle, auto_prefetch_prev=auto_prefetch_prev)


class CDWBStreamPrefetcher:
    """Handle-keyed async D2H offload and bounded LIFO H2D prefetcher for detached inactive KV."""

    def __init__(
        self,
        device: torch.device,
        enabled: bool = True,
        max_prefetched: int = 1,
    ) -> None:
        if max_prefetched < 1:
            raise ValueError(f"max_prefetched must be >= 1, got {max_prefetched}")
        self.device = device
        self.enabled = bool(enabled)
        self.max_prefetched = int(max_prefetched)
        self._is_cuda = self.enabled and device.type == "cuda" and torch.cuda.is_available()

        self._d2h_stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream(device=device) if self._is_cuda else None
        )
        self._h2d_stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream(device=device) if self._is_cuda else None
        )

        self._next_handle: int = 0
        self._offloaded: Dict[int, _OffloadedEntry] = {}
        self._prefetched: Dict[int, _PrefetchedEntry] = {}
        self._order: list[int] = []

        # Telemetry counters
        self.num_offloads: int = 0
        self.num_prefetch_hits: int = 0
        self.num_sync_fetches: int = 0

    def offload_lease(self, k_inact: torch.Tensor, v_inact: torch.Tensor) -> OffloadLease:
        """Offload detached inactive KV and return a GC-bound `OffloadLease`."""
        handle = self.offload(k_inact, v_inact)
        return OffloadLease(self, handle)

    def release(self, handle: int) -> None:
        """Release any unconsumed host/device buffers for `handle` (e.g., on lease GC)."""
        self._offloaded.pop(handle, None)
        self._prefetched.pop(handle, None)
        if handle in self._order:
            self._order.remove(handle)

    @property
    def current_host_bytes(self) -> int:
        """Total bytes currently held in offloaded CPU buffers owned by this prefetcher."""
        return sum(entry.nbytes for entry in self._offloaded.values())

    def offload(self, k_inact: torch.Tensor, v_inact: torch.Tensor) -> int:
        """Offload detached inactive KV to host memory and return a unique invocation handle."""
        handle = self._next_handle
        self._next_handle += 1
        self._order.append(handle)
        self.num_offloads += 1

        nbytes = (
            k_inact.numel() * k_inact.element_size() + v_inact.numel() * v_inact.element_size()
        )

        if not self.enabled:
            # Disabled mode: keep tensors on their original device with no async transfer.
            self._prefetched[handle] = _PrefetchedEntry(
                k_dev=k_inact.detach(), v_dev=v_inact.detach(), h2d_event=None
            )
            return handle

        if self._is_cuda and self._d2h_stream is not None:
            compute_done = torch.cuda.Event()
            compute_done.record(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self._d2h_stream):
                self._d2h_stream.wait_event(compute_done)
                k_cpu = torch.empty(k_inact.shape, dtype=k_inact.dtype, device="cpu", pin_memory=True)
                v_cpu = torch.empty(v_inact.shape, dtype=v_inact.dtype, device="cpu", pin_memory=True)
                k_cpu.copy_(k_inact, non_blocking=True)
                v_cpu.copy_(v_inact, non_blocking=True)
                k_inact.record_stream(self._d2h_stream)
                v_inact.record_stream(self._d2h_stream)
                d2h_done = torch.cuda.Event()
                d2h_done.record(self._d2h_stream)
            self._offloaded[handle] = _OffloadedEntry(
                k_cpu=k_cpu, v_cpu=v_cpu, nbytes=nbytes, d2h_event=d2h_done
            )
        else:
            self._offloaded[handle] = _OffloadedEntry(
                k_cpu=k_inact.detach().to("cpu"),
                v_cpu=v_inact.detach().to("cpu"),
                nbytes=nbytes,
                d2h_event=None,
            )
        return handle

    def prefetch(self, handle: int) -> bool:
        """Start an async H2D prefetch for `handle`, enforcing `max_prefetched` residency bound."""
        if not self.enabled or handle in self._prefetched or handle not in self._offloaded:
            return False

        # Evict oldest speculative GPU copies if residency cap would be exceeded (host copy stays intact).
        while len(self._prefetched) >= self.max_prefetched:
            oldest_handle = next(iter(self._prefetched))
            self._prefetched.pop(oldest_handle, None)

        entry = self._offloaded[handle]
        if self._is_cuda and self._h2d_stream is not None:
            with torch.cuda.stream(self._h2d_stream):
                if entry.d2h_event is not None:
                    self._h2d_stream.wait_event(entry.d2h_event)
                k_dev = entry.k_cpu.to(device=self.device, non_blocking=True)
                v_dev = entry.v_cpu.to(device=self.device, non_blocking=True)
                h2d_done = torch.cuda.Event()
                h2d_done.record(self._h2d_stream)
            self._prefetched[handle] = _PrefetchedEntry(k_dev=k_dev, v_dev=v_dev, h2d_event=h2d_done)
        else:
            self._prefetched[handle] = _PrefetchedEntry(
                k_dev=entry.k_cpu.to(device=self.device),
                v_dev=entry.v_cpu.to(device=self.device),
                h2d_event=None,
            )
        return True

    def fetch(self, handle: int, auto_prefetch_prev: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """Retrieve `(k_inact, v_inact)` on `self.device`, release host storage, and optionally
        prefetch the immediately preceding active handle in LIFO order.
        """
        if handle in self._prefetched:
            pref = self._prefetched.pop(handle)
            self._offloaded.pop(handle, None)
            if self.enabled:
                self.num_prefetch_hits += 1
            else:
                self.num_sync_fetches += 1
            if self._is_cuda and pref.h2d_event is not None:
                cur = torch.cuda.current_stream(self.device)
                cur.wait_event(pref.h2d_event)
                pref.k_dev.record_stream(cur)
                pref.v_dev.record_stream(cur)
            k_dev, v_dev = pref.k_dev, pref.v_dev
        elif handle in self._offloaded:
            entry = self._offloaded.pop(handle)
            self.num_sync_fetches += 1
            if self._is_cuda and entry.d2h_event is not None:
                torch.cuda.current_stream(self.device).wait_event(entry.d2h_event)
            k_dev = entry.k_cpu.to(device=self.device, non_blocking=self._is_cuda)
            v_dev = entry.v_cpu.to(device=self.device, non_blocking=self._is_cuda)
        elif 0 <= handle < self._next_handle:
            raise RuntimeError(
                f"Offload handle {handle} was already consumed or released "
                "(retain_graph=True is not supported with stream_cpu offloading)."
            )
        else:
            raise KeyError(f"Offload handle {handle} was not registered with this prefetcher.")

        prev_handle = self._find_and_prune_prev(handle)
        if auto_prefetch_prev and self.enabled and prev_handle is not None:
            self.prefetch(prev_handle)

        return k_dev, v_dev

    def _find_and_prune_prev(self, handle: int) -> Optional[int]:
        """Find the previous unconsumed handle in LIFO order and prune completed entries."""
        prev_cand: Optional[int] = None
        if handle in self._order:
            idx = self._order.index(handle)
            for i in range(idx - 1, -1, -1):
                cand = self._order[i]
                if cand in self._offloaded and cand not in self._prefetched:
                    prev_cand = cand
                    break
            self._order.pop(idx)
        return prev_cand

    def clear(self) -> None:
        """Release all remaining host/device buffers and reset order tracking."""
        self._offloaded.clear()
        self._prefetched.clear()
        self._order.clear()
