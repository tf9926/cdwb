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
    tensors_cpu: Tuple[torch.Tensor, ...]
    nbytes: int
    d2h_event: Optional[torch.cuda.Event] = None

    @property
    def k_cpu(self) -> torch.Tensor:
        return self.tensors_cpu[0]

    @property
    def v_cpu(self) -> torch.Tensor:
        return self.tensors_cpu[1]


@dataclass
class _PrefetchedEntry:
    tensors_dev: Tuple[torch.Tensor, ...]
    h2d_event: Optional[torch.cuda.Event] = None

    @property
    def k_dev(self) -> torch.Tensor:
        return self.tensors_dev[0]

    @property
    def v_dev(self) -> torch.Tensor:
        return self.tensors_dev[1]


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

    def fetch_tensors(self, auto_prefetch_prev: bool = True) -> Tuple[torch.Tensor, ...]:
        if self._consumed:
            raise RuntimeError(
                f"Offload handle {self.handle} was already consumed by an earlier backward pass "
                "(retain_graph=True is not supported with stream_cpu offloading)."
            )
        self._consumed = True
        return self.prefetcher.fetch_tensors(self.handle, auto_prefetch_prev=auto_prefetch_prev)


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

    def offload_tensors_lease(self, tensors: Tuple[torch.Tensor, ...]) -> OffloadLease:
        """Offload an arbitrary tuple of detached tensors and return a GC-bound `OffloadLease`."""
        handle = self.offload_tensors(tensors)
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

    def offload_tensors(self, tensors: Tuple[torch.Tensor, ...]) -> int:
        """Offload a tuple of detached tensors to host memory and return a unique handle."""
        handle = self._next_handle
        self._next_handle += 1
        self._order.append(handle)
        self.num_offloads += 1

        nbytes = sum(t.numel() * t.element_size() for t in tensors)

        if not self.enabled:
            self._prefetched[handle] = _PrefetchedEntry(
                tensors_dev=tuple(t.detach() for t in tensors), h2d_event=None
            )
            return handle

        if self._is_cuda and self._d2h_stream is not None:
            compute_done = torch.cuda.Event()
            compute_done.record(torch.cuda.current_stream(self.device))
            cpu_list: list[torch.Tensor] = []
            with torch.cuda.stream(self._d2h_stream):
                self._d2h_stream.wait_event(compute_done)
                for t in tensors:
                    t_cpu = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True)
                    t_cpu.copy_(t, non_blocking=True)
                    t.record_stream(self._d2h_stream)
                    cpu_list.append(t_cpu)
                d2h_done = torch.cuda.Event()
                d2h_done.record(self._d2h_stream)
            self._offloaded[handle] = _OffloadedEntry(
                tensors_cpu=tuple(cpu_list), nbytes=nbytes, d2h_event=d2h_done
            )
        else:
            self._offloaded[handle] = _OffloadedEntry(
                tensors_cpu=tuple(t.detach().to("cpu") for t in tensors),
                nbytes=nbytes,
                d2h_event=None,
            )
        return handle

    def offload(self, k_inact: torch.Tensor, v_inact: torch.Tensor) -> int:
        """Offload detached inactive KV to host memory and return a unique invocation handle."""
        return self.offload_tensors((k_inact, v_inact))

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
                dev_tensors = tuple(
                    t_cpu.to(device=self.device, non_blocking=True) for t_cpu in entry.tensors_cpu
                )
                h2d_done = torch.cuda.Event()
                h2d_done.record(self._h2d_stream)
            self._prefetched[handle] = _PrefetchedEntry(tensors_dev=dev_tensors, h2d_event=h2d_done)
        else:
            self._prefetched[handle] = _PrefetchedEntry(
                tensors_dev=tuple(t_cpu.to(device=self.device) for t_cpu in entry.tensors_cpu),
                h2d_event=None,
            )
        return True

    def fetch_tensors(self, handle: int, auto_prefetch_prev: bool = True) -> Tuple[torch.Tensor, ...]:
        """Retrieve offloaded tensor tuple on `self.device`, release host storage, and optionally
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
                for t in pref.tensors_dev:
                    t.record_stream(cur)
            dev_tensors = pref.tensors_dev
        elif handle in self._offloaded:
            entry = self._offloaded.pop(handle)
            self.num_sync_fetches += 1
            if self._is_cuda and entry.d2h_event is not None:
                torch.cuda.current_stream(self.device).wait_event(entry.d2h_event)
            dev_tensors = tuple(
                t_cpu.to(device=self.device, non_blocking=self._is_cuda) for t_cpu in entry.tensors_cpu
            )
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

        return dev_tensors

    def fetch(self, handle: int, auto_prefetch_prev: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """Retrieve `(k_inact, v_inact)` on `self.device`, release host storage, and optionally
        prefetch the immediately preceding active handle in LIFO order.
        """
        tensors = self.fetch_tensors(handle, auto_prefetch_prev=auto_prefetch_prev)
        return tensors[0], tensors[1]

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
