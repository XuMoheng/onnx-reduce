"""Deterministic coarse-to-fine selections, including every singleton."""

from collections.abc import Iterator
from typing import TypeVar

T = TypeVar("T")


def is_coarse(size: int, total: int) -> bool:
    return size >= max(2, total // 4)


def partition_sizes(count: int) -> tuple[int, ...]:
    """Standard halving granularities from count // 2 down to 1."""
    if count <= 0:
        return ()
    if count == 1:
        return (1,)
    sizes = []
    size = count // 2
    while size >= 1:
        sizes.append(size)
        size //= 2
    return tuple(dict.fromkeys(sizes))


def search_partition_sizes(count: int) -> tuple[int, ...]:
    """Coarse-to-fine granularities; on large graphs (>64), keep coarse (>=N/8) plus singletons."""
    sizes = partition_sizes(count)
    if count <= 64:
        return sizes
    floor = max(2, count // 8)
    return tuple(size for size in sizes if size == 1 or size >= floor)


def contiguous_partitions(count: int, size: int) -> Iterator[tuple[int, ...]]:
    """Yield contiguous index chunks of at most ``size`` covering ``range(count)``."""
    for start in range(0, count, size):
        yield tuple(range(start, min(start + size, count)))


def deletion_groups(items: tuple[T, ...], *, keep_one: bool = False) -> Iterator[tuple[T, ...]]:
    """Try the largest legal selection, then balanced partitions down to singletons.

    Generators need no feedback: rejection continues the partition scan, while
    acceptance makes the engine restart on the new base. No monotonicity is assumed.
    """

    if not items or (keep_one and len(items) == 1):
        return
    if keep_one:
        # Prefer retaining the first output, but also try removing it. Otherwise
        # even the singleton fallback would miss a required reduction.
        yield items[:-1]
        yield items[1:]
    else:
        yield items
    partitions = [items]
    while any(len(group) > 1 for group in partitions):
        next_partitions = []
        for group in partitions:
            if len(group) <= 1:
                continue
            middle = len(group) // 2
            for part in (group[:middle], group[middle:]):
                next_partitions.append(part)
                # The leading output batch above can equal a partition for n=2/3.
                if keep_one and part in (items[:-1], items[1:]):
                    continue
                yield part
        partitions = next_partitions
