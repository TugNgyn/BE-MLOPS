"""Bound the number of values sent in dynamically constructed SQL predicates."""
from collections.abc import Iterable, Iterator
from itertools import islice
from typing import TypeVar

T = TypeVar("T")
QUERY_BATCH_SIZE = 500


def batches(values: Iterable[T]) -> Iterator[list[T]]:
    iterator = iter(values)
    while batch := list(islice(iterator, QUERY_BATCH_SIZE)):
        yield batch
