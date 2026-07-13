from __future__ import annotations

from typing import Any


class MetadataFilter:
    """Builder for metadata filter expressions."""

    def __init__(self) -> None:
        self._conditions: list[dict[str, Any]] = []
        self._operator: str = "$and"

    def equals(self, key: str, value: Any) -> MetadataFilter:
        self._conditions.append({key: {"$eq": value}})
        return self

    def not_equals(self, key: str, value: Any) -> MetadataFilter:
        self._conditions.append({key: {"$ne": value}})
        return self

    def greater_than(self, key: str, value: float) -> MetadataFilter:
        self._conditions.append({key: {"$gt": value}})
        return self

    def greater_than_or_equal(self, key: str, value: float) -> MetadataFilter:
        self._conditions.append({key: {"$gte": value}})
        return self

    def less_than(self, key: str, value: float) -> MetadataFilter:
        self._conditions.append({key: {"$lt": value}})
        return self

    def less_than_or_equal(self, key: str, value: float) -> MetadataFilter:
        self._conditions.append({key: {"$lte": value}})
        return self

    def in_list(self, key: str, values: list[Any]) -> MetadataFilter:
        self._conditions.append({key: {"$in": values}})
        return self

    def not_in_list(self, key: str, values: list[Any]) -> MetadataFilter:
        self._conditions.append({key: {"$nin": values}})
        return self

    def contains(self, key: str, value: str) -> MetadataFilter:
        self._conditions.append({key: {"$contains": value}})
        return self

    def page_range(self, start: int, end: int) -> MetadataFilter:
        self._conditions.append({"page": {"$gte": start}})
        self._conditions.append({"page": {"$lte": end}})
        return self

    def source(self, filename: str) -> MetadataFilter:
        self._conditions.append({"source": {"$contains": filename}})
        return self

    def build(self) -> dict[str, Any] | None:
        if not self._conditions:
            return None
        if len(self._conditions) == 1:
            return self._conditions[0]
        return {self._operator: self._conditions}

    def reset(self) -> MetadataFilter:
        self._conditions = []
        return self

    def to_chroma_filter(self) -> dict[str, Any] | None:
        return self.build()

    def to_qdrant_filter(self) -> dict[str, Any] | None:
        return self.build()


def filter_by_source(source: str) -> dict[str, Any]:
    return MetadataFilter().source(source).build() or {}


def filter_by_page(start: int, end: int) -> dict[str, Any]:
    return MetadataFilter().page_range(start, end).build() or {}
