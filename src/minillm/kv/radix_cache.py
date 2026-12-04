"""Radix-tree prefix cache: token prefixes -> KV blocks, shared across requests.

Granularity is one KV block: the tree stores token sequences cut into *chunks* of
`block_size` tokens, each chunk backed by one block. Only full blocks are cached, and a
sequence only ever appends into blocks it owns alone, so shared blocks are read-only and
no copy-on-write is needed.

Structure: each node holds a run of chunks (`key`) and their blocks (`blocks`);
children are indexed by their first chunk. Runs are compressed (a radix tree): a node is
split only when two sequences diverge partway through it.

Ownership: the cache holds one reference on every block in the tree (via BlockManager
ref counts); every sequence using a cached block holds another. A leaf whose blocks have
ref count 1 is used by nobody and can be evicted (LRU by last access).
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

from minillm.kv.block_manager import BlockManager

Chunk = tuple[int, ...]


@dataclass(eq=False)
class Node:
    key: list[Chunk] = field(default_factory=list)
    blocks: list[int] = field(default_factory=list)
    children: dict[Chunk, Node] = field(default_factory=dict)
    parent: Node | None = None
    last_access: int = 0


class RadixCache:
    def __init__(self, blocks: BlockManager) -> None:
        self.bm = blocks
        self.block_size = blocks.block_size
        self.root = Node()
        self._clock = itertools.count(1)  # logical time for LRU
        self.num_cached_blocks = 0
        self.num_evicted_blocks = 0  # lifetime total, for stats

    def _chunks(self, tokens: list[int]) -> list[Chunk]:
        bs = self.block_size
        return [tuple(tokens[i : i + bs]) for i in range(0, len(tokens) - bs + 1, bs)]

    # --- lookup ------------------------------------------------------------------------

    def match(self, tokens: list[int]) -> list[int]:
        """Blocks holding the longest cached prefix of `tokens` (whole chunks only).

        The caller must incref the returned blocks before anything can be evicted.
        """
        chunks = self._chunks(tokens)
        node, i, out = self.root, 0, []
        now = next(self._clock)
        while i < len(chunks) and (child := node.children.get(chunks[i])) is not None:
            k = _common_prefix(child.key, chunks[i:])
            out += child.blocks[:k]
            child.last_access = now
            if k < len(child.key):
                break
            node, i = child, i + k
        return out

    # --- update ------------------------------------------------------------------------

    def insert(self, tokens: list[int], blocks: list[int]) -> None:
        """Record that `blocks` hold the KV of `tokens` (len(tokens) == len(blocks) * bs).

        Chunks already in the tree keep the tree's block (the caller's duplicate is simply
        released by the caller). New chunks adopt the caller's blocks (+1 ref each).
        """
        chunks = self._chunks(tokens)
        assert len(chunks) == len(blocks) and len(tokens) == len(blocks) * self.block_size
        node, i = self.root, 0
        now = next(self._clock)
        while i < len(chunks):
            child = node.children.get(chunks[i])
            if child is None:
                new = Node(chunks[i:], list(blocks[i:]), parent=node, last_access=now)
                for b in new.blocks:
                    self.bm.incref(b)
                self.num_cached_blocks += len(new.blocks)
                node.children[chunks[i]] = new
                return
            k = _common_prefix(child.key, chunks[i:])
            if k < len(child.key):
                child = self._split(child, k)
            child.last_access = now
            node, i = child, i + k

    def _split(self, node: Node, k: int) -> Node:
        """Split `node` after its first k chunks; return the new upper half."""
        assert node.parent is not None
        upper = Node(
            node.key[:k], node.blocks[:k], parent=node.parent, last_access=node.last_access
        )
        node.parent.children[upper.key[0]] = upper
        node.key, node.blocks, node.parent = node.key[k:], node.blocks[k:], upper
        upper.children[node.key[0]] = node
        return upper

    # --- eviction ----------------------------------------------------------------------

    def _evictable(self, node: Node) -> bool:
        return (
            node is not self.root
            and not node.children
            and all(self.bm.ref_counts[b] == 1 for b in node.blocks)
        )

    def evict(self, num_blocks: int) -> int:
        """Free at least `num_blocks` blocks if possible, least recently used leaves first.
        Returns the number of blocks freed (whole leaves are evicted, so may exceed)."""
        heap = [(n.last_access, id(n), n) for n in self._nodes() if self._evictable(n)]
        heapq.heapify(heap)
        freed = 0
        while freed < num_blocks and heap:
            _, _, node = heapq.heappop(heap)
            parent = node.parent
            assert parent is not None
            del parent.children[node.key[0]]
            for b in node.blocks:
                self.bm.decref(b)  # ref count 1 -> 0: back to the free list
            freed += len(node.blocks)
            self.num_cached_blocks -= len(node.blocks)
            self.num_evicted_blocks += len(node.blocks)
            if self._evictable(parent):  # parent just became an unused leaf
                heapq.heappush(heap, (parent.last_access, id(parent), parent))
        return freed

    def evict_all(self) -> int:
        return self.evict(self.bm.num_blocks)

    def _nodes(self):
        stack = [self.root]
        while stack:
            n = stack.pop()
            yield n
            stack.extend(n.children.values())


def _common_prefix(a: list[Chunk], b: list[Chunk]) -> int:
    k = 0
    while k < len(a) and k < len(b) and a[k] == b[k]:
        k += 1
    return k
