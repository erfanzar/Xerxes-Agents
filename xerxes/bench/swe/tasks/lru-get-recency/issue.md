LruCache in src/lru.ts evicts the wrong entry: reading a key with get() does not count as a use, so a recently read key can be evicted before an untouched one. Fix it so reads refresh recency.
