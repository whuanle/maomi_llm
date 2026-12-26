# Maomi.LLM.Runtime.BM25

Depends only on `Maomi.LLM.Runtime`. BM25 retrieval, multilingual tokenization and persistence. Jieba resources and original MIT notice are retained.

## Concurrent searches over a fixed version

```csharp
using Maomi.LLM.Runtime.BM25;

var index = new Bm25Index();
index.AddText("handbook", "Travel expenses need a receipt.");
var published = index.CreateSearchSnapshot();
var hits = published.Search("receipt");

index.AddText("handbook", "Travel expenses need an invoice.");
var next = index.CreateSearchSnapshot();
System.Threading.Interlocked.Exchange(ref published, next);
var freshHits = System.Threading.Volatile.Read(ref published).Search("invoice");
```

Use `index.Search` when updates must be visible immediately. A search snapshot keeps the captured documents and term scores until you replace it. Publish from a single writer and reserve memory for overlapping versions. Existing readers can finish on the old version, which becomes collectible after its last reference is released. Custom tokenizers are shared and must remain immutable and thread-safe. For persistence, save the mutable index and create a fresh search snapshot after loading.
