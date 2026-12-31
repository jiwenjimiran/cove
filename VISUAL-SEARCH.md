# Exact Visual search for videos

This Windows preview builds on Cove 1.9.0. Pair it with [AI Visual 0.8.1-semantic.3](https://github.com/jiwenjimiran/AI.Extensions/releases/tag/ai-visual-semantic-v0.8.1-3), AI Core 0.8.0 or newer and a compatible text encoder. Use Videos → Visual and sort by Visual Match. Text and Visual share the same list presentation, including primary filenames, file sizes, performer data and effective tag IDs. Existing semantic embeddings work without reanalysis.

## Operation

After startup the background service reads the original 1,024-dimensional semantic video vectors from PostgreSQL. It keeps whole-video and section vectors in RAM in blocks of 1,024. The default memory budget is one quarter of the memory available to the runtime, capped at 8 GiB. Blocks are allocated as needed. Each additional 100,000 vectors needs about 391 MiB for coordinates plus bookkeeping.

Under **Settings → Server → Host & Network**, set **Visual search RAM limit (MB)**. Press Enter or click out of the field to save. A positive limit applies on the next search or background refresh. Extra blocks stay searchable at full precision in a private temporary file. Increasing the limit returns those blocks to RAM. The file closes and is deleted when it is no longer needed or Cove shuts down. Keep free space on the system temporary drive. Temporary buffers, metadata and operating system file caching are separate from the resident block budget.

The maximum is three quarters of memory available to the runtime. Set zero to disable the snapshot and use only exhaustive PostgreSQL ranking. The environment variable `Cove__VisualSearchMemoryMb` sets an initial value before there is a saved preference.

The first initialization installs a transactionally updated host revision table and triggers in PostgreSQL. The service refreshes changed hosts in the background every 30 seconds and before each RAM query. Changes committed after the query's database snapshot appear on the next query. Restarts reload the snapshot. An initial search may wait for warmup. Look for `Exact video search ready` in the Cove log.

The CPU compares the query against every eligible section and full-video vector. PostgreSQL reranks the finalists and near ties with its own cosine distance in the same repeatable-read transaction. The extension keeps its existing candidate limit, grouping and relevance cutoff. This search does not add embeddings to unanalyzed videos. It does not cache query results.

Readers with restricted access, small filters, other dimensions, missing change tracking and unavailable temporary storage use the authorized database query. It can be slower. Visual video searches have no fixed browser or ranking deadline. Changing the query still cancels the superseded request. The encoder and network infrastructure can have their own timeouts. The original asset indexes remain available for other features. No separate all-section HNSW index is needed for this search.

## Installation on an existing Windows instance

1. Back up the database, existing Cove executables and extensions, and stop Cove.
2. Extract the Windows ZIP into a separate directory. Start its instance manager with the existing data directory and database.
3. In Cove's extension installer, use the AI Visual release asset ZIP. Keep AI Core installed. Restart Cove if the extension installer requests it.
4. Confirm AI Core health, wait for RAM warmup and reload the Videos page.

For rollback, stop the preview, restore the previous extension and start the previous Cove binaries. The revision table and triggers do not change embedding contents. They can remain during rollback. No model files, credentials or personal settings are included.
