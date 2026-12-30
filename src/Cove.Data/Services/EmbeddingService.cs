using Cove.Core.Entities;
using Cove.Core.Interfaces;
using Cove.Plugins;
using Microsoft.EntityFrameworkCore;
using Pgvector;
using Pgvector.EntityFrameworkCore;

namespace Cove.Data.Services;

public sealed class EmbeddingService(
    CoveContext db,
    IEnumerable<ITextEncoder> encoders,
    IExtensionServiceExchange? serviceExchange = null) : IEmbeddingService, ITextEncoderRegistry
{
    // Text encoders arrive from two places: host registrations resolved through DI (the `encoders`
    // enumerable) and extension-published encoders surfaced through the cross-extension service
    // exchange. Since the extensions-runtime redesign each extension lives in its own isolated
    // container, so an encoder registered by one extension (e.g. AI.Core's semantic text encoder) is
    // NOT visible through the injected enumerable when this registry is resolved inside a *different*
    // extension's container (e.g. AI.Visual running a semantic search). We therefore resolve live on
    // each call and merge the exchange-published encoders in — mirroring
    // FacesController.ActiveSuggesters(). Without the exchange leg, visual semantic search resolves no
    // encoder for "semantic.v1" and the query is never sent to nsfw_ai_server.
    private readonly IEnumerable<ITextEncoder> _encoders = encoders;
    private readonly IExtensionServiceExchange? _serviceExchange = serviceExchange;

    public ITextEncoder? Resolve(string kindFamily)
    {
        if (string.IsNullOrWhiteSpace(kindFamily))
            return null;

        foreach (var encoder in _encoders)
        {
            if (string.Equals(encoder.KindFamily, kindFamily, StringComparison.OrdinalIgnoreCase))
                return encoder;
        }

        foreach (var encoder in _serviceExchange?.GetAll<ITextEncoder>() ?? [])
        {
            if (string.Equals(encoder.KindFamily, kindFamily, StringComparison.OrdinalIgnoreCase))
                return encoder;
        }

        return null;
    }

    public async Task<IReadOnlyList<EmbeddingSearchResult>> KnnAsync(
        Vector query,
        int k,
        EmbeddingSearchOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(query);
        if (k <= 0)
            return [];

        options ??= new EmbeddingSearchOptions();
        if (options.AllowedHostIds is { Length: 0 })
            return [];
        var dimensions = query.ToArray().Length;

        var embeddings = ApplyFilters(db.Embeddings.AsNoTracking(), options)
            .Where(embedding => embedding.Dim == dimensions);

        var postgres = db.Database.IsNpgsql();
        var unrestricted = db.CanUseUnfilteredEmbeddingAnn(options.HostType);
        if (postgres && options.RankOnly)
        {
            if (unrestricted && options.HostType == EmbeddingHostType.Video
                && options.KindFamily == EmbeddingKinds.VisualSemanticFamily
                && options.Modality == EmbeddingModality.Visual && options.SectionIndex == null
                && options.HostId == null && options.ExcludeHostId == null
                && dimensions is > 0 and <= EmbeddingAnnIndexReconciler.MaxIndexedDimensions
                && (options.AllowedHostIds == null || options.AllowedHostIds.Length > 128))
            {
                var ranks = await TryVideoRanksAsync(query, k, dimensions, options, cancellationToken);
                if (ranks != null)
                    return ranks;
            }

            // Keep all EF authorization predicates for restricted readers. Small host sets can
            // use the host B-tree directly. Never load the entire vector collection into .NET.
            var exact = await embeddings
                .Select(e => new RankRow
                {
                    HostType = e.HostType, HostId = e.HostId, SectionIndex = e.SectionIndex,
                    Distance = e.Vector.CosineDistance(query)
                })
                .OrderBy(e => e.Distance).ThenBy(e => e.HostId).ThenBy(e => e.SectionIndex)
                .Take(k).ToListAsync(cancellationToken);
            return ToRanks(exact);
        }

        if (postgres && unrestricted)
        {
            try
            {
                return await NpgsqlKnnAsync(query, k, options, dimensions, cancellationToken);
            }
            catch (Exception) when (!cancellationToken.IsCancellationRequested)
            {
                // Safety net: any issue with the cast/index path → the proven pgvector EF path (correct,
                // just without the ANN index).
                var ranked = await embeddings
                    .OrderBy(embedding => embedding.Vector.CosineDistance(query))
                    .Take(k)
                    .Select(embedding => new { Embedding = embedding, Distance = embedding.Vector.CosineDistance(query) })
                    .ToListAsync(cancellationToken);

                return ranked
                    .Select(item => new EmbeddingSearchResult(item.Embedding, SanitizeDistance((float)item.Distance)))
                    .ToList();
            }
        }

        var candidates = await embeddings.ToListAsync(cancellationToken);
        return candidates
            .Select(embedding => new EmbeddingSearchResult(embedding, SanitizeDistance(ComputeCosineDistance(embedding.Vector, query))))
            .OrderBy(result => result.Distance)
            .Take(k)
            .ToList();
    }

    private sealed class RankRow
    {
        public EmbeddingHostType HostType { get; set; }
        public int HostId { get; set; }
        public int SectionIndex { get; set; }
        public double Distance { get; set; }
    }

    private static List<EmbeddingSearchResult> ToRanks(IEnumerable<RankRow> rows)
        => rows.Select(row => new EmbeddingSearchResult(new Embedding
        {
            HostType = row.HostType, HostId = row.HostId, SectionIndex = row.SectionIndex
        }, SanitizeDistance((float)row.Distance))).ToList();

    private async Task<IReadOnlyList<EmbeddingSearchResult>?> TryVideoRanksAsync(
        Vector query, int k, int dim, EmbeddingSearchOptions options, CancellationToken ct)
    {
        var indexName = "public." + EmbeddingAnnIndexReconciler.VideoIndexName(dim);
        var ready = await db.Database.SqlQuery<bool>(
            $"SELECT EXISTS(SELECT 1 FROM pg_index WHERE indexrelid = to_regclass({indexName}) AND indisvalid AND indisready) AS \"Value\"")
            .SingleAsync(ct);
        if (!ready)
            return null;

        // The predicate constants must match the partial index. All caller-supplied filters
        // are parameters. Only a bounded shortlist needs to read the full-precision vectors.
        var args = new List<object> { query };
        var predicates = new List<string>();
        void Filter(string column, object value)
        {
            predicates.Add($"\"{column}\" = {{{args.Count}}}");
            args.Add(value);
        }
        if (!string.IsNullOrWhiteSpace(options.Kind)) Filter("Kind", options.Kind);
        if (!string.IsNullOrWhiteSpace(options.SourceKey)) Filter("SourceKey", options.SourceKey);
        if (options.IsSemantic.HasValue) Filter("IsSemantic", options.IsSemantic.Value);
        if (options.AllowedHostIds is { } allowed)
        {
            predicates.Add($"\"HostId\" = ANY({{{args.Count}}})");
            args.Add(allowed);
        }
        var extra = predicates.Count == 0 ? "" : "AND " + string.Join(" AND ", predicates);
        // Iterative scans can discover closer sections *after* the first ef_search window.
        // Rerank a bounded surplus before truncating, without sending those extra rows to the caller.
        var candidateLimit = (long)k + Math.Min(1250L, k + (long)k / 4);
        var sql = $$"""
            WITH candidates AS MATERIALIZED (
                SELECT "HostType", "HostId", "SectionIndex", "Vector"
                FROM public.embeddings
                WHERE "Modality" = 1 AND "KindFamily" = 'semantic.v1'
                  AND "HostType" = 1 AND "Dim" = {{dim}} {{extra}}
                ORDER BY "Vector"::halfvec({{dim}}) <=> {0}::halfvec({{dim}})
                LIMIT {{candidateLimit}}
            )
            SELECT "HostType", "HostId", "SectionIndex", "Vector" <=> {0} AS "Distance"
            FROM candidates ORDER BY "Distance", "HostId", "SectionIndex"
            LIMIT {{k}}
            """;
        return await db.Database.CreateExecutionStrategy().ExecuteAsync(async () =>
        {
            await using var transaction = await db.Database.BeginTransactionAsync(ct);
            var depth = Math.Clamp(k, 100, 1000).ToString(System.Globalization.CultureInfo.InvariantCulture);
            await db.Database.ExecuteSqlInterpolatedAsync(
                $"SELECT set_config('hnsw.ef_search', {depth}, true)", ct);
            // Relaxed scans can continue beyond ef_search and through filters. The outer query
            // orders the survivors by the original vectors, including deterministic tie breaks.
            await db.Database.ExecuteSqlRawAsync(
                "SET LOCAL hnsw.iterative_scan = relaxed_order; SET LOCAL hnsw.scan_mem_multiplier = 4; SET LOCAL hnsw.max_scan_tuples = 60000", ct);
            var rows = await db.Database.SqlQueryRaw<RankRow>(sql, args.ToArray()).ToListAsync(ct);
            await transaction.CommitAsync(ct);
            return ToRanks(rows);
        });
    }

    // KNN via raw SQL with an explicit vector(N) cast on both column and parameter, so the planner can
    // use a matching partial HNSW index (the Vector column is untyped, so EF's "Vector" <=> q can't).
    // ef_search is set per query (transaction-scoped) to cover the requested k plus the host-type/section
    // post-filter. Returns identical results to the EF path; just much faster when an index matches.
    private async Task<IReadOnlyList<EmbeddingSearchResult>> NpgsqlKnnAsync(
        Vector query, int k, EmbeddingSearchOptions options, int dimensions, CancellationToken cancellationToken)
    {
        var conditions = new List<string> { $"\"Dim\" = {dimensions}" };
        var args = new List<object> { query }; // {0} is the query vector
        void Add(string column, object value)
        {
            conditions.Add($"\"{column}\" = {{{args.Count}}}");
            args.Add(value);
        }

        if (options.HostType.HasValue) Add("HostType", (int)options.HostType.Value);
        if (options.HostId.HasValue) Add("HostId", options.HostId.Value);
        if (options.AllowedHostIds is { } allowed)
        {
            conditions.Add($"\"HostId\" = ANY({{{args.Count}}})");
            args.Add(allowed);
        }
        if (options.ExcludeHostId is int excluded)
        {
            conditions.Add($"\"HostId\" <> {{{args.Count}}}");
            args.Add(excluded);
        }
        if (!string.IsNullOrWhiteSpace(options.Kind)) Add("Kind", options.Kind!);
        if (options.IsSemantic.HasValue) Add("IsSemantic", options.IsSemantic.Value);
        if (!string.IsNullOrWhiteSpace(options.SourceKey)) Add("SourceKey", options.SourceKey!);

        // Modality, KindFamily and SectionIndex, like "Dim" above, are predicate columns of the partial
        // HNSW ANN indexes (see EmbeddingAnnIndexReconciler). They MUST be emitted as SQL literals, not parameters:
        // Postgres only uses a partial index when it can prove, at plan time, that the query predicate
        // implies the index predicate — which it cannot do against a parameter (@p). Parameterizing
        // these silently defeated the index and made this KNN fall back to a full sequential scan +
        // exact sort, which times out on a large embeddings table. These are small, controlled internal
        // values (a modality int, a fixed KindFamily like 'feature.v1', a section index), so inlining is
        // safe; KindFamily is still quote-escaped defensively.
        if (!string.IsNullOrWhiteSpace(options.KindFamily))
            conditions.Add($"\"KindFamily\" = '{options.KindFamily!.Replace("'", "''")}'");
        if (options.Modality.HasValue)
            conditions.Add($"\"Modality\" = {(int)options.Modality.Value}");
        if (options.SectionIndex.HasValue)
            conditions.Add($"\"SectionIndex\" = {options.SectionIndex.Value}");

        var sql = $"SELECT * FROM embeddings WHERE {string.Join(" AND ", conditions)} " +
                  $"ORDER BY (\"Vector\")::vector({dimensions}) <=> {{0}}::vector({dimensions}) LIMIT {k}";

        // ef_search must be set transaction-locally; the configured retrying execution strategy forbids
        // user-initiated transactions, so wrap the whole unit in the strategy (its retriable boundary).
        var efSearch = Math.Clamp((long)k * 3, 100L, 1000L);
        var strategy = db.Database.CreateExecutionStrategy();
        var rows = await strategy.ExecuteAsync(async () =>
        {
            await using var transaction = await db.Database.BeginTransactionAsync(cancellationToken);
            await db.Database.ExecuteSqlInterpolatedAsync(
                $"SELECT set_config('hnsw.ef_search', {efSearch.ToString(System.Globalization.CultureInfo.InvariantCulture)}, true)",
                cancellationToken);
            // Filtering a heavily sampled source can exhaust the initial HNSW candidates.
            if (options.ExcludeHostId.HasValue)
                await db.Database.ExecuteSqlRawAsync("SET LOCAL hnsw.iterative_scan = strict_order", cancellationToken);
            var list = await db.Embeddings.FromSqlRaw(sql, args.ToArray()).AsNoTracking().ToListAsync(cancellationToken);
            await transaction.CommitAsync(cancellationToken);
            return list;
        });

        return rows
            .Select(embedding => new EmbeddingSearchResult(embedding, SanitizeDistance(ComputeCosineDistance(embedding.Vector, query))))
            .ToList();
    }

    // A zero-norm / degenerate embedding vector yields an undefined (NaN) cosine distance. Map any
    // non-finite distance to the maximum cosine distance so it ranks last and never propagates into
    // downstream similarity math or JSON serialization (System.Text.Json rejects NaN/Infinity).
    private const float MaxCosineDistance = 2f;

    private static float SanitizeDistance(float distance) => float.IsFinite(distance) ? distance : MaxCosineDistance;

    private static IQueryable<Embedding> ApplyFilters(IQueryable<Embedding> query, EmbeddingSearchOptions options)
    {
        if (options.HostType.HasValue)
            query = query.Where(embedding => embedding.HostType == options.HostType.Value);

        if (options.HostId.HasValue)
            query = query.Where(embedding => embedding.HostId == options.HostId.Value);
        if (options.AllowedHostIds is { } ids)
            query = query.Where(embedding => ids.Contains(embedding.HostId));
        if (options.ExcludeHostId.HasValue)
            query = query.Where(embedding => embedding.HostId != options.ExcludeHostId.Value);

        if (!string.IsNullOrWhiteSpace(options.Kind))
            query = query.Where(embedding => embedding.Kind == options.Kind);

        if (!string.IsNullOrWhiteSpace(options.KindFamily))
            query = query.Where(embedding => embedding.KindFamily == options.KindFamily);

        if (options.Modality.HasValue)
            query = query.Where(embedding => embedding.Modality == options.Modality.Value);

        if (options.IsSemantic.HasValue)
            query = query.Where(embedding => embedding.IsSemantic == options.IsSemantic.Value);

        if (!string.IsNullOrWhiteSpace(options.SourceKey))
            query = query.Where(embedding => embedding.SourceKey == options.SourceKey);

        if (options.SectionIndex.HasValue)
            query = query.Where(embedding => embedding.SectionIndex == options.SectionIndex.Value);

        return query;
    }

    private static float ComputeCosineDistance(Vector left, Vector right)
    {
        var leftValues = left.ToArray();
        var rightValues = right.ToArray();

        if (leftValues.Length != rightValues.Length)
            throw new InvalidOperationException("Embedding dimensions do not match.");

        if (leftValues.Length == 0)
            return 1f;

        var dot = 0f;
        var leftNorm = 0f;
        var rightNorm = 0f;

        for (var index = 0; index < leftValues.Length; index++)
        {
            dot += leftValues[index] * rightValues[index];
            leftNorm += leftValues[index] * leftValues[index];
            rightNorm += rightValues[index] * rightValues[index];
        }

        if (leftNorm <= 0f || rightNorm <= 0f)
            return 1f;

        var similarity = dot / (MathF.Sqrt(leftNorm) * MathF.Sqrt(rightNorm));
        return 1f - similarity;
    }
}
