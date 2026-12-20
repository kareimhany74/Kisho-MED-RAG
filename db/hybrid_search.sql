-- =============================================================================
-- med-copilot :: db/hybrid_search.sql
-- Hybrid retrieval over public.medical_chunks:
--   semantic leg  : cosine distance (<=>) on `embedding`   (HNSW index)
--   lexical leg   : websearch_to_tsquery + ts_rank_cd on `fts` (GIN index)
--   fusion        : Reciprocal Rank Fusion
--                   score = 1/(rrf_k + sem_rank) + 1/(rrf_k + lex_rank)
-- Both legs are filtered by specialty (required) and section_type (optional).
-- Idempotent (CREATE OR REPLACE). Apply after db/schema.sql.
-- =============================================================================

create or replace function public.hybrid_search_medical_chunks(
    query_text       text,
    query_embedding  vector(768),
    p_specialty      text,
    p_section_type   text default null,
    match_count      int  default 5,
    rrf_k            int  default 60
)
returns table (
    id            uuid,
    source_title  text,
    page_number   int,
    section_type  text,
    content       text,
    metadata      jsonb,
    score         double precision
)
language plpgsql
stable
-- Fixed search_path (Supabase linter); `extensions` provides vector and <=>.
set search_path = public, extensions, pg_catalog
as $$
#variable_conflict use_column
declare
    -- Each leg returns more candidates than requested so fusion has room to re-rank.
    candidate_count int := greatest(match_count * 4, 20);
begin
    if p_specialty is null or length(trim(p_specialty)) = 0 then
        raise exception 'p_specialty is required';
    end if;
    if match_count is null or match_count < 1 or match_count > 50 then
        raise exception 'match_count must be between 1 and 50 (got %)', match_count;
    end if;
    if rrf_k is null or rrf_k < 1 then
        raise exception 'rrf_k must be >= 1 (got %)', rrf_k;
    end if;

    return query
    with semantic as (
        select c.id,
               row_number() over (order by c.embedding <=> query_embedding, c.id) as rank
        from public.medical_chunks c
        where query_embedding is not null
          and c.embedding is not null
          and c.specialty = p_specialty
          and (p_section_type is null or c.section_type = p_section_type)
        order by c.embedding <=> query_embedding, c.id
        limit candidate_count
    ),
    lexical as (
        select c.id,
               row_number() over (order by ts_rank_cd(c.fts, q.tsq) desc, c.id) as rank
        from public.medical_chunks c
        cross join (select websearch_to_tsquery('english', coalesce(query_text, '')) as tsq) q
        where c.specialty = p_specialty
          and (p_section_type is null or c.section_type = p_section_type)
          and c.fts @@ q.tsq
        order by ts_rank_cd(c.fts, q.tsq) desc, c.id
        limit candidate_count
    ),
    fused as (
        select coalesce(s.id, l.id) as id,
               coalesce(1.0 / (rrf_k + s.rank), 0)
             + coalesce(1.0 / (rrf_k + l.rank), 0) as score
        from semantic s
        full outer join lexical l on l.id = s.id
    )
    select c.id,
           c.source_title,
           c.page_number,
           c.section_type,
           c.content,
           c.metadata,
           f.score::double precision
    from fused f
    join public.medical_chunks c on c.id = f.id
    order by f.score desc, c.id
    limit match_count;
end;
$$;

comment on function public.hybrid_search_medical_chunks(text, vector, text, text, int, int) is
    'Hybrid FTS + pgvector search over medical_chunks, fused with Reciprocal Rank Fusion.';
