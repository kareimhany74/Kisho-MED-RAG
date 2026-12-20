-- =============================================================================
-- med-copilot :: db/schema.sql
-- Step 1 schema: specialty-agnostic knowledge chunks + patient session state.
-- Idempotent: safe to re-run in the Supabase SQL editor or via psql.
-- Target: Supabase Postgres 15+ with pgvector >= 0.5.0 (HNSW support).
-- =============================================================================

begin;

-- -----------------------------------------------------------------------------
-- Extensions
-- -----------------------------------------------------------------------------
-- Supabase convention: install extensions into the `extensions` schema, which
-- is on the default search_path, so `vector` / `vector_cosine_ops` resolve
-- unqualified below. If the extension already exists (in any schema) this is a no-op.
create schema if not exists extensions;
create extension if not exists vector with schema extensions;

-- -----------------------------------------------------------------------------
-- medical_chunks: retrieval corpus (hybrid search: FTS + dense vectors)
-- -----------------------------------------------------------------------------
create table if not exists public.medical_chunks (
    id            uuid        primary key default gen_random_uuid(),
    specialty     text        not null,
    source_title  text        not null,
    page_number   int,
    section_type  text        not null,
    content       text        not null,
    metadata      jsonb       not null default '{}'::jsonb,
    embedding     vector(768),
    fts           tsvector    generated always as (to_tsvector('english'::regconfig, content)) stored,
    created_at    timestamptz not null default now(),

    constraint medical_chunks_section_type_check check (
        section_type in (
            'history_questions',
            'red_flags',
            'ddx',
            'workup',
            'management',
            'general'
        )
    )
);

comment on table  public.medical_chunks              is 'Specialty-agnostic knowledge chunks for hybrid (FTS + vector) retrieval.';
comment on column public.medical_chunks.embedding    is '768-dim dense embedding; cosine distance (vector_cosine_ops).';
comment on column public.medical_chunks.fts          is 'Generated English tsvector over content for BM25-style ranking.';

-- Metadata filters
create index if not exists medical_chunks_specialty_idx
    on public.medical_chunks using btree (specialty);

create index if not exists medical_chunks_section_type_idx
    on public.medical_chunks using btree (section_type);

-- Lexical search
create index if not exists medical_chunks_fts_idx
    on public.medical_chunks using gin (fts);

-- Dense search (approximate nearest neighbour, cosine)
create index if not exists medical_chunks_embedding_hnsw_idx
    on public.medical_chunks using hnsw (embedding vector_cosine_ops);

-- -----------------------------------------------------------------------------
-- patient_sessions: per-session orchestrator state
-- -----------------------------------------------------------------------------
create table if not exists public.patient_sessions (
    session_id        uuid        primary key default gen_random_uuid(),
    active_specialty  text,
    state             jsonb       not null default '{}'::jsonb,
    created_at        timestamptz not null default now(),
    updated_at        timestamptz not null default now()
);

comment on table public.patient_sessions is 'Conversation/session state for the orchestrator. No direct PHI identifiers expected.';

-- -----------------------------------------------------------------------------
-- updated_at trigger
-- -----------------------------------------------------------------------------
-- Empty search_path hardens the function (Supabase linter: function_search_path_mutable);
-- now() lives in pg_catalog, which is always searched.
create or replace function public.set_updated_at()
returns trigger
language plpgsql
set search_path = ''
as $$
begin
    new.updated_at := now();
    return new;
end;
$$;

-- CREATE OR REPLACE TRIGGER requires Postgres 14+ (Supabase is 15+).
create or replace trigger patient_sessions_set_updated_at
    before update on public.patient_sessions
    for each row
    execute function public.set_updated_at();

-- -----------------------------------------------------------------------------
-- Row Level Security
-- -----------------------------------------------------------------------------
-- Supabase exposes `public` tables via its REST API. Enabling RLS with no
-- policies denies anon/authenticated access; the service-role key used by the
-- backend bypasses RLS. Idempotent.
alter table public.medical_chunks   enable row level security;
alter table public.patient_sessions enable row level security;

commit;
