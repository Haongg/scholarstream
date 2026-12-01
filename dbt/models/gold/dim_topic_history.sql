-- Slowly changing dimension (type 2) of topic hierarchies: one row per period during which a
-- topic was seen under one (subfield, field). Built from the history transform.topic_history
-- keeps. Times are when we fetched, not when OpenAlex changed: the change happened between
-- the previous version's last_seen_at and valid_from. Gold's marts use dim_topics (current).
with history as (
    select * from read_parquet('{{ silver_root() }}/history/topic_hierarchies.parquet')
),

ordered as (
    select
        *,
        lag(subfield_id || '/' || field_id) over (
            partition by topic_id order by first_fetched_at, last_fetched_at
        ) as previous_hierarchy
    from history
),

-- A new version starts wherever the hierarchy differs from the observation before it, so a
-- topic moved back to an earlier subfield gets a third version, not a longer first one.
numbered as (
    select
        *,
        count(*) filter (where previous_hierarchy is distinct from subfield_id || '/' || field_id) over (
            partition by topic_id order by first_fetched_at, last_fetched_at
            rows between unbounded preceding and current row
        ) as version
    from ordered
),

versions as (
    select
        topic_id,
        version,
        max(topic_name) as topic_name,
        subfield_id,
        max(subfield_name) as subfield_name,
        field_id,
        max(field_name) as field_name,
        min(first_fetched_at) as valid_from,
        max(last_fetched_at) as last_seen_at
    from numbered
    group by topic_id, version, subfield_id, field_id
)

select
    topic_id,
    cast(version as integer) as version,
    topic_name,
    subfield_id,
    subfield_name,
    field_id,
    field_name,
    valid_from,
    lead(valid_from) over (partition by topic_id order by version) as valid_to,
    last_seen_at,
    lead(valid_from) over (partition by topic_id order by version) is null as is_current
from versions
