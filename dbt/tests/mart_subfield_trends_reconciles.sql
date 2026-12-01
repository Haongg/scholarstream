-- The mart's counts match a recount from dim_works, not from the topic mart it is built on:
-- each in-scope work once, under its primary topic's current subfield and its own week.
with works_in_scope as (
    select
        w.work_id,
        t.subfield_id,
        cast(date_trunc('week', w.publication_date) as date) as week_start,
        w.work_type in {{ trend_work_types_sql() }} as is_trend_type
    from {{ ref('dim_works') }} as w
    inner join {{ ref('fact_work_topics') }} as f
        on f.work_id = w.work_id and f.rank = 1
    inner join {{ ref('dim_topics') }} as t
        on t.topic_id = f.topic_id
    where t.field_id = '{{ var("scope_field_id") }}'
),

expected as (
    select
        subfield_id,
        week_start,
        count(distinct work_id) filter (where is_trend_type) as works,
        count(distinct work_id) as works_all_types
    from works_in_scope
    group by subfield_id, week_start
),

actual as (
    select subfield_id, week_start, works, works_all_types
    from {{ ref('mart_subfield_trends') }}
)

select
    subfield_id,
    week_start,
    e.works as expected_works,
    a.works as mart_works,
    e.works_all_types as expected_all_types,
    a.works_all_types as mart_all_types
from expected as e
full outer join actual as a using (subfield_id, week_start)
where coalesce(e.works, 0) <> coalesce(a.works, 0)
    or coalesce(e.works_all_types, 0) <> coalesce(a.works_all_types, 0)
