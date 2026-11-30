-- The mart's counts match a recount that starts from dim_works rather than from the mart's own
-- path: each work once, its week from its own publication date (not via dim_date), its
-- primary topic by rank (not the is_primary flag). Checked per (topic, week), so a work
-- counted under the wrong topic or week fails too, not only a wrong weekly total.
with works_in_scope as (
    select
        w.work_id,
        f.topic_id,
        cast(date_trunc('week', w.publication_date) as date) as week_start
    from {{ ref('dim_works') }} as w
    inner join {{ ref('fact_work_topics') }} as f
        on f.work_id = w.work_id and f.rank = 1
    inner join {{ ref('dim_topics') }} as t
        on t.topic_id = f.topic_id
    where t.field_id = '{{ var("scope_field_id") }}'
),

expected as (
    select topic_id, week_start, count(distinct work_id) as works_all_types
    from works_in_scope
    group by topic_id, week_start
),

actual as (
    select topic_id, week_start, works_all_types
    from {{ ref('mart_topic_trends') }}
)

select
    topic_id,
    week_start,
    e.works_all_types as expected_works,
    a.works_all_types as mart_works
from expected as e
full outer join actual as a using (topic_id, week_start)
where coalesce(e.works_all_types, 0) <> coalesce(a.works_all_types, 0)
