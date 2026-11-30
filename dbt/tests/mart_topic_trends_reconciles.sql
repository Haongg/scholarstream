-- Per week, works_all_types adds up to the works whose primary topic is in scope.
with expected as (
    select d.week_start, count(*) as works
    from {{ ref('fact_work_topics') }} as f
    inner join {{ ref('dim_date') }} as d on d.date_day = f.publication_date
    inner join {{ ref('dim_topics') }} as t using (topic_id)
    where f.is_primary
        and t.field_id = '{{ var("scope_field_id") }}'
    group by d.week_start
),

actual as (
    select week_start, sum(works_all_types) as works
    from {{ ref('mart_topic_trends') }}
    group by week_start
)

select week_start, e.works as expected_works, a.works as mart_works
from expected as e
full outer join actual as a using (week_start)
where coalesce(e.works, 0) <> coalesce(a.works, 0)
