-- works matches a recount that starts from dim_works and the raw institution links.
with expected as (
    select
        f.topic_id,
        cast(date_trunc('week', w.publication_date) as date) as week_start,
        i.country_code,
        count(distinct w.work_id) as works
    from {{ ref('dim_works') }} as w
    inner join {{ ref('fact_work_topics') }} as f on f.work_id = w.work_id and f.rank = 1
    inner join {{ ref('dim_topics') }} as t on t.topic_id = f.topic_id
    inner join {{ ref('fact_authorship_institutions') }} as a on a.work_id = w.work_id
    inner join {{ ref('dim_institutions') }} as i on i.institution_id = a.institution_id
    where t.field_id = '{{ var("scope_field_id") }}'
        and w.work_type in {{ trend_work_types_sql() }}
        and i.country_code is not null
    group by all
)

select topic_id, week_start, country_code, e.works as expected_works, m.works as mart_works
from expected as e
full outer join {{ ref('mart_topic_countries') }} as m using (topic_id, week_start, country_code)
where e.works is distinct from m.works
