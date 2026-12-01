-- Grain: one row per (topic, ISO week, country) with at least one work. Which countries the
-- works of each topic come from, by the country of the authors' institutions. Same scope,
-- work types and weeks as mart_topic_trends. Sparse: a missing row means no works.
-- About a third of works name no institution, so shares are of works with a known country.
-- Counted two ways: works (every country of a work counts it once; adds up to more than the
-- works) and works_fractional (a work with n countries gives each 1/n; adds up exactly).
with primary_works as (
    select f.topic_id, f.work_id, d.week_start
    from {{ ref('fact_work_topics') }} as f
    inner join {{ ref('dim_works') }} as w using (work_id)
    inner join {{ ref('dim_date') }} as d on d.date_day = f.publication_date
    inner join {{ ref('dim_topics') }} as t using (topic_id)
    where f.is_primary
        and t.field_id = '{{ var("scope_field_id") }}'
        and w.work_type in {{ trend_work_types_sql() }}
),

work_countries as (
    select distinct a.work_id, i.country_code
    from {{ ref('fact_authorship_institutions') }} as a
    inner join {{ ref('dim_institutions') }} as i using (institution_id)
    where i.country_code is not null
),

weighted as (
    select work_id, country_code, 1.0 / count(*) over (partition by work_id) as weight
    from work_countries
),

topic_weeks as (
    select
        topic_id,
        week_start,
        count(*) as topic_week_works,
        count(*) filter (where work_id in (select work_id from work_countries)) as topic_week_works_with_country
    from primary_works
    group by topic_id, week_start
),

countries as (
    select
        p.topic_id,
        p.week_start,
        c.country_code,
        count(*) as works,
        sum(c.weight) as works_fractional
    from primary_works as p
    inner join weighted as c using (work_id)
    group by p.topic_id, p.week_start, c.country_code
)

select
    c.topic_id,
    c.week_start,
    c.country_code,
    m.topic_name,
    m.subfield_name,
    m.days_in_gold,
    m.is_complete_week,
    c.works,
    c.works_fractional,
    w.topic_week_works,
    w.topic_week_works_with_country,
    c.works / w.topic_week_works_with_country as share_of_known,
    c.works_fractional / w.topic_week_works_with_country as share_fractional
from countries as c
inner join topic_weeks as w using (topic_id, week_start)
inner join {{ ref('mart_topic_trends') }} as m using (topic_id, week_start)
