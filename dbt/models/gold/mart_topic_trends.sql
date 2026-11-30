-- Grain: one row per (topic, ISO week). Which share of a week's works has each topic as its
-- primary topic, and how that share moves.
-- Scope: only topics OpenAlex currently files under scope_field_id. A topic moved elsewhere
-- is dropped for every week (also from week_works), so it does not look like a decline.
-- Dense: every in-scope topic has a row for every week, with 0 works if it had none.
with weeks as (
    select distinct week_start, iso_year, iso_week
    from {{ ref('dim_date') }}
),

days_per_week as (
    select d.week_start, count(distinct w.publication_date) as days_in_gold
    from {{ ref('dim_date') }} as d
    left join {{ ref('dim_works') }} as w on w.publication_date = d.date_day
    group by d.week_start
),

primary_works as (
    select
        f.topic_id,
        d.week_start,
        w.work_type in {{ trend_work_types_sql() }} as is_trend_type
    from {{ ref('fact_work_topics') }} as f
    inner join {{ ref('dim_works') }} as w using (work_id)
    inner join {{ ref('dim_date') }} as d on d.date_day = f.publication_date
    inner join {{ ref('dim_topics') }} as t using (topic_id)
    where f.is_primary
        and t.field_id = '{{ var("scope_field_id") }}'
),

grid as (
    select t.topic_id, w.week_start, w.iso_year, w.iso_week
    from (select distinct topic_id from primary_works) as t
    cross join weeks as w
),

counts as (
    select
        topic_id,
        week_start,
        count(*) filter (where is_trend_type) as works,
        count(*) as works_all_types
    from primary_works
    group by topic_id, week_start
),

filled as (
    select
        g.topic_id,
        g.week_start,
        g.iso_year,
        g.iso_week,
        coalesce(c.works, 0) as works,
        coalesce(c.works_all_types, 0) as works_all_types
    from grid as g
    left join counts as c using (topic_id, week_start)
),

totals as (
    select
        *,
        cast(sum(works) over (partition by week_start) as bigint) as week_works,
        min(week_start) filter (where works > 0) over (partition by topic_id) as first_week
    from filled
),

shares as (
    select *, works / nullif(week_works, 0) as share
    from totals
),

trends as (
    select
        *,
        lag(share) over (partition by topic_id order by week_start) as share_prev_week
    from shares
)

select
    m.topic_id,
    m.week_start,
    m.iso_year,
    m.iso_week,
    t.topic_name,
    t.subfield_name,
    t.field_name,
    p.days_in_gold,
    p.days_in_gold = 7 as is_complete_week,
    m.works,
    m.works_all_types,
    m.week_works,
    m.share,
    m.share_prev_week,
    (m.share - m.share_prev_week) * 100 as share_change_pp,
    m.first_week,
    coalesce(m.week_start = m.first_week, false) as is_first_week,
    coalesce(h.hierarchy_count > 1, false) as hierarchy_changed
from trends as m
inner join {{ ref('dim_topics') }} as t using (topic_id)
inner join days_per_week as p using (week_start)
left join {{ ref('stg_topic_hierarchies') }} as h using (topic_id)
