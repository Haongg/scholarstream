-- Grain: one row per (subfield, ISO week). mart_topic_trends rolled up by subfield, so scope,
-- work type filter and dense weeks are the same by construction.
-- The current hierarchy applies to the whole history: a topic OpenAlex moved between subfields
-- takes all its works with it. Weeks stay comparable, but it is not what was filed back then.
with topic_weeks as (
    select m.*, t.subfield_id
    from {{ ref('mart_topic_trends') }} as m
    inner join {{ ref('dim_topics') }} as t using (topic_id)
),

-- Subfields that gained or lost a topic of the mart through such a move: both ends.
reclassified as (
    select distinct s.subfield_id
    from {{ ref('stg_topic_subfields') }} as s
    where s.topic_id in (
        select topic_id
        from {{ ref('stg_topic_subfields') }}
        where topic_id in (select topic_id from topic_weeks)
        group by topic_id
        having count(*) > 1
    )
),

subfield_weeks as (
    select
        subfield_id,
        week_start,
        iso_year,
        iso_week,
        -- One name per id even if topics last seen on different days spell it differently.
        max(subfield_name) as subfield_name,
        days_in_gold,
        is_complete_week,
        cast(sum(works) as bigint) as works,
        cast(sum(works_all_types) as bigint) as works_all_types,
        week_works
    from topic_weeks
    group by subfield_id, week_start, iso_year, iso_week, days_in_gold, is_complete_week, week_works
),

shares as (
    select *, works / nullif(week_works, 0) as share
    from subfield_weeks
),

trends as (
    select
        *,
        lag(share) over (partition by subfield_id order by week_start) as share_prev_week
    from shares
)

select
    subfield_id,
    week_start,
    iso_year,
    iso_week,
    max(subfield_name) over (partition by subfield_id) as subfield_name,
    days_in_gold,
    is_complete_week,
    works,
    works_all_types,
    week_works,
    share,
    share_prev_week,
    (share - share_prev_week) * 100 as share_change_pp,
    subfield_id in (select subfield_id from reclassified) as has_reclassified_topics
from trends
