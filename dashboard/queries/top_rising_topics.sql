with latest_complete as (
    select max(week_start) as week_start
    from mart_topic_trends
    where is_complete_week
)
select
    m.topic_name,
    m.subfield_name,
    m.week_start,
    m.works,
    m.share,
    m.share_prev_week,
    m.share_change_pp
from mart_topic_trends as m
inner join latest_complete as l using (week_start)
where m.works >= 20
    and m.share_change_pp is not null
order by m.share_change_pp desc
limit 10
