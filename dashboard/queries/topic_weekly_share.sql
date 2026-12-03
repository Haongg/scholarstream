select
    week_start,
    topic_name,
    share,
    works,
    is_complete_week,
    days_in_gold
from mart_topic_trends
where topic_name = {{topic}}
order by week_start
