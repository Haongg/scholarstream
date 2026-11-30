-- The mart's grain: a topic appears once per week.
select topic_id, week_start
from {{ ref('mart_topic_trends') }}
group by topic_id, week_start
having count(*) > 1
