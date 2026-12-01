select topic_id, week_start, country_code
from {{ ref('mart_topic_countries') }}
group by topic_id, week_start, country_code
having count(*) > 1
