-- Weeks are dim_date's ISO weeks. Not a relationships test to date_day: the first week may
-- start before the first day in gold.
select topic_id, week_start
from {{ ref('mart_topic_trends') }}
where isodow(week_start) <> 1
    or week_start not in (select week_start from {{ ref('dim_date') }})
