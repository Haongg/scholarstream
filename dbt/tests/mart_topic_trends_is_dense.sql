-- Every topic has a row for every week of the calendar, or lag() would skip weeks.
select topic_id, count(distinct week_start) as weeks
from {{ ref('mart_topic_trends') }}
group by topic_id
having count(distinct week_start) <> (select count(distinct week_start) from {{ ref('dim_date') }})
