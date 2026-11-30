-- The flags agree with the counts they summarise.
select topic_id, week_start
from {{ ref('mart_topic_trends') }}
where is_complete_week <> (days_in_gold = 7)
    or works > works_all_types
    or (is_first_week and works = 0)
    or (works > 0 and (first_week is null or week_start < first_week))
