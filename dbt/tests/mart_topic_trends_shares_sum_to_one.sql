-- Shares of a week with works add up to 1, each between 0 and 1.
select week_start, 'shares do not sum to 1' as problem
from {{ ref('mart_topic_trends') }}
where week_works > 0
group by week_start
having abs(sum(share) - 1) > 1e-9 or count(share) <> count(*)

union all

select week_start, 'share out of range' as problem
from {{ ref('mart_topic_trends') }}
where share < 0 or share > 1
