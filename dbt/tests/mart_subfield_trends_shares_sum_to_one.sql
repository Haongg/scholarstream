-- Shares of a week with works add up to 1.
select week_start
from {{ ref('mart_subfield_trends') }}
where week_works > 0
group by week_start
having abs(sum(share) - 1) > 1e-9 or count(share) <> count(*)
