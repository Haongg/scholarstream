-- ISO weeks in dim_date: week_start is a Monday, the day falls in the 7 days from it, and
-- every day of a week carries the same ISO year and week number.
select date_day, 'week_start is not a Monday' as problem
from {{ ref('dim_date') }}
where isodow(week_start) <> 1

union all

select date_day, 'day outside its week' as problem
from {{ ref('dim_date') }}
where date_day < week_start or date_day >= week_start + interval 7 day

union all

select min(date_day), 'week ' || week_start || ' has several ISO numbers' as problem
from {{ ref('dim_date') }}
group by week_start
having count(distinct (iso_year, iso_week)) > 1
