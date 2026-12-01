-- A subfield appears exactly once in every week of the calendar.
select subfield_id, 'duplicate week' as problem
from {{ ref('mart_subfield_trends') }}
group by subfield_id, week_start
having count(*) > 1

union all

select subfield_id, 'missing week' as problem
from {{ ref('mart_subfield_trends') }}
group by subfield_id
having count(distinct week_start) <> (select count(distinct week_start) from {{ ref('dim_date') }})
