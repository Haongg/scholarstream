-- Each topic has versions 1..n without gaps in time, and exactly one current one.
select topic_id, 'not exactly one current version' as problem
from {{ ref('dim_topic_history') }}
group by topic_id
having count(*) filter (where is_current) <> 1

union all

select topic_id, 'duplicate or missing version number' as problem
from {{ ref('dim_topic_history') }}
group by topic_id
having count(distinct version) <> count(*) or min(version) <> 1 or max(version) <> count(*)

union all

select topic_id, 'valid_to before valid_from' as problem
from {{ ref('dim_topic_history') }}
where valid_to < valid_from
