-- Fractional counts add up to the topic-week's works with a known country, which never
-- exceed its works, which equal mart_topic_trends.works.
select c.topic_id, c.week_start, 'fractional counts do not add up' as problem
from {{ ref('mart_topic_countries') }} as c
group by c.topic_id, c.week_start
having abs(sum(c.works_fractional) - max(c.topic_week_works_with_country)) > 1e-6

union all

select c.topic_id, c.week_start, 'disagrees with mart_topic_trends' as problem
from {{ ref('mart_topic_countries') }} as c
left join {{ ref('mart_topic_trends') }} as m using (topic_id, week_start)
where c.topic_week_works is distinct from m.works
    or c.topic_week_works_with_country > c.topic_week_works
    or c.works > c.topic_week_works_with_country
