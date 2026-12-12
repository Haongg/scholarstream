select
    country_code,
    sum(works) as works,
    round(sum(works_fractional), 2) as works_fractional
from mart_topic_countries
where topic_name = {{topic}}
group by country_code
order by works_fractional desc
limit 20
