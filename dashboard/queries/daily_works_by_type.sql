select
    publication_date,
    work_type,
    count(*) as works
from dim_works
group by publication_date, work_type
order by publication_date, work_type
