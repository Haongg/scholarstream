select
    week_start,
    subfield_name,
    share,
    works,
    is_complete_week,
    has_reclassified_topics
from mart_subfield_trends
order by week_start, subfield_name
