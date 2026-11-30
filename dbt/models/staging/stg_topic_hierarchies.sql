-- How many different (subfield, field) pairs each topic has had across the checked days.
-- More than one means OpenAlex moved the topic, while dim_topics keeps only the newest view.
select
    t.topic_id,
    count(distinct t.subfield_id || '/' || t.field_id) as hierarchy_count
from {{ silver_table('topics') }} as t
inner join {{ ref('stg_quality_days') }} as q using (partition_date)
group by t.topic_id
