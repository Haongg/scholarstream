-- Every subfield each topic has been filed under across the checked days.
select distinct t.topic_id, t.subfield_id
from {{ silver_table('topics') }} as t
inner join {{ ref('stg_quality_days') }} as q using (partition_date)
