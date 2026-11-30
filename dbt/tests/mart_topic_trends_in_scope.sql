-- Only topics currently filed under the scope field.
select m.topic_id, t.field_id
from {{ ref('mart_topic_trends') }} as m
left join {{ ref('dim_topics') }} as t using (topic_id)
where t.field_id is distinct from '{{ var("scope_field_id") }}'
