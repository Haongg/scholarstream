{# var('trend_work_types') as a SQL list, e.g. ('article', 'preprint'), for use after `in`. #}

{% macro trend_work_types_sql() -%}
  {%- set types = var('trend_work_types') -%}
  {%- if not types -%}
    {{ exceptions.raise_compiler_error("var trend_work_types must not be empty") }}
  {%- endif -%}
  ({% for t in types %}'{{ t }}'{% if not loop.last %}, {% endif %}{% endfor %})
{%- endmacro %}
