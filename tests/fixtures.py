"""Builders of raw OpenAlex records, shared by the transform and gold tests."""


def raw_topic(
    topic_id: str,
    score: float,
    subfield=("1707", "Computer Vision and Pattern Recognition"),
    field=("17", "Computer Science"),
) -> dict:
    """A raw OpenAlex topic with its subfield -> field -> domain hierarchy."""
    return {
        "id": f"https://openalex.org/{topic_id}",
        "display_name": f"Topic {topic_id}",
        "score": score,
        "subfield": {"id": f"https://openalex.org/subfields/{subfield[0]}", "display_name": subfield[1]},
        "field": {"id": f"https://openalex.org/fields/{field[0]}", "display_name": field[1]},
        "domain": {"id": "https://openalex.org/domains/3", "display_name": "Physical Sciences"},
    }


def raw_work(work_id="https://openalex.org/W1", updated="2026-10-01T10:00:00.000000", **overrides):
    work = {
        "id": work_id,
        "title": "A title",
        "abstract_inverted_index": {"Deep": [0], "learning": [1], "works": [2]},
        "publication_date": "2026-10-01",
        "publication_year": 2026,
        "type": "article",
        "language": "en",
        "cited_by_count": 3,
        "is_retracted": False,
        "updated_date": updated,
        "topics": [raw_topic("T1", 0.7), raw_topic("T2", 0.2), raw_topic("T3", 0.0)],
    }
    work.update(overrides)
    return work


def raw_institution(inst_id="I1", name="Google (United States)", country="US") -> dict:
    return {
        "id": f"https://openalex.org/{inst_id}",
        "display_name": name,
        "ror": "https://ror.org/00njsd438",
        "country_code": country,
        "type": "company",
        "lineage": [f"https://openalex.org/{inst_id}"],
    }


def raw_authorship(author_id="A1", position="first", institutions=(), name=None, **overrides) -> dict:
    authorship = {
        "author_position": position,
        "author": {
            "id": f"https://openalex.org/{author_id}" if author_id else None,
            "display_name": name or f"Author {author_id}",
            "orcid": "https://orcid.org/0000-0001-2345-6789" if author_id else None,
        },
        "institutions": list(institutions),
        "is_corresponding": position == "first",
        "raw_author_name": f"raw {author_id}",
        "raw_affiliation_strings": ["Google, Mountain View"] if institutions else [],
    }
    authorship.update(overrides)
    return authorship
