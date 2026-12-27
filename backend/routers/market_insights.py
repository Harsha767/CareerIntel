import ast
from pathlib import Path
from collections import Counter

import pandas as pd
from fastapi import APIRouter, HTTPException

router = APIRouter(
    prefix="/api",
    tags=["Market Insights"]
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "jobs"
    / "jobs_with_normalized_skills.csv"
)


def clean_value(value):
    if pd.isna(value):
        return ""

    return str(value).strip()


def parse_skills(value):
    """Convert stored skill values into a clean list."""

    if isinstance(value, list):
        return [
            str(skill).strip()
            for skill in value
            if str(skill).strip()
        ]

    if not isinstance(value, str) or not value.strip():
        return []

    value = value.strip()

    try:
        parsed = ast.literal_eval(value)

        if isinstance(parsed, (list, tuple, set)):
            return [
                str(skill).strip()
                for skill in parsed
                if str(skill).strip()
            ]
    except (ValueError, SyntaxError):
        pass

    return [
        skill.strip().strip("'\"")
        for skill in value.replace(";", ",").split(",")
        if skill.strip()
    ]


def get_top_values(data, column, limit=10):
    """Return the most common values in a dataset column."""

    if column not in data.columns:
        return []

    values = (
        data[column]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    values = values[
        (values != "")
        & (values.str.lower() != "nan")
        & (values.str.lower() != "none")
    ]

    counts = values.value_counts().head(limit)

    return [
        {
            "name": str(name),
            "count": int(count)
        }
        for name, count in counts.items()
    ]



# ==========================================
# MARKET METADATA NORMALIZATION
# ==========================================

COUNTRY_ALIASES = {
    "usa": "United States",
    "us": "United States",
    "u.s.": "United States",
    "u.s.a.": "United States",
    "united states": "United States",
    "united states of america": "United States",
    "uk": "United Kingdom",
    "u.k.": "United Kingdom",
    "united kingdom": "United Kingdom",
}

NON_CITY_VALUES = {
    "remote",
    "hybrid",
    "on-site",
    "onsite",
    "nationwide",
    "worldwide",
    "multiple locations",
    "united states",
    "united kingdom",
    "usa",
    "us",
    "uk",
}

MISSING_VALUES = {
    "", "nan", "none", "null", "n/a",
    "unknown", "not specified", "[]", "{}"
}


def clean_metadata(value):
    value = clean_value(value)

    if value.casefold() in MISSING_VALUES:
        return ""

    return value


def normalize_country(value):
    value = clean_metadata(value)

    return COUNTRY_ALIASES.get(
        value.casefold(),
        value
    )


def counter_to_records(counter, limit=10):
    ranked = sorted(
        counter.items(),
        key=lambda item: (-item[1], item[0].casefold())
    )

    return [
        {"name": str(name), "count": int(count)}
        for name, count in ranked[:limit]
    ]


def get_top_locations(data, limit=10):
    if "city" not in data.columns:
        return []

    counter = Counter()

    countries = (
        data["country"]
        if "country" in data.columns
        else [""] * len(data)
    )

    for city, country in zip(data["city"], countries):
        city = clean_metadata(city)
        country = normalize_country(country)

        if not city:
            continue

        if city.casefold() in NON_CITY_VALUES:
            continue

        if country and city.casefold() == country.casefold():
            continue

        location = (
            f"{city}, {country}"
            if country
            else city
        )

        counter[location] += 1

    return counter_to_records(counter, limit)


def get_top_countries(data, limit=10):
    if "country" not in data.columns:
        return []

    counter = Counter()

    for value in data["country"]:
        country = normalize_country(value)

        if country:
            counter[country] += 1

    return counter_to_records(counter, limit)


def get_metadata_coverage(data, column):
    total = len(data)

    available = (
        sum(bool(clean_metadata(value)) for value in data[column])
        if column in data.columns
        else 0
    )

    return {
        "available": int(available),
        "missing": int(total - available),
        "coverage_percentage": round(
            available / total * 100, 2
        ) if total else 0.0
    }


def get_employment_types(data, limit=8):
    if "employment_type" not in data.columns:
        return []

    aliases = {
        "full-time": "Full-time",
        "full time": "Full-time",
        "part-time": "Part-time",
        "part time": "Part-time",
        "contract": "Contract",
        "intern": "Internship",
        "internship": "Internship",
        "freelance": "Freelance",
        "temporary": "Temporary",
    }

    counter = Counter()

    for value in data["employment_type"]:
        value = clean_metadata(value)

        if not value:
            continue

        categories = set()

        for item in value.replace("|", ",").replace(";", ",").split(","):
            item = clean_metadata(item)

            if item:
                categories.add(
                    aliases.get(item.casefold(), item)
                )

        counter.update(categories)

    return counter_to_records(counter, limit)


@router.get("/market-insights")
def get_market_insights():
    try:
        if not DATA_FILE.exists():
            raise HTTPException(
                status_code=404,
                detail="Processed jobs dataset was not found."
            )

        data = pd.read_csv(DATA_FILE, low_memory=False)

        if data.empty:
            raise HTTPException(
                status_code=404,
                detail="The processed jobs dataset is empty."
            )

        # Find available structured skill information.
        skill_column = next(
            (
                column
                for column in [
                    "normalized_skills",
                    "parsed_skills",
                    "skills_required"
                ]
                if column in data.columns
            ),
            None
        )

        skill_counter = Counter()

        if skill_column:
            for value in data[skill_column]:
                skills = {
                    skill.lower()
                    for skill in parse_skills(value)
                    if skill
                }

                # Count each skill at most once per job.
                skill_counter.update(skills)

        top_skills = [
            {
                "name": skill,
                "count": int(count)
            }
            for skill, count in skill_counter.most_common(10)
        ]

        # Build the complete market overview.
        return {
            "status": "success",
            "total_jobs": int(len(data)),

            "top_locations": get_top_locations(data, 10),

            "locations": get_top_locations(data, 10),

            "countries": get_top_countries(data, 10),

            "metadata_coverage": {
                column: get_metadata_coverage(data, column)
                for column in [
                    "industry",
                    "city",
                    "country",
                    "location_resolved",
                    "locations",
                    "work_model",
                    "employment_type",
                    "experience_level",
                ]
            },

            "data_notes": {
                "industry": (
                    "Industry statistics include only jobs "
                    "with available industry metadata."
                ),
                "locations": (
                    "Locations use recorded city and country "
                    "values, excluding known non-city labels."
                ),
                "employment_types": (
                    "Jobs with multiple employment types may "
                    "contribute to more than one category."
                ),
                "scope": (
                    "Statistics describe the processed dataset, "
                    "not the entire labor market."
                ),
            },

            "top_skills": top_skills,

            "industries": get_top_values(
                data, "industry", 8
            ),

            "job_titles": get_top_values(
                data, "title", 10
            ),

            "experience_levels": get_top_values(
                data, "experience_level", 8
            ),

            "work_models": get_top_values(
                data, "work_model", 8
            ),

            "employment_types": get_employment_types(
                data, 8
            )
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Market insights calculation failed: {str(exc)}"
        )