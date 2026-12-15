"""Validate the JSON request contract before data work starts."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path


def _object(value: object, field: str, required: set[str]) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    missing = required - value.keys()
    if missing:
        raise ValueError(f"{field} missing: {', '.join(sorted(missing))}")
    extra = value.keys() - required
    if extra:
        raise ValueError(f"{field} unexpected fields: {', '.join(sorted(extra))}")
    return value


def validate_request(path: Path, project_root: Path) -> dict:
    request = _object(json.loads(path.read_text(encoding="utf-8")), "request",
                      {"request_id", "club", "competition", "as_of_date", "manager",
                       "tactical_brief", "ambition", "constraints"})
    if not isinstance(request["request_id"], str) or not request["request_id"].strip():
        raise ValueError("request_id must be a nonempty string")
    if not isinstance(request["as_of_date"], str) or (
        date.fromisoformat(request["as_of_date"]).isoformat() != request["as_of_date"]
    ):
        raise ValueError("as_of_date must use YYYY-MM-DD")
    for field in ("club", "manager"):
        required = {"provider", "source_id", "name"}
        if field == "manager":
            required.add("tenure_verification")
        entity = _object(request[field], field, required)
        if any(not isinstance(entity[key], str) or not entity[key].strip()
               for key in ("provider", "source_id", "name")):
            raise ValueError(f"{field} identity fields must be nonempty")
    manager = request["manager"]
    if manager.get("tenure_verification") not in {"pending", "verified", "conflict"}:
        raise ValueError("manager.tenure_verification is invalid")
    competition = _object(request["competition"], "competition", {"key", "name"})
    if any(not isinstance(competition[key], str) or not competition[key].strip()
           for key in ("key", "name")):
        raise ValueError("competition fields must be nonempty strings")
    brief = _object(request["tactical_brief"], "tactical_brief",
                    {"brief_id", "type", "path"})
    if brief["type"] not in {"analyst_scenario", "dated_statement"}:
        raise ValueError("tactical_brief.type is invalid")
    if any(not isinstance(brief[key], str) or not brief[key].strip()
           for key in ("brief_id", "path")):
        raise ValueError("tactical_brief fields must be nonempty strings")
    brief_path = (project_root / str(brief["path"])).resolve()
    if not brief_path.is_file():
        raise ValueError(f"tactical brief is missing: {brief_path}")
    ambition = _object(request["ambition"], "ambition", {"benchmark", "percentile"})
    if ambition["benchmark"] != "league_peer_percentile":
        raise ValueError("ambition.benchmark is invalid")
    if type(ambition["percentile"]) is not int or not 1 <= ambition["percentile"] <= 99:
        raise ValueError("ambition.percentile must be an integer from 1 to 99")
    constraints = _object(request["constraints"], "constraints",
                          {"max_age", "budget", "registration_rules"})
    if constraints["registration_rules"] not in {"unverified", "verified"}:
        raise ValueError("constraints.registration_rules is invalid")
    if constraints["max_age"] is not None and (
        type(constraints["max_age"]) is not int or not 16 <= constraints["max_age"] <= 50
    ):
        raise ValueError("constraints.max_age must be null or 16–50")
    budget = constraints["budget"]
    if budget is not None:
        _object(budget, "constraints.budget", {"amount", "currency"})
        if type(budget["amount"]) not in (int, float) or budget["amount"] < 0:
            raise ValueError("constraints.budget.amount must be nonnegative")
        currency = budget["currency"]
        if not isinstance(currency, str) or len(currency) != 3 or not currency.isalpha() or not currency.isupper():
            raise ValueError("constraints.budget.currency must be a 3-letter code")
    return request


