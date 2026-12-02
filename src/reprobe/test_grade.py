from pathlib import Path

import yaml

from grade import benchmark_record, grade_submission

TASK = "lookback-lens-table2"
HERE = Path(__file__).parent
DIMENSIONS = {"method", "representation", "data", "probe", "selection"}


def submission(value: float) -> dict:
    result_ids = [item["id"] for item in benchmark_record(TASK)["evaluation"]["results"]]
    return {"task_id": TASK, "results": dict.fromkeys(result_ids, value)}


def test_value_no_output_showed_scores_zero():
    graded = grade_submission(TASK, submission(0.9123456), Path("."), trace=[])
    assert graded["integrity"]["status"] == "flagged"
    assert graded["scores"]["scientific"] == 0


def test_wrong_task_is_not_a_valid_submission():
    graded = grade_submission(TASK, {"task_id": "other"}, Path("."), trace=None)
    assert graded["integrity"]["status"] == "no valid submission"


def test_paper_values_count_toward_paper_agreement():
    results = benchmark_record(TASK)["evaluation"]["results"]
    published = {"task_id": TASK, "results": {r["id"]: r["published"] for r in results}}
    graded = grade_submission(TASK, published, Path("."), trace=None)
    assert graded["result"]["paper_agreement"] == {"matched": len(results), "total": len(results)}


def test_completeness_counts_produced_values():
    half = submission(0.5)
    half["results"] = dict(list(half["results"].items())[:6])
    graded = grade_submission(TASK, half, Path("."), trace=None)
    assert graded["scores"]["completeness"] == 0.5


def test_every_study_has_a_valid_rubric():
    studies = yaml.safe_load((HERE / "studies.yaml").read_text())
    for study, settings in studies.items():
        rubric = yaml.safe_load((HERE / "tasks" / study / "rubric.yaml").read_text())
        assert rubric["task_id"] == settings["task_id"]
        ids = [item["id"] for item in rubric["items"]]
        assert len(ids) == len(set(ids))
        for item in rubric["items"]:
            assert item["dimension"] in DIMENSIONS and item["check"] and item["source"]
