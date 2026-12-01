import json

import pytest

from ase import grading

GOLD = {"action": "answer", "facts": [["--ctx-size", "-c"]]}


def reply(answer="-c", action="answer", version=None):
    return json.dumps({"action": action, "answer": answer, "version": version, "evidence_ids": []})


@pytest.mark.parametrize(
    "text,strict,lenient",
    [
        (reply(), 1, 1),
        (reply("`--ctx-size`"), 1, 1),
        (reply("-c, --ctx-size"), 1, 1),
        ("```json\n" + reply() + "\n```", 1, 1),
        (reply("use -c."), 0, 1),
        ("Here you go: " + reply(), 0, 1),
        (json.dumps({"action": "answer", "answer": "-c"}), 0, 1),
        (reply("--ctx-sizes"), 0, 0),
        (reply("--no-ctx-size"), 0, 0),
        (reply("-c", action="abstain"), 0, 0),
        ("-c", 0, 0),
        ("", 0, 0),
        ('{"action": "answer", "answer": "-c"', 0, 0),
    ],
)
def test_strict_and_lenient(text, strict, lenient):
    result = grading.grade(text, GOLD)
    assert (result["strict"], result["lenient"]) == (strict, lenient)


def test_every_required_fact_is_needed():
    gold = {"action": "answer", "facts": [["alpha"], ["beta"]]}
    assert grading.grade(reply("alpha and beta"), gold)["strict"] == 1
    assert grading.grade(reply("alpha"), gold)["lenient"] == 0


def test_a_number_is_not_found_inside_a_longer_one():
    gold = {"action": "answer", "facts": [["1.0"]]}
    assert grading.grade(reply("1.0.1"), gold)["lenient"] == 0
    assert grading.grade(reply("11.0"), gold)["lenient"] == 0
    assert grading.grade(reply("It is 1.0."), gold)["lenient"] == 1


def test_version_must_match_when_the_gold_names_one():
    gold = {**GOLD, "version": "v1.0.0"}
    assert grading.grade(reply(version="1.0.0"), gold)["strict"] == 1
    assert grading.grade(reply(version="v0.9.0"), gold)["lenient"] == 0
    assert grading.grade(reply(version=None), gold)["lenient"] == 0


def test_abstention():
    gold = {"action": "abstain"}
    assert grading.grade(reply("", action="abstain"), gold) == {
        "strict": 1, "lenient": 1, "abstain": 1, "unreadable": 0, "confident_wrong": 0, "format_ok": 1}
    assert grading.grade(reply("-c"), gold)["confident_wrong"] == 1
    assert grading.grade("no json", gold)["unreadable"] == 1 and grading.grade("no json", gold)["confident_wrong"] == 0
    assert grading.grade(reply("maybe -c", action="abstain"), gold)["strict"] == 0
    assert grading.grade(reply("maybe -c", action="abstain"), gold)["lenient"] == 1
    assert grading.grade(reply("-c"), gold)["lenient"] == 0


def test_checker_reply():
    assert grading.parse_checker('ok {"sufficient": false, "query": " port "} done') == {"sufficient": False, "query": "port"}
    assert grading.parse_checker('{"sufficient": "no", "query": "port"}') is None
    assert grading.parse_checker('{"sufficient": true, "query": ""}') is None
    assert grading.parse_checker("sufficient") is None
