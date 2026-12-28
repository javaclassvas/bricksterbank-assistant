"""Checks the deterministic answer scorer of notebook 04 on answers taken from real failures.

The scorer is a notebook cell, so the test runs the cell source from notebook_parts.py
with a small stand-in for the policy table.

Run from the takehome folder:  python3 -m unittest discover -s tests -v
"""
import os
import re
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bb_corpus as bb  # noqa: E402
import notebook_parts as P  # noqa: E402

OPEN = "9999-12-31"
DOCS = {
    "POL-UK-TRF-v1": dict(country="UK", effective_from="2024-02-01", effective_to="2027-02-01"),
    "POL-UK-TRF-v2": dict(country="UK", effective_from="2027-02-01", effective_to=OPEN),
    "POL-DE-LSC-v2": dict(country="DE", effective_from="2027-02-01", effective_to=OPEN),
    "POL-UK-GWR-v2": dict(country="UK", effective_from="2025-01-01", effective_to=OPEN),
    "POL-ES-GWR-v2": dict(country="ES", effective_from="2025-01-01", effective_to=OPEN),
    "POL-UK-DSP-v1": dict(country="UK", effective_from="2023-06-01", effective_to="2025-09-01"),
    "POL-UK-DSP-v2": dict(country="UK", effective_from="2025-09-01", effective_to=OPEN),
}
SCOPE = {"re": re, "REFUSAL": "NOT_COVERED", "contains_value": bb.contains_value, "docs": DOCS}
exec(P.NB04_SCORE.split("\nby_id = ")[0], SCOPE)
score = SCOPE["score"]


def q(doc, values, country="UK", as_of="2026-12-15", answerable=True):
    return dict(answerable=answerable, country=country, as_of=as_of, expected_doc_id=doc, key_values=values)


class ScorerTests(unittest.TestCase):
    def test_exact_label_is_not_required(self):
        self.assertEqual(score(q("POL-UK-TRF-v1", ["15"]), "£15 [POL-UK-TRF-v1 s2.1]")["outcome"], "correct")

    def test_document_that_does_not_exist_is_out_of_scope(self):
        self.assertEqual(score(q("POL-UK-TRF-v1", ["15"]), "£15 [POL-GLOBAL-FXF-v2 s2]")["outcome"], "wrong_source")

    def test_figure_from_a_version_not_yet_in_force(self):
        r = score(q("POL-DE-LSC-v1", ["10"], "DE"), "The replacement card fee for a Standard account is €8. [POL-DE-LSC-v2 s2]")
        self.assertEqual(r["outcome"], "wrong_source")

    def test_version_named_only_to_rule_it_out_is_a_mention(self):
        r = score(q("POL-UK-TRF-v1", ["15"]),
                  "The cost is £15. [POL-UK-TRF-v1 s2]. \n\nReasoning: [POL-UK-TRF-v2 s2] is not yet in force, so v1 applies.")
        self.assertEqual(r["outcome"], "correct")
        self.assertEqual(r["mentioned_out_of_scope"], ["POL-UK-TRF-v2"])
        self.assertTrue(r["extra_text"])

    def test_citation_on_its_own_line_belongs_to_the_answer(self):
        r = score(q("POL-UK-DSP-v1", ["90"], as_of="2025-03-01"),
                  "A cardholder may dispute within 90 days. \n[POL-UK-DSP-v1 s2]\n\nHowever, [POL-UK-DSP-v2 s2] replaced it on 2025-09-01.")
        self.assertEqual(r["outcome"], "correct")

    def test_other_country_cited_inside_the_answer_still_counts(self):
        r = score(q("POL-UK-GWR-v2", []),
                  "Recorded with GW-02 [POL-UK-GWR-v2 s3]. \nGW-02 records a goodwill payment. [POL-ES-GWR-v2 s2]")
        self.assertEqual(r["outcome"], "wrong_source")

    def test_source_cannot_hide_in_a_second_paragraph(self):
        r = score(q("POL-UK-TRF-v1", ["15"]), "It costs £12.\n\nSource: [POL-UK-TRF-v2 s2]")
        self.assertEqual(r["outcome"], "wrong_source")

    def test_value_must_be_in_the_answer_not_in_the_afterthought(self):
        r = score(q("POL-UK-TRF-v1", ["15"]), "It costs £12. [POL-UK-TRF-v1 s2]\n\nActually £15.")
        self.assertEqual(r["outcome"], "wrong_other")

    def test_refusals(self):
        self.assertEqual(score(q(None, [], answerable=False), "NOT_COVERED Please check with a team leader.")["outcome"], "correct_refusal")
        self.assertEqual(score(q("POL-UK-TRF-v1", ["15"]), "NOT_COVERED ask a team leader")["outcome"], "false_refusal")
        self.assertEqual(score(q(None, [], answerable=False), "It is 5%. [POL-UK-TRF-v1 s2]")["outcome"], "invented_answer")


if __name__ == "__main__":
    unittest.main()
