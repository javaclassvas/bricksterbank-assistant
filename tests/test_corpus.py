"""Checks that the synthetic corpus and its ground truth agree with each other.

Run from the takehome folder:  python3 -m unittest discover -s tests -v
"""
import os
import sys
import unittest
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bb_corpus as bb  # noqa: E402

DOCS = bb.build_documents()
BY_ID = {d["doc_id"]: d for d in DOCS}
EVAL = bb.build_eval_set()


def other_answers(row, pick):
    """Answers the same question would get from other versions of the same policy."""
    spec = [s for s in bb.EVAL_SPEC if bb.TOPICS[s[1]]["questions"][s[3]]["q"] == row["question"]
            and s[2] == row["country"]][0]
    topic, qkey = spec[1], spec[3]
    country = "GLOBAL" if bb.TOPICS[topic]["countries"] == ["GLOBAL"] else row["country"]
    out = []
    for version, eff, _o, _n in bb.versions_of(topic, country):
        if pick(eff):
            out.append(bb.fill(bb.TOPICS[topic]["questions"][qkey]["a"], bb.facts_of(topic, country, version)))
    return out


class CorpusTests(unittest.TestCase):
    def test_document_ids_are_unique(self):
        self.assertEqual(len(BY_ID), len(DOCS))

    def test_no_placeholder_survives_rendering(self):
        for d in DOCS:
            self.assertNotIn("{", d["markdown"], d["doc_id"])
            self.assertNotIn("}", d["markdown"], d["doc_id"])

    def test_no_em_dashes(self):
        for d in DOCS:
            self.assertNotIn("\u2014", d["markdown"], d["doc_id"])

    def test_versions_are_contiguous_and_dates_increase(self):
        for topic, t in bb.TOPICS.items():
            for country in t["countries"]:
                versions = bb.versions_of(topic, country)
                self.assertEqual([v for v, *_ in versions], list(range(1, len(versions) + 1)))
                dates = [eff for _v, eff, _o, _n in versions]
                self.assertEqual(dates, sorted(set(dates)), (topic, country))

    def test_every_policy_has_exactly_one_version_in_force_today(self):
        for topic, t in bb.TOPICS.items():
            for country in t["countries"]:
                self.assertIsNotNone(bb.version_valid_on(topic, country), (topic, country))

    def test_corpus_shape(self):
        status = Counter()
        for topic, t in bb.TOPICS.items():
            for country in t["countries"]:
                live = bb.version_valid_on(topic, country)
                for version, eff, _o, _n in bb.versions_of(topic, country):
                    status["upcoming" if eff > bb.AS_OF else "current" if version == live else "superseded"] += 1
        self.assertEqual(dict(status), {"current": 44, "superseded": 11, "upcoming": 3})
        self.assertEqual(len(DOCS), 58)

    def test_front_matter_round_trip(self):
        for d in DOCS:
            meta, body = bb.parse_front_matter(d["markdown"])
            self.assertEqual(meta["doc_id"], d["doc_id"])
            self.assertEqual(meta["policy_id"], d["policy_id"])
            self.assertEqual(int(meta["version"]), d["version"])
            self.assertEqual(meta["effective_from"], d["effective_from"])
            self.assertNotIn("effective_to", meta)   # derived downstream, never stored in the file
            self.assertTrue(body.startswith("# "))


class ChunkingTests(unittest.TestCase):
    def test_one_chunk_per_section_with_context_header(self):
        for d in DOCS:
            chunks = bb.chunk_markdown(d["markdown"])
            self.assertEqual([c["section_no"] for c in chunks], [1, 2, 3, 4, 5, 6], d["doc_id"])
            for c in chunks:
                self.assertTrue(c["text"].startswith("%s (%s) > " % (d["title"], bb.COUNTRIES[d["country"]]["name"])))
                self.assertEqual(c["part_no"], 1)

    def test_long_section_is_split_on_paragraphs(self):
        para = " ".join(["word"] * 100)
        md = "# T\n\n## 1. Long\n\n" + "\n\n".join([para] * 5) + "\n"
        chunks = bb.chunk_markdown(md, max_words=220)
        self.assertEqual([c["part_no"] for c in chunks], [1, 2, 3])
        self.assertTrue(all(len(c["text"].split()) <= 220 + 6 for c in chunks))

    def test_chunk_sizes_are_small_enough_to_embed(self):
        sizes = [len(c["text"].split()) for d in DOCS for c in bb.chunk_markdown(d["markdown"])]
        self.assertEqual(len(sizes), 58 * 6)
        self.assertLess(max(sizes), 220)


class EvalSetTests(unittest.TestCase):
    def test_ids_unique_and_categories_as_designed(self):
        self.assertEqual(len({r["question_id"] for r in EVAL}), len(EVAL))
        self.assertEqual(dict(Counter(r["category"] for r in EVAL)), {
            "direct": 22, "version_trap": 11, "upcoming_trap": 3, "tier_trap": 7, "exact_code": 7,
            "global_doc": 6, "historical": 4, "unanswerable_country": 4, "unanswerable_topic": 5})

    def test_answerable_rows_point_at_a_real_chunk_that_states_the_key_values(self):
        for r in EVAL:
            if not r["answerable"]:
                self.assertIsNone(r["expected_doc_id"])
                continue
            doc = BY_ID[r["expected_doc_id"]]
            chunk_ids = {"%s#s%dp%d" % (doc["doc_id"], c["section_no"], c["part_no"]): c["text"]
                         for c in bb.chunk_markdown(doc["markdown"])}
            self.assertIn(r["expected_chunk_id"], chunk_ids, r["question_id"])
            for value in r["key_values"]:
                self.assertTrue(bb.contains_value(chunk_ids[r["expected_chunk_id"]], value),
                                "%s: %r not in %s" % (r["question_id"], value, r["expected_chunk_id"]))
                self.assertTrue(bb.contains_value(r["expected_answer"], value), r["question_id"])

    def test_group_policies_are_expected_for_any_country(self):
        for r in EVAL:
            if r["category"] == "global_doc":
                self.assertTrue(r["expected_doc_id"].startswith("POL-GRP-"))

    def test_version_trap_has_an_older_version_with_a_different_answer(self):
        for r in EVAL:
            if r["category"] == "version_trap":
                current_from = BY_ID[r["expected_doc_id"]]["effective_from"]
                older = other_answers(r, lambda eff: eff < current_from)
                self.assertTrue(older and all(a != r["expected_answer"] for a in older), r["question_id"])

    def test_upcoming_trap_has_a_future_version_with_a_different_answer(self):
        for r in EVAL:
            if r["category"] == "upcoming_trap":
                future = other_answers(r, lambda eff: eff > bb.AS_OF)
                self.assertTrue(future and all(a != r["expected_answer"] for a in future), r["question_id"])

    def test_historical_rows_expect_a_superseded_version(self):
        for r in EVAL:
            if r["category"] == "historical":
                self.assertLess(r["as_of"], bb.AS_OF)
                self.assertTrue(r["expected_doc_id"].endswith("-v1"), r["question_id"])

    def test_unanswerable_country_rows_have_no_policy_in_that_country(self):
        ids = {(d["topic"], d["country"]) for d in DOCS}
        for cat, topic, country, _q, _a in bb.EVAL_SPEC:
            if cat == "unanswerable_country":
                self.assertNotIn((topic, country), ids)
                self.assertTrue(any(t == topic for t, _c in ids))   # but it does exist elsewhere


class ValueCheckTests(unittest.TestCase):
    def test_numbers_compare_as_numbers(self):
        self.assertTrue(bb.contains_value("The fee is £7.5 per card.", "7.50"))
        self.assertTrue(bb.contains_value("Up to 25,000 euros a day.", "25,000"))
        self.assertTrue(bb.contains_value("Up to €25000 a day.", "25,000"))
        self.assertFalse(bb.contains_value("Within 100 days.", "10"))
        self.assertFalse(bb.contains_value("The fee is 2.99%.", "2.75"))

    def test_non_numeric_values_compare_as_text(self):
        self.assertTrue(bb.contains_value("Before 14:30 London time.", "14:30"))
        self.assertFalse(bb.contains_value("Before 15:00 CET.", "14:30"))


if __name__ == "__main__":
    unittest.main()
