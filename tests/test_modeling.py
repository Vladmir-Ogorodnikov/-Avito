import unittest

from avito_price.modeling import make_candidates


class CandidateModelingTests(unittest.TestCase):
    def test_top_of_range_can_be_selected(self):
        messages = [{"side": False, "text": "В пределах 45–50 тысяч, готов обсудить."}]
        candidates = make_candidates("007", "Goods", messages)
        raw_texts = {candidate.raw_text for candidate in candidates}
        self.assertIn("50 тысяч", raw_texts)
        self.assertIn("45–50 тысяч", raw_texts)

    def test_seller_messages_are_not_answer_candidates(self):
        messages = [
            {"side": True, "text": "Могу отдать за 14000"},
            {"side": False, "text": "Дорого"},
        ]
        candidates = make_candidates("008", "Goods", messages)
        self.assertEqual(candidates, [])

    def test_context_words_are_available_for_model(self):
        messages = [{"side": False, "text": "Мой максимум 12 тысяч."}]
        candidates = make_candidates("009", "Goods", messages)
        raw_texts = {candidate.raw_text for candidate in candidates}
        self.assertIn("12 тысяч", raw_texts)
        self.assertIn("максимум 12 тысяч", raw_texts)

    def test_negation_and_extra_words_are_marked(self):
        messages = [{"side": False, "text": "За 4000 не готов. За 3000 заберу."}]
        candidates = make_candidates("010", "Goods", messages)
        rejected = next(candidate for candidate in candidates if candidate.raw_text == "4000")
        accepted = next(candidate for candidate in candidates if candidate.raw_text == "3000")
        self.assertIn("PRICE_NEGATION", rejected.as_document())
        self.assertIn("PRICE_ACCEPTANCE", accepted.as_document())

        extra = make_candidates("011", "Goods", [{"side": False, "text": "За 60 сегодня заберу"}])
        long_candidate = next(candidate for candidate in extra if candidate.raw_text == "60 сегодня")
        self.assertIn("EXTRA_WORDS_IN_OUTPUT", long_candidate.as_document())


if __name__ == "__main__":
    unittest.main()
