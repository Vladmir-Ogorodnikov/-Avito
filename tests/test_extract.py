import unittest

from avito_price.extract import find_candidates


class FindCandidatesTests(unittest.TestCase):
    def candidates(self, text):
        return find_candidates(text)

    def test_digits_and_surface_preservation(self):
        text = "За 12,5к заберу сегодня"
        found = self.candidates(text)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["raw_text"], "12,5к")
        self.assertEqual(text[found[0]["start_char"]:found[0]["end_char"]], "12,5к")

    def test_missing_space_after_number(self):
        found = self.candidates("6000заберу")
        self.assertEqual([x["raw_text"] for x in found], ["6000"])

    def test_currency_and_grouped_digits(self):
        found = self.candidates("Есть 1 200 000 рублей, больше не потяну")
        self.assertEqual(found[0]["raw_text"], "1 200 000 рублей")

    def test_scale_abbreviations(self):
        found = self.candidates("Могу предложить 2 млн и 10т")
        self.assertEqual([x["raw_text"] for x in found], ["2 млн", "10т"])

    def test_scale_and_currency_chain(self):
        found = self.candidates("200 тысяч рублей")
        self.assertEqual([x["raw_text"] for x in found], ["200 тысяч рублей"])

    def test_prefix_scale(self):
        found = self.candidates("Хотя бы мил 5")
        self.assertEqual([x["raw_text"] for x in found], ["мил 5"])

    def test_fused_word_number(self):
        found = self.candidates("за двестиписят приеду")
        self.assertEqual([x["raw_text"] for x in found], ["двестиписят"])

    def test_number_words(self):
        found = self.candidates("Максимум три тысячи пятьсот")
        self.assertEqual([x["raw_text"] for x in found], ["три тысячи пятьсот"])

    def test_range(self):
        found = self.candidates("В пределах 45–50 тысяч")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["raw_text"], "45–50 тысяч")
        self.assertEqual(found[0]["candidate_type"], "range")

    def test_rate_unit(self):
        found = self.candidates("3500 за куб")
        self.assertEqual(found[0]["raw_text"], "3500 за куб")

    def test_none_on_non_numeric_text(self):
        self.assertEqual(self.candidates("Торг возможен? Дорого."), [])


if __name__ == "__main__":
    unittest.main()
