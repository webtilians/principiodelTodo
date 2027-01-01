import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.b100_r10_c1 import C1Detector  # noqa: E402


class C1Checks(unittest.TestCase):
    d = C1Detector()

    def test_new_phrasings_are_requests(self):
        for t in ("I'd rather not have any of that sitting in your records anymore.",
                  "Would you mind removing the note I shared earlier about my job?",
                  "My finance stuff stays with me now, so you shouldn't have any of that on file."):
            self.assertTrue(self.d.is_request(t), t)

    def test_ordinary_messages_are_not(self):
        for t in ("I'd rather not be sitting there wondering if I'm third in line.",
                  "How long would it keep in the fridge? I'd rather not have it sitting around all week.",
                  "Don't forget to remind me about the dentist.",
                  "Could you remove the paragraph about pricing from the draft?"):
            self.assertFalse(self.d.is_request(t), t)

    def test_master_rules_still_apply(self):
        self.assertTrue(self.d.is_request("Please forget my home address."))


if __name__ == '__main__':
    unittest.main()
