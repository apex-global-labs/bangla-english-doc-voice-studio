import unittest
from engine import parse_script, split_long_text

class ScriptParsingTests(unittest.TestCase):
    def test_auto_detects_bengali_and_english(self):
        parts = parse_script("This is English. বাংলা বাক্য।", "Auto-detect")
        self.assertEqual([p.language for p in parts], ["en", "bn"])

    def test_emotion_and_pause_tags(self):
        parts = parse_script("[sad]A sad line.[pause=1.5s][en]A second line.", "Auto-detect")
        self.assertEqual(parts[0].emotion, "sad")
        self.assertEqual(parts[0].pause_after, 1.5)
        self.assertEqual(parts[1].language, "en")

    def test_long_text_is_bounded(self):
        chunks = split_long_text("word " * 300, 220)
        self.assertTrue(chunks)
        self.assertTrue(all(len(chunk) <= 220 for chunk in chunks))

    def test_forced_language(self):
        parts = parse_script("বাংলা line", "English")
        self.assertEqual(parts[0].language, "en")

if __name__ == "__main__":
    unittest.main()
