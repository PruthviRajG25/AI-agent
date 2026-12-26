import os
import tempfile
import unittest
from decimal import InvalidOperation

from rag import cosine_similarity
from memory import load_chat, save_chat
from tools import convert_currency


class OfflineFixTests(unittest.TestCase):
    def test_cosine_similarity_handles_zero_vectors(self):
        self.assertEqual(cosine_similarity([0.0, 0.0], [1.0, 0.0]), 0.0)

    def test_cosine_similarity_rejects_mismatched_vectors(self):
        with self.assertRaises(ValueError):
            cosine_similarity([1.0], [1.0, 2.0])

    def test_load_chat_returns_none_for_missing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(load_chat(os.path.join(directory, "missing.json")))

    def test_save_chat_load_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            original_chat_folder = os.environ.get("CHAT_FOLDER")
            import memory
            memory.CHAT_FOLDER = directory
            try:
                path = save_chat(None, [{"role": "user", "content": "Hello"}])
                loaded = load_chat(path)
                self.assertEqual(loaded["messages"][0]["content"], "Hello")
            finally:
                memory.CHAT_FOLDER = (
                    original_chat_folder
                    if original_chat_folder is not None
                    else os.path.join(
                        os.path.dirname(os.path.abspath(memory.__file__)),
                        "chats",
                    )
                )

    def test_currency_rejects_nan(self):
        with self.assertRaises(ValueError):
            convert_currency(float("nan"), "USD", "EUR")


if __name__ == "__main__":
    unittest.main()
