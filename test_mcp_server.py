import unittest
from unittest.mock import patch

import mcp_server


class McpServerTests(unittest.TestCase):
    def test_lexical_knowledge_search_returns_leave_passage(self):
        matches = mcp_server._lexical_search("How many casual leave days?", top_k=3)
        self.assertTrue(matches)
        self.assertEqual(matches[0]["source"], "leave_policy.txt")

    def test_knowledge_search_returns_citations_without_rag(self):
        with patch("rag.search", side_effect=RuntimeError("Ollama unavailable")):
            result = mcp_server.search_knowledge_base("sick leave")
        self.assertIn("leave_policy.txt", result)
        self.assertIn("[", result)

    def test_weather_rejects_empty_city(self):
        with self.assertRaises(ValueError):
            mcp_server.get_weather(" ")

    def test_weather_returns_live_result(self):
        with patch("mcp_server.get_city_weather", return_value="Bangalore: 25 C"):
            self.assertEqual(mcp_server.get_weather("Bangalore"), "Bangalore: 25 C")


if __name__ == "__main__":
    unittest.main()
