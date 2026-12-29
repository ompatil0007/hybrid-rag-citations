import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))
from rag import HybridIndex, answer, chunk_text, SAMPLE_DOCS

class TestRAG(unittest.TestCase):
    def setUp(self):
        chunks = [c for d, t in SAMPLE_DOCS for c in chunk_text(d, t)]
        self.index = HybridIndex(chunks)
    def test_retrieves_relevant_doc_first(self):
        hits = self.index.search("refund working days")
        self.assertEqual(hits[0]["chunk"].doc_id, "refund-policy")
    def test_answer_has_citations(self):
        out = answer(self.index, "how long does a refund take?")
        self.assertFalse(out["abstained"])
        self.assertTrue(out["citations"])
        self.assertIn(out["citations"][0], out["answer"])
    def test_abstains_on_unknown(self):
        out = answer(self.index, "quantum chromodynamics lattice")
        self.assertTrue(out["abstained"])
    def test_chunking_overlap(self):
        chunks = chunk_text("d", " ".join(str(i) for i in range(100)), size=60, overlap=15)
        self.assertGreaterEqual(len(chunks), 2)
    def test_hybrid_scores_present(self):
        hit = self.index.search("warranty defects")[0]
        self.assertIn("bm25", hit); self.assertIn("dense", hit)

if __name__ == "__main__":
    unittest.main()
