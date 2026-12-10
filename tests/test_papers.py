import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from docagent.papers import Paper, deduplicate, import_paper


class PaperTests(unittest.TestCase):
    def test_dedup_across_sources_prefers_pdf(self):
        rows = [
            Paper(
                "Terrain Adaptation",
                "摘要",
                "OpenAlex",
                "https://doi.org/10.1/x",
                doi="10.1/x",
            ),
            Paper(
                "Terrain Adaptation!",
                "",
                "arXiv",
                "https://arxiv.org/abs/2410.00001",
                pdf="https://arxiv.org/pdf/2410.00001",
                arxiv="2410.00001",
            ),
        ]
        result = deduplicate(rows)
        self.assertEqual(len(result), 1)
        self.assertTrue(result[0].pdf)
        self.assertEqual(result[0].doi, "10.1/x")

    def test_abstract_and_full_text_are_distinct_and_idempotent(self):
        with tempfile.TemporaryDirectory() as root:
            paper = Paper(
                "Terrain adaptation",
                "摘要证据",
                "arXiv",
                "https://arxiv.org/abs/2410.00001",
                arxiv="2410.00001",
            )
            result = import_paper(Path(root), paper)
            self.assertEqual(result["status"], "abstract")
            self.assertFalse(list(Path(root).glob("*.pdf")))
            paper.pdf = "https://arxiv.org/pdf/2410.00001"
            with patch("docagent.papers.fetch_pdf", return_value=b"%PDF-fake"), patch(
                "docagent.papers.parse_document", return_value="## 第 1 页\n正文"
            ):
                self.assertEqual(import_paper(Path(root), paper)["status"], "full_text")
                self.assertTrue(import_paper(Path(root), paper)["already_present"])
            self.assertEqual(len(list(Path(root).glob("*.md"))), 1)
            self.assertEqual(len(list(Path(root).glob("*.pdf"))), 1)


    def test_public_pdf_fallback_upgrades_existing_abstract(self):
        from docagent.papers import openalex_pdfs

        good = "https://research.cbs.dk/files/123/manuscript.pdf"
        first = "https://arxiv.org/pdf/1912.09104"
        self.assertEqual(openalex_pdfs({
            "best_oa_location": {"pdf_url": first},
            "locations": [
                {"is_oa": True, "pdf_url": "https://arxiv.org.evil.example/doc.pdf"},
                {"is_oa": True, "landing_page_url": good},
            ],
        }), (first, good))
        with tempfile.TemporaryDirectory() as root:
            paper = Paper("Example work", "Abstract only", "OpenAlex", "https://doi.org/10.1/test")
            self.assertEqual(import_paper(Path(root), paper)["status"], "abstract")
            paper.pdf, paper.pdf_alternatives = first, (good,)
            with patch("docagent.papers.fetch_pdf", side_effect=[ValueError("Not a PDF"), b"%PDF-public"]) as download, patch(
                "docagent.papers.parse_document", return_value="Full text"
            ):
                record = import_paper(Path(root), paper)
            self.assertEqual(download.call_count, 2)
            self.assertEqual(record["status"], "full_text")
            self.assertEqual(record["pdf"], good)


    def test_arxiv_retries_after_read_timeout(self):
        import httpx
        from docagent.papers import search_arxiv

        response = httpx.Response(200, content=b'<feed xmlns="http://www.w3.org/2005/Atom"/>', request=httpx.Request("GET", "https://export.arxiv.org"))
        with patch.object(search_arxiv, "next_request", 0, create=True), patch("time.sleep"), patch(
            "docagent.papers.httpx.get", side_effect=[httpx.ReadTimeout("timed out"), response]
        ) as get:
            self.assertEqual(search_arxiv("causal inference"), [])
            self.assertEqual(get.call_count, 2)

    def test_verified_working_paper_fallback_labels_actual_version(self):
        with tempfile.TemporaryDirectory() as root:
            paper = Paper("Nonrandom Exposure to Exogenous Shocks", "Abstract", "OpenAlex",
                          "https://doi.org/10.3982/ECTA19367", doi="10.3982/ECTA19367",
                          pdf="https://pmc.ncbi.nlm.nih.gov/example.pdf")
            with patch("docagent.papers.fetch_pdf", side_effect=[ValueError("HTML"), ValueError("HTML"), b"%PDF-institution"]) as download, patch(
                "docagent.papers.parse_document", return_value="## 第 1 页\n公开版本"
            ):
                record = import_paper(Path(root), paper)
            self.assertEqual(download.call_count, 3)
            self.assertEqual(record["status"], "full_text")
            self.assertIn("BFI 工作论文版", record["pdf_version"])
            self.assertIn(record["pdf"], (Path(root) / (record["id"] + ".md")).read_text(encoding="utf8"))