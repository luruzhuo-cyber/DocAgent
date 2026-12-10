import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf
from fastapi.testclient import TestClient
from docagent import api


class PdfTextLayerTests(unittest.TestCase):
    def test_real_pdf_words_and_rotated_coordinates(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.pdf"
            with pymupdf.open() as doc:
                page = doc.new_page()
                page.insert_text((90, 100), "Evidence anchor")
                page.set_rotation(90)
                doc.save(path)
            with patch.object(api, "pdf_path", return_value=path), TestClient(
                api.app
            ) as c:
                url = "/library/papers/paper-test/pages/"
                response = c.get(url + "1/text")
                self.assertEqual(response.status_code, 200)
                words = response.json()["words"]
                self.assertEqual(
                    [word["text"] for word in words], ["Evidence", "anchor"]
                )
                self.assertTrue(all(0 <= w["x"] < 1 and 0 <= w["y"] < 1 for w in words))
                self.assertAlmostEqual(words[0]["x"], words[1]["x"], places=4)
                self.assertLess(words[0]["y"], words[1]["y"])
                self.assertEqual(c.get(url + "2/text").status_code, 404)
