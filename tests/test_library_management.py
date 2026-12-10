import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from docagent import api
from docagent.config import Settings


class LibraryManagementTests(unittest.TestCase):
    def test_paper_and_personal_document_lifecycle(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "sample.md").write_text("BuiltInSample", encoding="utf8")
            papers = root / "papers"
            papers.mkdir()
            pid = "paper-" + "0" * 20
            (papers / (pid + ".md")).write_text("EvidenceKeyword", encoding="utf8")
            (papers / (pid + ".pdf")).write_bytes(b"%PDF-fixture")
            (papers / (pid + ".json")).write_text(
                json.dumps(
                    {
                        "id": pid,
                        "title": "Test Paper",
                        "status": "full_text",
                        "url": "https://arxiv.org/abs/2410.00001",
                        "abstract": "",
                    }
                ),
                encoding="utf8",
            )
            settings = Settings(corpus_dir=str(root), db_path=str(root / "test.db"))
            with patch.object(
                api, "load_settings", return_value=settings
            ), patch.object(api, "_engine", None), TestClient(api.app) as client:
                self.assertEqual(client.get("/documents").json()["documents"], [])
                self.assertFalse(
                    api.get_engine().retriever.search("BuiltInSample")["hits"]
                )
                upload = client.put(
                    "/documents/upload?filename=mine.txt", content=b"Personal notes"
                )
                upload.raise_for_status()
                for kind, item_id in (
                    ("papers", pid),
                    ("documents", upload.json()["id"]),
                ):
                    group = "/library/" + kind + "/groups"
                    item = "/library/" + kind + "/items/" + item_id
                    client.post(group, json={"name": "Reading"}).raise_for_status()
                    client.put(
                        item, json={"group": "Reading", "note": "Review the methods"}
                    ).raise_for_status()
                    self.assertEqual(
                        client.get(item).json()["note"], "Review the methods"
                    )
                    client.delete(group, params={"name": "Reading"}).raise_for_status()
                    self.assertEqual(client.get(item).json()["group"], "")
                    self.assertEqual(
                        client.get(item).json()["note"], "Review the methods"
                    )
                self.assertEqual(
                    client.get("/library/papers/" + pid + "/pdf").content,
                    b"%PDF-fixture",
                )
                client.delete("/library/papers/" + pid).raise_for_status()
                self.assertFalse(
                    api.get_engine().retriever.search("EvidenceKeyword")["hits"]
                )
                self.assertEqual(client.get("/papers").json()["papers"], [])
                self.assertFalse((papers / (pid + ".pdf")).exists())
                self.assertEqual(len(client.get("/documents").json()["documents"]), 1)
