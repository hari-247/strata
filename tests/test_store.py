"""Integration tests for a disposable Postgres database."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from strata.index import install
from strata.pdf_index import sha
from strata.store import PostgresStore, chapter_for, connection, fuse, vector_literal


class RankingTests(unittest.TestCase):
    def test_fusion_rewards_agreement(self):
        a, b, c = ({"id": str(i)} for i in range(3))
        self.assertEqual(fuse([(1, [a, b]), (1, [c, b])], 1)[0]["id"], "1")

    def test_vector_and_chapter_bounds(self):
        self.assertEqual(chapter_for(258), 4)
        self.assertEqual(chapter_for(319), 5)
        for invalid in ([0, 0], [1], [float("nan"), 1]):
            with self.assertRaises(ValueError):
                vector_literal(invalid, 2)


@unittest.skipUnless(os.getenv("STRATA_TEST_DATABASE_URL"), "Set a disposable Postgres test database.")
class PostgresTests(unittest.TestCase):
    def test_import_search_and_crop(self):
        from unittest.mock import patch

        with TemporaryDirectory() as temp, patch.dict(os.environ, {
            "STRATA_DATABASE_URL": os.environ["STRATA_TEST_DATABASE_URL"],
        }):
            pdf = Path(temp)/"fixture.pdf"
            with pymupdf.open() as doc:
                page = doc.new_page()
                page.draw_rect((30, 30, 100, 100), fill=(0, 0.4, 0.5))
                doc.save(pdf)
            info = {"pdf_sha256": sha(pdf), "pdf_pages": 1, "embedding_digest": None,
                    "unpaired_eligible_regions": 0}
            front = [(f"T{x}-0", x, "Fixture") for x in (2, 3, 38)]
            fig = [("V1-1", 1, "Original plan of Dholavira", "figure 4.7", "", [20, 20, 110, 110], None)]
            vector = vector_literal([1]+[0]*1023, 1024)
            passages = [("P1", 258, 4, "text", "Dholavira consisted of three parts: citadel, middle town and lower town.", vector)]
            with connection() as db:
                db.execute("DROP TABLE IF EXISTS strata_passage,strata_frontmatter,strata_figure,strata_edition")
            install((info, "bge-m3", front, fig, passages))
            store = PostgresStore(pdf, None)
            with patch("strata.store.embed",return_value=[[1]+[0]*1023]):
                mode, hits = store.passages("Dholavira divided", None, 4, 4)
                self.assertEqual((mode, hits[0]["id"]), ("hybrid", "P1"))
                self.assertEqual(store.passages("Dholavira divided", None, 5, 4)[1], [])
            self.assertEqual(store.figures("Show Figure 4.7", 1)[0]["id"], "V1-1")
            self.assertEqual(store.figure("V1-1")[1][:8], b"\x89PNG\r\n\x1a\n")
            with self.assertRaises(ValueError):
                install(({**info, "pdf_sha256":"0"*64}, "bge-m3", front, fig, passages))
            self.assertEqual(store.overview([2])[0]["id"], "T2-0")


if __name__ == "__main__":
    unittest.main()
