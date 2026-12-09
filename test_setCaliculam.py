import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pymupdf

import setCaliculam as generator


def reply(text):
    return SimpleNamespace(output_text=text, status="completed", id="test", usage=None)


class CurriculumTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "paper_1" / "source" / "original.pdf"
        self.source.parent.mkdir(parents=True)
        with pymupdf.open() as pdf:
            pdf.new_page()
            pdf.new_page()
            pdf.set_metadata({"title": "논문 원제"})
            pdf.save(self.source)
        patcher = patch.object(generator.genai, "Client")
        self.client = patcher.start().return_value
        self.addCleanup(patcher.stop)
        key = patch.object(generator, "get_api_key", return_value="test")
        key.start()
        self.addCleanup(key.stop)
        self.client.files.upload.return_value = SimpleNamespace(
            name="files/test", uri="https://example.org/file", state="ACTIVE"
        )
        self.generate = self.client.interactions.create

    def run_job(self, level="beginner", job="j1", **meta):
        return generator.generate_curricula("paper_1", level, job, documents_dir=self.root, **meta)

    def test_two_calls_metadata_and_overwrite(self):
        self.generate.side_effect = [reply("전체 1"), reply("입문 1")]
        paths = self.run_job(original_filename="연구 논문.pdf", uploaded_at="2026-12-09T10:30:00+09:00")
        self.assertEqual(self.generate.call_count, 2)
        self.assertEqual(self.generate.call_args.kwargs["input"][-1]["text"], paths["full"].read_text())
        self.assertEqual(paths["curriculum"], self.root / "paper_1/curriculum/beginner/j1/curriculum.md")
        self.assertEqual(json.loads(paths["paper"].read_text()), {
            "paperId": "paper_1", "title": "논문 원제", "originalFilename": "연구 논문.pdf",
            "uploadedAt": "2026-12-09T01:30:00+00:00",
            "sha256": hashlib.sha256(self.source.read_bytes()).hexdigest(), "pageCount": 2,
        })
        self.generate.side_effect = [reply("전체 2"), reply("입문 2")]
        self.run_job(title="수정된 원제")
        self.assertEqual(paths["full"].read_text(), "전체 2\n")
        self.assertEqual(paths["curriculum"].read_text(), "입문 2\n")
        meta = json.loads(paths["paper"].read_text())
        self.assertEqual(meta["title"], "수정된 원제")
        self.assertEqual(meta["uploadedAt"], "2026-12-09T01:30:00+00:00")
        self.assertEqual(meta["originalFilename"], "연구 논문.pdf")
        self.generate.side_effect = [reply("전체 3"), reply("심화")]
        other = self.run_job("expert", "j2")
        self.assertEqual(other["curriculum"].read_text(), "심화\n")
        self.assertEqual(paths["curriculum"].read_text(), "입문 2\n")
        self.assertEqual(self.generate.call_count, 6)

    def test_failed_generation_preserves_previous_files(self):
        self.generate.side_effect = [reply("전체"), reply("맞춤")]
        paths = self.run_job()
        before = {p: p.read_bytes() for p in paths.values()}
        self.generate.side_effect = [reply("새 전체"), reply("  ")]
        with self.assertRaises(RuntimeError):
            self.run_job()
        self.assertEqual(before, {p: p.read_bytes() for p in paths.values()})
        self.assertEqual(self.client.files.delete.call_count, 2)

    def test_invalid_input_avoids_generation(self):
        for level, job in [("invalid", "j"), ("expert", "../outside")]:
            with self.assertRaises(ValueError):
                self.run_job(level, job)
        self.generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
