import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

import getFigure
from figure_metadata import caption_for, mentioned_keys


class FigureMetadataTests(unittest.TestCase):
    def test_number_namespaces_and_other_page_references(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'sample.pdf'
            with pymupdf.open() as doc:
                page = doc.new_page()
                for x in (50, 320):
                    page.draw_rect((x, 80, x + 90, 145), fill=(0, 0, 1))
                page.insert_text((50, 162), 'Figure 4: Architecture.')
                page.insert_text((320, 162), 'Table 4: Measurements.')
                page.set_rotation(90)
                page = doc.new_page()
                page.insert_text((50, 90), 'Figure 4 shows the architecture.')
                page.insert_text((50, 160), 'We report values in Table 4.')
                page.draw_rect((50, 400, 130, 460), fill=(0, 0, 1))
                doc.save(source)

            out = root / 'images'
            with patch.object(getFigure, 'PREVIEW_LIMIT', 0):
                getFigure.extract_pdfs(source, out)
            records = json.loads((out / 'metadata.json').read_text())['images']
            figure, table, unknown = records
            self.assertEqual([figure['label'], table['label']], ['Figure 4', 'Table 4'])
            self.assertEqual(figure['mentions'][0]['text'], 'Figure 4 shows the architecture.')
            self.assertEqual(table['mentions'][0]['page'], 2)
            self.assertEqual(len(table['mentions']), 1)
            self.assertEqual(unknown['match_status'], 'no_caption')
            self.assertIsNone(unknown['number'])
            for record in records:
                pix = pymupdf.Pixmap(str(out / record['image_path']))
                self.assertEqual(pix.pixel(pix.width // 2, pix.height // 2), (0, 0, 255))

    def test_sample_panel_titles_and_shared_caption(self):
        source = Path(__file__).parent / '_documents/paper_1/source/original.pdf'
        with tempfile.TemporaryDirectory() as temp, pymupdf.open(source) as paper:
            root = Path(temp)
            sample = root / 'page.pdf'
            with pymupdf.open() as doc:
                doc.insert_pdf(paper, from_page=3, to_page=3)
                doc.save(sample)
            with patch.object(getFigure, 'PREVIEW_LIMIT', 0):
                getFigure.extract_pdfs(sample, root)
            manifest = json.loads((root / 'metadata.json').read_text())
            group, = manifest['groups']
            self.assertTrue((root / group['image_path']).is_file())
            self.assertEqual(group['label'], 'Figure 2')
            page = paper[3]
            titles = [page.search_for(title)[0] for title in
                      ('Multi-Head Attention', 'Scaled Dot-Product Attention')]
            panels = manifest['images']
            self.assertEqual(len(panels), 2)
            for i, panel in enumerate(panels):
                box = pymupdf.Rect(panel['bbox'])
                self.assertTrue(box.contains(titles[i]))
                self.assertFalse(box.intersects(titles[1-i]))
                self.assertEqual(panel['group_image'], group['image_path'])
                self.assertTrue(pymupdf.Rect(group['bbox']).contains(box))
            self.assertTrue(pymupdf.Rect(group['bbox']).contains(panels[0]['caption_bbox']))

    def test_competing_captions_and_grouped_references(self):
        region = pymupdf.Rect(10, 50, 110, 150)
        captions = [{'box': pymupdf.Rect(10, y, 100, y + 10)} for y in (30, 160)]
        self.assertEqual(caption_for(region, captions), (None, 'ambiguous'))
        self.assertEqual(set(mentioned_keys('See Figs. 2–4 and 6, plus Table 2.')),
                         {('figure', n) for n in ('2', '3', '4', '6')} | {('table', '2')})


if __name__ == '__main__':
    unittest.main()
