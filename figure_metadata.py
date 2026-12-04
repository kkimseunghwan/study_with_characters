"""Match PDF image regions to printed captions and source paragraphs (PDF points)."""

import re
from collections import defaultdict

import pymupdf


# Keep identifiers as strings so that Table IV and Figure S2 retain their notation.
NUMBER = r"(?:[A-Z]?\d+(?:[.-]\d+)*[a-z]?|[IVXLCDM]+)"
LABEL_TYPES = {
    'figure': ('figure', 'figures', 'fig', 'fig.', 'figs', 'figs.', '그림'),
    'table': ('table', 'tables', 'tab', 'tab.', '표'),
    'scheme': ('scheme', 'schemes', '도식'),
    'plate': ('plate', 'plates', '도판'),
    'diagram': ('diagram', 'diagrams', '도해'),
}
ALIASES = {alias: kind for kind, aliases in LABEL_TYPES.items() for alias in aliases}
PREFIX = '|'.join(re.escape(s) for s in sorted(ALIASES, key=len, reverse=True))
LABEL = re.compile(
    rf"(?<![\w])(?P<kind>{PREFIX})\s*"
    rf"(?P<number>{NUMBER})(?![A-Za-z0-9])", re.IGNORECASE | re.ASCII
)
CAPTION_SEPARATOR = re.compile(r"^\s*[:.：)–—-]")
BODY_START = re.compile(
    r"^(?:shows?|illustrates?|summari[sz]es?|describes?|lists?|compares?|"
    r"depicts?|presents?|reports?|contains?|gives?|provides?|is|are|was|were|"
    r"and|in|of|에서|은|는|와|과|을|를|에)", re.I
)


def identity(match):
    kind = match['kind'].lower()
    return ALIASES[kind], match['number'].upper()


NEXT_NUMBER = re.compile(
    rf"\s*(?P<join>,(?:\s*and)?|and|및|와|과|[–—-])\s*"
    rf"(?P<number>{NUMBER})(?![A-Za-z0-9])", re.I | re.ASCII
)


def mentioned_keys(paragraph):
    for match in LABEL.finditer(paragraph):
        kind, previous = identity(match)
        plural = match['kind'].lower().rstrip('.') in {'figures', 'figs', 'tables', 'schemes', 'plates', 'diagrams'}
        if plural and re.fullmatch(r'\d+-\d+', previous):
            first, last = map(int, previous.split('-'))
            if 0 < last - first <= 100:
                for index in range(first, last):
                    yield kind, str(index)
                previous = str(last)
        yield kind, previous
        # Plural English labels can introduce a list, e.g. "Figures 2, 4 and 5".
        if not plural:
            continue
        pos = match.end()
        while following := NEXT_NUMBER.match(paragraph, pos):
            number = following['number'].upper()
            if following['join'] in {'–', '—', '-'} and previous.isdigit() and number.isdigit():
                if 0 < int(number) - int(previous) <= 100:
                    for index in range(int(previous) + 1, int(number)):
                        yield kind, str(index)
            yield kind, number
            previous, pos = number, following.end()


def text_groups(page):
    """PDF text blocks can contain two side-by-side captions on the same baseline."""
    data = page.get_text('dict', flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
    for block in data['blocks']:
        if block['type'] != 0:
            continue
        lines = []
        box = pymupdf.Rect()
        for line in block['lines']:
            text = ''.join(span['text'] for span in line['spans']).strip()
            if not text:
                continue
            line_box = pymupdf.Rect(line['bbox'])
            if lines and (LABEL.match(text) or line_box.x0 > box.x1 + 12
                          or line_box.x1 < box.x0 - 12):
                yield lines, box
                lines, box = [], pymupdf.Rect()
            lines.append(text)
            box |= line_box
        if lines:
            yield lines, box


def read_document_text(doc):
    """Keep printed captions separate from paragraphs that refer to them."""
    by_page = []
    references = defaultdict(list)
    for page in doc:
        captions = []
        for lines, box in text_groups(page):
            paragraph = ' '.join(lines)
            match = LABEL.match(lines[0])
            if match:
                tail = lines[0][match.end():]
                # Unpunctuated prose such as "Table 2 summarizes ..." is a reference.
                if (not tail.strip() or CAPTION_SEPARATOR.match(tail)
                        or (tail.startswith(' ') and not BODY_START.match(tail.strip())
                            and (tail.strip()[0].isupper() or '가' <= tail.strip()[0] <= '힣'))):
                    captions.append({
                        'key': identity(match), 'label': match[0], 'text': paragraph,
                        'box': box,
                    })
                    continue
            for key in dict.fromkeys(mentioned_keys(paragraph)):
                references[key].append({
                    'page': page.number + 1, 'bbox': list(box), 'text': paragraph,
                })
        by_page.append(captions)
    return by_page, references


def horizontal_overlap(a, b):
    return max(0, min(a.x1, b.x1) - max(a.x0, b.x0)) / max(1, min(a.width, b.width))


def caption_for(region, captions):
    """Allow side-by-side panels to share a caption; abstain on near ties."""
    ranked = []
    for caption in captions:
        box = caption['box']
        if horizontal_overlap(region, box) < 0.45:
            continue
        # Some drawing clusters contain the first lines of their own caption.
        if box.y0 >= region.y1 - min(36, region.height * 0.2):
            gap = max(0, box.y0 - region.y1)
        elif box.y1 <= region.y0 + min(20, region.height * 0.2):
            gap = max(0, region.y0 - box.y1)
        else:
            continue
        if gap <= 80:
            ranked.append((gap, caption))
    ranked.sort(key=lambda item: item[0])
    if not ranked:
        return None, 'no_caption'
    if len(ranked) > 1 and ranked[1][0] - ranked[0][0] <= 8:
        return None, 'ambiguous'
    return ranked[0][1], 'matched'


def ruled_tables(page, captions):
    """Include tables with separated horizontal rules missed by drawing clusters."""
    table_captions = [c['box'] for c in captions if c['key'][0] == 'table']
    if not table_captions:
        return []
    rules = sorted((path['rect'] for path in page.get_drawings()
                    if path['rect'].width >= 40 and path['rect'].height <= 1.5),
                   key=lambda rect: rect.y0)
    tables = []
    for caption in table_captions:
        for below in (True, False):
            nearby = [r for r in rules if horizontal_overlap(r, caption) >= 0.5
                      and (r.y0 >= caption.y1 if below else r.y1 <= caption.y0)]
            if not below:
                nearby.reverse()
            if not nearby:
                continue
            first = nearby[0]
            if min(abs(first.y0 - caption.y1), abs(first.y1 - caption.y0)) > 24:
                continue
            last = first
            for rule in nearby[1:]:
                if abs(rule.x0 - first.x0) > 4 or abs(rule.x1 - first.x1) > 4:
                    continue
                if abs(rule.y0 - last.y0) > 85:
                    break
                last = rule
            if abs(last.y0 - first.y0) >= 22:
                tables.append(pymupdf.Rect(first.x0, min(first.y0, last.y0),
                                           first.x1, max(first.y1, last.y1)))
    return tables


def metadata_for(filename, page, clip, caption, status, references):
    kind, number = caption['key'] if caption else (None, None)
    return {
        'image_path': filename, 'page': page.number + 1, 'bbox': list(clip),
        'match_status': status, 'type': kind, 'number': number,
        'label': caption['label'] if caption else None,
        'caption': caption['text'] if caption else None,
        'caption_bbox': list(caption['box']) if caption else None,
        'mentions': references.get((kind, number), []),
    }


def panel_layout(page, regions, captions):
    """Assign nearby short text lines to a single panel in unrotated coordinates."""
    expanded = [pymupdf.Rect(r) for r in regions]
    candidates = [[] for _ in regions]
    data = page.get_text('dict', flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
    for block in data['blocks']:
        for line in block.get('lines', []):
            box = pymupdf.Rect(line['bbox'])
            text = ''.join(span['text'] for span in line['spans']).strip()
            if not text or any(box.intersects(c['box']) for c in captions):
                continue
            distances = []
            for i, r in enumerate(regions):
                dx = max(r.x0 - box.x1, box.x0 - r.x1, 0)
                dy = max(r.y0 - box.y1, box.y0 - r.y1, 0)
                if dy <= 18 and horizontal_overlap(r, box) >= 0.5:
                    distances.append((dy, i))
                elif dx <= 10 and min(r.y1, box.y1) - max(r.y0, box.y0) >= box.height / 2:
                    distances.append((dx, i))
            if not distances:
                continue
            distances.sort()
            distance, index = distances[0]
            if len(distances) > 1 and distances[1][0] - distance < 3:
                continue
            region = regions[index]
            if region.contains(box):
                continue
            # Preserve uncertain adjacent text for review without asserting a caption.
            candidates[index].append({'text': text, 'bbox': list(box)})
            if (len(text) <= 64 and box.width <= max(region.width * 2.0, 75)
                    and not text.endswith(('.', '。')) and len(block['lines']) <= 4):
                expanded[index] |= box
    return expanded, candidates
