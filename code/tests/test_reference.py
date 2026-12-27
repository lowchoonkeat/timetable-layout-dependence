"""Reference parser on small synthetic PDF pages (half cells, shared baseline, rooms not printed)."""
import unittest

import pymupdf

from stairauto import realtruth

SLOTS = ['8:30 - 10:00', '10:00 - 11:30', '11:30 - 1:00', '1:00 - 2:30', '2:30 - 4:00', '4:00 - 5:30',
         '5:30 - 7:00', '7:00 - 8:30']


def page_with(cells):
    """cells: list of (row, col, half, [(dx, dy, text)]); returns (doc, page)."""
    doc = pymupdf.open()
    page = doc.new_page(width=900, height=500)
    xs = [10, 40] + [40 + 105 * i for i in range(1, 9)]
    ys = [90, 130] + [130 + 50 * i for i in range(1, 6)]
    for x in xs:
        page.draw_line((x, ys[0]), (x, ys[-1]))
    for y in ys:
        page.draw_line((xs[0], y), (xs[-1], y))
    for i, slot in enumerate(SLOTS):
        page.insert_text((xs[1 + i] + 10, 110), slot, fontsize=7)
    for i, day in enumerate(('Mo', 'Tu', 'We', 'Th', 'Fr')):
        page.insert_text((18, ys[1 + i] + 28), day, fontsize=7)
    for row, col, half, texts in cells:
        x0, y0 = xs[1 + col], ys[1 + row]
        if half:
            page.draw_line((x0, y0 + 25), (x0 + 105, y0 + 25))
            y0 += 25 if half == 'bottom' else 0
        for dx, dy, text in texts:
            page.insert_text((x0 + dx, y0 + dy), text, fontsize=6)
    return doc, page


def right(text, width=105, size=6):
    return width - 2 - pymupdf.get_text_length(text, fontsize=size)


class ReferenceParser(unittest.TestCase):
    def test_half_cell_room_on_course_baseline(self):
        # teacher and room share one baseline directly under the course line (the round-1 false exclusion)
        doc, page = page_with([(0, 0, 'top', [(2, 7, 'Investment Management'), (20, 15, 'MS-Dr. Someone'),
                                               (right('D-13'), 15, 'D-13')])])
        events, excluded = realtruth.parse_page(page)
        self.assertEqual(excluded, [])
        self.assertEqual((events[0]['course'], events[0]['venue'], events[0]['half']),
                         ('Investment Management', 'D-13', 'top'))

    def test_half_cell_wrapped_course_shares_baseline_with_room(self):
        doc, page = page_with([(1, 2, 'bottom', [(2, 9, 'Oil and Gas Production'), (2, 16, 'and Processing'),
                                                  (right('N-2'), 16, 'N-2')])])
        events, excluded = realtruth.parse_page(page)
        self.assertEqual(excluded, [])
        self.assertEqual((events[0]['course'], events[0]['venue'], events[0]['weekday'], events[0]['start']),
                         ('Oil and Gas Production and Processing', 'N-2', 2, '11:30'))

    def test_cell_without_printed_room(self):
        doc, page = page_with([(2, 1, None, [(2, 8, 'Year 1 Project'), (30, 25, 'Dr. Somebody')])])
        events, excluded = realtruth.parse_page(page)
        self.assertEqual(events, [])
        self.assertEqual([r for r, _, _ in excluded], ['incomplete_source'])

    def test_two_blocks_in_one_cell_is_ambiguous(self):
        doc, page = page_with([(3, 0, None, [(2, 8, 'Cyber Marketing'), (30, 16, 'D-13'),
                                              (2, 34, 'Islamic Finance'), (30, 44, 'MS-Somebody')])])
        events, excluded = realtruth.parse_page(page)
        self.assertEqual([r for r, _, _ in excluded], ['ambiguous'])


if __name__ == '__main__':
    unittest.main()
