import unittest

from script_core.slot_notes import pack, parse, select, unpack


class SlotNotesTest(unittest.TestCase):
    def test_roundtrip(self):
        fields = ["a kitchen", "red cup", "door open", "汉字 café"]
        for room in range(128):
            data = pack(fields, room)
            self.assertEqual(len(data), room)
            for item, original in zip(unpack(data), fields, strict=True):
                self.assertTrue(original.startswith(item))
        self.assertEqual(unpack(pack(fields, 128)), fields)
        self.assertEqual(unpack(pack(fields, 3)), [""] * 4)
        with self.assertRaises(ValueError):
            unpack(b"\x80\0\0\0")

    def test_format(self):
        self.assertEqual(
            parse("Scene: office | Door | open | none"), ["office", "Door", "open", ""]
        )
        self.assertIsNone(parse("hall | white bench"))

    def test_control_and_ocr(self):
        rows = [[""] * 4 for _ in range(192)]
        scores = list(range(192, 0, -1))
        rows[18] = ["", "", "", "Concert"]
        z = select("Where is the concert?", scores, rows)
        self.assertEqual(z["K"], list(range(16)))
        self.assertEqual(z["no_text"], z["K"])
        self.assertEqual(z["hybrid"], list(range(12)) + [18, 12, 13, 14])
        self.assertEqual(z["shift"], list(range(12)) + [114, 12, 13, 14])
        for v in select("What time?", scores, rows).values():
            self.assertEqual(v, z["K"])

    def test_long_field(self):
        fields = ["界" * 86, "green bowl", "rolling", ""]
        self.assertEqual(unpack(pack(fields, 500)), ["", *fields[1:]])
