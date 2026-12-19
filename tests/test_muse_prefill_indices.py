"""Check ring and score-scratch bounds without allocating full-length KV."""
import unittest


class MusePrefill(unittest.TestCase):
    def test_local_and_global(self):
        for cap in (65536, 131072, 135168, 1048576):
            for batch in (16, 255, 256, 512, 1024):
                for window in (0, 2048):
                    capacity = min(cap, window + batch - 1) if window else cap
                    for pos in (0, 1, 2047, 2048, 2049, 65535, cap - batch, cap - 2):
                        rows = min(batch, cap - pos)
                        first = max(0, pos + 1 - window) if window else 0
                        length = pos + rows - first
                        self.assertLessEqual(length, capacity)
                        # Each live absolute index maps to a unique ring slot.
                        if window:
                            slots = {p % capacity for p in range(first, pos + rows)}
                            self.assertEqual(len(slots), length)
                        stride = ((length + 2047) // 2048) * 2048
                        scratch = min(32 * batch * ((cap + 2047) // 2048 * 2048), 32 << 20)
                        stripe = max(1, scratch // (stride * 32))
                        self.assertLessEqual(stripe * stride * 32, scratch)
                        for base in range(0, rows, stripe):
                            n = min(stripe, rows - base)
                            for row in (0, n-1):
                                b = (n + row) * 16 + 15  # last Q head of second KV group
                                end = pos + base + b % (n * 16) // 16 - first + 1
                                start = max(0, end - window) if window else 0
                                absolute = pos + base + row
                                self.assertEqual(first + end, absolute + 1)
                                self.assertEqual(first + start, max(0, absolute + 1 - window) if window else 0)
                                self.assertLessEqual(end, length)


if __name__ == "__main__":
    unittest.main()
