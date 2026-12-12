import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from case_fields import set_optional_field
from report_paths import find_ncu_report
import spec_attn_phases


class BenchmarkScriptFixes(unittest.TestCase):
    def test_ncu_suffixes_and_missing_report(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "capture"
            compressed = Path(str(base) + ".ncu-repz")
            compressed.touch()
            self.assertEqual(find_ncu_report(base), compressed)
            ordinary = Path(str(base) + ".ncu-rep")
            ordinary.touch()
            self.assertEqual(find_ncu_report(base), ordinary)
            self.assertIsNone(find_ncu_report(Path(td) / "absent"))

    def test_optional_skinny_fields_added_or_updated_once(self):
        source = "gemm M=16384 N=16 K=16384 lda=16384\n"
        source = set_optional_field(source, "ldb", 4)
        source = set_optional_field(source, "ldc", 4)
        self.assertIn("ldb=4", source)
        self.assertIn("ldc=4", source)
        source = set_optional_field(source, "ldb", 8)
        self.assertEqual(source.count("ldb="), 1)
        self.assertIn("ldb=8", source)

    def test_phase_generator_separates_pv_drain_and_combined_products(self):
        source = (SCRIPTS.parent / "attn.cu").read_text()
        generated = spec_attn_phases.instrument(source)
        self.assertIn("{ const auto spec_t=clock64(); tile.drain(out,p+N*D);", generated)
        self.assertIn("{ const auto spec_t=clock64(); tile.products(s,out,p,p+N*D);", generated)
        self.assertIn("{ const auto spec_t=clock64(); Tile::ab(out,s,values);", generated)
        self.assertIn("if(spec_e>=spec_t) spec_pv+=spec_e-spec_t; else ++spec_bad;", generated)
        self.assertIn("bad_clock=%llu", generated)
        self.assertIn("const unsigned long long spec_total=spec_end>=spec_start?spec_end-spec_start:0;", generated)
        self.assertEqual((SCRIPTS.parent / "attn.cu").read_text(), source)


if __name__ == "__main__":
    unittest.main()
