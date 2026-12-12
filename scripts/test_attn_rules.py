"""Exercise issue #1 with source fixtures and a real, temporary package."""
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

import package_hw4a as pack


class AttentionRules(TestCase):
    def test_rejects_low_level_operations(self):
        for op in [b'asm("ex2.approx.ftz.f32");', b'__asm__ volatile ("");',
                   b'mma.sync.aligned.m16n8k16', b'nvcuda::wmma::mma_sync(a,b,c,d);',
                   b'ppg::tile::mma_f<false>(main[t],ah,h);',
                   b'cuda::ptx::cp_async_bulk_tensor', b'#include <cuda/ptx>']:
            with self.subTest(op=op):
                with self.assertRaisesRegex(ValueError, r'attn\.cu:2 '):
                    pack.check_attention(b'#if 0\n' + op + b'\n#endif\n')

    def test_reject_before_any_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / 'course'
            out.mkdir()
            original = out / 'gemm.cu'
            original.write_bytes(b'unchanged')
            (root / 'attn.cu').write_bytes(b'asm("ex2.approx.ftz.f32");')
            with patch.object(pack, 'ROOT', root), patch.object(
                    pack, 'build_sources', return_value={'gemm.cu': b'replacement'}), patch.object(
                    sys, 'argv', ['package_hw4a.py', '--with-attn', '--out', str(out)]), patch(
                    'sys.stderr'):
                with self.assertRaises(SystemExit) as status:
                    pack.main()
                self.assertEqual(status.exception.code, 2)
            self.assertEqual(original.read_bytes(), b'unchanged')
            self.assertFalse((out / 'attn.cu').exists())

    def test_combined_and_gemm_only_packages(self):
        with tempfile.TemporaryDirectory() as tmp:
            combined, gemm = Path(tmp)/'both', Path(tmp)/'gemm'
            cmd = [sys.executable, str(Path(pack.__file__).resolve()), '--out']
            for args in [[gemm], [combined, '--with-attn'], [combined, '--with-attn', '--check']]:
                subprocess.run(cmd + args, stdout=subprocess.PIPE, check=True)
            self.assertFalse((gemm/'attn.cu').exists())
            for name in ('gemm.cu', 'gemm_device.cuh'):
                self.assertEqual((combined/name).read_bytes(), (gemm/name).read_bytes())
            source = (combined/'attn.cu').read_bytes()
            self.assertEqual(source, (pack.ROOT/'attn.cu').read_bytes())
            pack.check_attention(source)
            (combined/'attn.cu').write_bytes(source + b'\nasm("invalid");')
            result = subprocess.run(cmd + [combined, '--with-attn', '--check'], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b'STALE or MISSING', result.stderr)


if __name__ == '__main__':
    main()
