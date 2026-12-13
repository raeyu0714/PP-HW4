import ast
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "spec_bench.py"
SOURCE = SCRIPT.read_text()
TREE = ast.parse(SOURCE)


def helper_function(name):
    node = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = {"Path": Path, "ENV": {}}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SCRIPT), "exec"), namespace)
    return namespace[name]


class AmdBenchmarkContract(unittest.TestCase):
    def test_same_source_uses_default_then_explicit_amd_base(self):
        policy = helper_function("amd_policy")
        self.assertEqual(policy("amd_final"), "default")
        self.assertEqual(policy("amd_base"), "amd_base")

    def test_separate_baseline_source_uses_default_policy(self):
        policy = helper_function("amd_policy")
        self.assertEqual(policy("amd_base", separate_base=True), "default")

    def test_environment_maps_policies_to_pp_variables(self):
        mode_env = helper_function("mode_env")
        self.assertNotIn("PP_GEMM_MODE", mode_env("a", "default"))
        self.assertEqual(mode_env("a", "amd_base")["PP_GEMM_MODE"], "amd_base")
        self.assertEqual(mode_env("b", "amd_base")["PP_ATTN_MODE"], "amd_base")

    def test_amd_build_targets_and_binary_names_match_course_makefile(self):
        self.assertEqual(helper_function("amd_build_targets")(), ("hw4a", "hw4b"))
        self.assertEqual(helper_function("amd_executables")(Path("hip")),
                         (Path("hip/hw4a"), Path("hip/hw4b")))
        executable = helper_function("executable")
        self.assertEqual(executable("a", True), "./hw4a")
        self.assertEqual(executable("b", True), "./hw4b")
        self.assertNotIn("hw4a-amd", SOURCE)
        self.assertNotIn("hw4b-amd", SOURCE)

    def test_mode_is_preserved_in_distinct_logs_and_csv_rows(self):
        self.assertIn("f'{case}.{mode}.{trial}.log'", SOURCE)
        self.assertIn("mode=mode", SOURCE)
        self.assertIn("test(c,casefile(c),'amd',mode,t,amd=True", SOURCE)
        self.assertIn("test(c,casefile(c),'amd',mode,trace=True", SOURCE)

    def test_optional_different_base_source(self):
        self.assertIn("base_src=A.hip_base or A.hip_src", SOURCE)
        self.assertIn("('amd_base',base_src)", SOURCE)
        self.assertIn("--hip-base',type=Path", SOURCE)


if __name__ == "__main__":
    unittest.main()
