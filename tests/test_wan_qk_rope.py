"""Contracts for the standalone fused Wan Q/K rotary embedding op."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
CUDA_SOURCE = ROOT / "elementwise" / "wan_qk_rope_op.cu"
PYTHON_API = (
    ROOT / "tllm_linear_lite" / "layers" / "elementwise" / "wan_qk_rope.py"
)
OPS_API = (
    ROOT / "tllm_linear_lite" / "ops" / "elementwise" / "wan_qk_rope.py"
)


class WanQKRopeSourceContractTest(unittest.TestCase):
    def test_cuda_op_is_built_in_every_build_mode(self) -> None:
        setup_source = (ROOT / "setup.py").read_text(encoding="utf-8")
        init_source = (
            ROOT / "tllm_linear_lite" / "__init__.py"
        ).read_text(encoding="utf-8")

        self.assertTrue(CUDA_SOURCE.is_file())
        self.assertIn('ELEMENTWISE_DIR = ROOT_DIR / "elementwise"', setup_source)
        self.assertIn(
            'str(ELEMENTWISE_DIR / "wan_qk_rope_op.cu")',
            setup_source,
        )
        self.assertIn(
            'name="tllm_linear_lite._elementwise_C"',
            setup_source,
        )
        self.assertIn('"elementwise_only"', setup_source)
        self.assertIn(
            'BUILD_MODE != "elementwise_only"',
            setup_source,
        )
        self.assertIn(
            'for _pattern in ("_C*.so", "_elementwise_C*.so")',
            init_source,
        )

    def test_layer_api_owns_cache_preparation_and_delegates_to_op(self) -> None:
        self.assertTrue(PYTHON_API.is_file())
        self.assertTrue(OPS_API.is_file())
        source = PYTHON_API.read_text(encoding="utf-8")
        op_source = OPS_API.read_text(encoding="utf-8")

        self.assertIn("class WanRotaryEmbedding", source)
        self.assertIn("def prepare_wan_rotary_embedding(", source)
        self.assertIn("def get_cached_wan_rotary_embedding(", source)
        self.assertIn("def apply_wan_qk_rotary_embedding(", source)
        self.assertIn("from tllm_linear_lite.ops.elementwise.wan_qk_rope import", source)
        self.assertIn("torch.ops.tllm_linear_lite.wan_qk_rope(", op_source)
        self.assertNotIn("flashinfer", source.lower())


class WanQKRopeCudaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cached_torch = sys.modules.get("torch")
        if cached_torch is not None and not hasattr(cached_torch, "__version__"):
            for name in tuple(sys.modules):
                if name == "torch" or name.startswith("torch."):
                    sys.modules.pop(name, None)
        try:
            import torch
            from tllm_linear_lite.layers.elementwise import wan_qk_rope
        except (ImportError, ModuleNotFoundError) as error:
            raise unittest.SkipTest(
                f"built tllm_linear_lite CUDA extension is unavailable: {error}"
            )

        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is unavailable")
        cls.torch = torch
        cls.rope = wan_qk_rope

    def test_prepared_cache_uses_wan_interleaved_layout(self) -> None:
        torch = self.torch
        freqs_cos = torch.tensor(
            [[[[10, 11, 20, 21, 30, 31, 40, 41] * 16]]],
            device="cuda",
            dtype=torch.bfloat16,
        )
        freqs_sin = torch.tensor(
            [[[[50, 51, 60, 61, 70, 71, 80, 81] * 16]]],
            device="cuda",
            dtype=torch.bfloat16,
        )

        prepared = self.rope.prepare_wan_rotary_embedding(
            freqs_cos,
            freqs_sin,
        )

        self.assertEqual(prepared.cos_sin_cache.dtype, torch.float32)
        self.assertEqual(tuple(prepared.cos_sin_cache.shape), (1, 128))
        self.assertEqual(
            prepared.cos_sin_cache[0, :4].cpu().tolist(),
            [10.0, 20.0, 30.0, 40.0],
        )
        self.assertEqual(
            prepared.cos_sin_cache[0, 64:68].cpu().tolist(),
            [51.0, 61.0, 71.0, 81.0],
        )

    def _assert_fused_qk_rope_matches_wan_reference(
        self,
        dtype: "torch.dtype",
    ) -> None:
        torch = self.torch
        torch.manual_seed(20260726)
        query = torch.randn(
            1,
            257,
            4,
            128,
            device="cuda",
            dtype=dtype,
        )
        key = torch.randn_like(query)
        angles = torch.randn(
            1,
            257,
            1,
            64,
            device="cuda",
            dtype=torch.float32,
        )
        freqs_cos = torch.repeat_interleave(angles.cos(), 2, dim=-1).to(
            dtype
        )
        freqs_sin = torch.repeat_interleave(angles.sin(), 2, dim=-1).to(
            dtype
        )

        actual_query, actual_key = self.rope.apply_wan_qk_rotary_embedding(
            query,
            key,
            freqs_cos,
            freqs_sin,
        )

        def reference(hidden_states: "torch.Tensor") -> "torch.Tensor":
            first, second = hidden_states.unflatten(-1, (-1, 2)).unbind(-1)
            output = torch.empty_like(hidden_states)
            cosine = freqs_cos[..., 0::2]
            sine = freqs_sin[..., 1::2]
            output[..., 0::2] = first * cosine - second * sine
            output[..., 1::2] = first * sine + second * cosine
            return output

        reference_query = reference(query)
        reference_key = reference(key)
        query_error = (actual_query.float() - reference_query.float()).abs()
        key_error = (actual_key.float() - reference_key.float()).abs()

        self.assertEqual(actual_query.dtype, dtype)
        self.assertEqual(actual_key.dtype, dtype)
        self.assertEqual(actual_query.shape, query.shape)
        self.assertEqual(actual_key.shape, key.shape)
        self.assertLessEqual(query_error.max().item(), 0.04)
        self.assertLessEqual(key_error.max().item(), 0.04)
        self.assertLessEqual(query_error.mean().item(), 0.002)
        self.assertLessEqual(key_error.mean().item(), 0.002)

    def test_fused_qk_rope_matches_wan_reference_bfloat16(self) -> None:
        self._assert_fused_qk_rope_matches_wan_reference(
            self.torch.bfloat16
        )

    def test_fused_qk_rope_matches_wan_reference_float16(self) -> None:
        self._assert_fused_qk_rope_matches_wan_reference(self.torch.float16)

    def test_vectorized_op_rejects_misaligned_storage(self) -> None:
        torch = self.torch
        query_storage = torch.randn(
            129,
            device="cuda",
            dtype=torch.bfloat16,
        )
        key_storage = torch.randn_like(query_storage)
        query = query_storage[1:].view(1, 1, 1, 128)
        key = key_storage[1:].view(1, 1, 1, 128)
        cos_sin_cache = torch.randn(
            1,
            128,
            device="cuda",
            dtype=torch.float32,
        )

        self.assertTrue(query.is_contiguous())
        self.assertNotEqual(query.data_ptr() % 16, 0)
        with self.assertRaisesRegex(RuntimeError, "16-byte aligned"):
            torch.ops.tllm_linear_lite.wan_qk_rope(
                query,
                key,
                cos_sin_cache,
            )


if __name__ == "__main__":
    unittest.main()
