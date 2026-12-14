# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.deepseek_v41 import mixed_quant_attention as mqa


@pytest.mark.parametrize("ratio", [0, 1, 2])
@pytest.mark.parametrize("tokens", [1, 5, 72, 256])
def test_attention_only_consumes_correct_builder_plan(monkeypatch, ratio, tokens):
    plans = {r: torch.full((1024,), r, dtype=torch.int32) for r in (0, 2, 1)}
    metadata = SimpleNamespace(
        swa=SimpleNamespace(
            a5_smla_plans=plans,
            ori_sparse_indices=torch.zeros((tokens, 1, 128), dtype=torch.int32),
            ori_topk_length=torch.full((tokens, 1), 6, dtype=torch.int32),
            block_table=torch.zeros((1, 1), dtype=torch.int32),
            query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
            seq_lens=torch.tensor([6], dtype=torch.int32),
        ),
        attention=SimpleNamespace(compress_ratio=ratio, block_table=None, cache_seq_lens=None),
    )
    calls = []
    monkeypatch.setattr(mqa, "wait_for_device_metadata", lambda stage, group: calls.append(group))
    monkeypatch.setattr(
        mqa.ops,
        "mixed_quant_sparse_flash_mla_metadata",
        lambda *a, **k: pytest.fail("MLA must not build metadata"),
    )

    def mla(query, **kwargs):
        assert kwargs["metadata"] is plans[ratio]
        assert calls[-1] == id(plans[ratio])
        return query, None

    monkeypatch.setattr(mqa.ops, "mixed_quant_sparse_flash_mla", mla)
    q = torch.zeros((tokens, 64, 512))
    for _ in range(3):
        assert (
            mqa.qsmla(
                q,
                torch.empty(1),
                torch.empty(1) if ratio else None,
                metadata,
                torch.zeros((tokens, 512), dtype=torch.int32) if ratio else None,
                window_size=128,
                sinks=torch.zeros(64),
                softmax_scale=1,
            )
            is q
        )


@pytest.mark.parametrize("heads", [16, 32, 64])
def test_qsmla_pads_tp_local_heads_to_operator_abi(monkeypatch, heads):
    """TP-sharded queries reach the fixed-N1 kernel padded to 64 heads and the
    kernel output is sliced back to the local head count."""
    tokens = 4
    plans = {0: torch.zeros(1024, dtype=torch.int32)}
    metadata = SimpleNamespace(
        swa=SimpleNamespace(
            a5_smla_plans=plans,
            ori_sparse_indices=torch.zeros((tokens, 1, 128), dtype=torch.int32),
            ori_topk_length=torch.full((tokens, 1), 6, dtype=torch.int32),
            block_table=torch.zeros((1, 1), dtype=torch.int32),
            query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
            seq_lens=torch.tensor([6], dtype=torch.int32),
        ),
        attention=SimpleNamespace(compress_ratio=0, block_table=None, cache_seq_lens=None),
    )
    monkeypatch.setattr(mqa, "wait_for_device_metadata", lambda stage, group: None)

    seen = {}

    def mla(query, **kwargs):
        seen["query"] = query
        seen["sinks"] = kwargs["sinks"]
        out = torch.arange(query.shape[0] * query.shape[1] * query.shape[2], dtype=torch.bfloat16)
        return out.reshape(query.shape), None

    monkeypatch.setattr(mqa.ops, "mixed_quant_sparse_flash_mla", mla)
    q = torch.randn((tokens, heads, 512), dtype=torch.bfloat16)
    sinks = torch.randn(heads, dtype=torch.float32) + 1.0
    output = mqa.qsmla(
        q,
        torch.empty(1),
        None,
        metadata,
        None,
        window_size=128,
        sinks=sinks,
        softmax_scale=1,
    )

    # The kernel always sees exactly N1 heads.
    assert seen["query"].shape == (tokens, mqa.MIXED_QUANT_QUERY_HEADS, 512)
    assert seen["sinks"].shape == (mqa.MIXED_QUANT_QUERY_HEADS,)
    assert seen["query"].is_contiguous()
    expected = seen["query"].to(torch.bfloat16)[:, :heads]
    if heads < mqa.MIXED_QUANT_QUERY_HEADS:
        # Retained heads are unchanged; padding heads and their sinks are zero.
        torch.testing.assert_close(seen["query"][:, :heads], q)
        assert not seen["query"][:, heads:].any()
        torch.testing.assert_close(seen["sinks"][:heads], sinks)
        assert not seen["sinks"][heads:].any()
    else:
        torch.testing.assert_close(seen["query"], q)
        torch.testing.assert_close(seen["sinks"], sinks)
    # The caller only ever sees its own heads, sliced from the kernel rows.
    torch.testing.assert_close(output, expected)
    assert output.shape == (tokens, heads, 512)


def test_qsmla_rejects_more_heads_than_the_kernel_supports(monkeypatch):
    metadata = SimpleNamespace(
        swa=SimpleNamespace(a5_smla_plans={0: torch.zeros(1, dtype=torch.int32)}),
        attention=SimpleNamespace(compress_ratio=0),
    )
    monkeypatch.setattr(mqa.ops, "mixed_quant_sparse_flash_mla", lambda *args, **kwargs: pytest.fail("MLA"))
    with pytest.raises(ValueError, match="supports at most"):
        mqa.qsmla(
            torch.zeros((1, mqa.MIXED_QUANT_QUERY_HEADS * 2, 512)),
            torch.empty(1),
            None,
            metadata,
            None,
            window_size=128,
            sinks=torch.zeros(mqa.MIXED_QUANT_QUERY_HEADS * 2),
            softmax_scale=1,
        )


@pytest.mark.parametrize("plans", [None, {}, {0: torch.zeros(1, dtype=torch.int32)}])
def test_attention_requires_its_own_build_plan(monkeypatch, plans):
    metadata = SimpleNamespace(
        swa=SimpleNamespace(a5_smla_plans=plans),
        attention=SimpleNamespace(compress_ratio=2),
    )
    monkeypatch.setattr(mqa, "_resolve_window_indices", lambda *args: (None, None))
    monkeypatch.setattr(
        mqa.ops, "mixed_quant_sparse_flash_mla_metadata", lambda *args, **kwargs: pytest.fail("inline planner")
    )
    monkeypatch.setattr(mqa.ops, "mixed_quant_sparse_flash_mla", lambda *args, **kwargs: pytest.fail("MLA"))
    with pytest.raises(RuntimeError, match="A5 MLA plan c2 was not prepared"):
        mqa.qsmla(
            torch.zeros((1, 64, 512)),
            torch.empty(1),
            torch.empty(1),
            metadata,
            torch.zeros((1, 512), dtype=torch.int32),
            window_size=128,
            sinks=torch.zeros(64),
            softmax_scale=1,
        )
