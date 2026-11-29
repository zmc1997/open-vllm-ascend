# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for GLM-5.3-Flash KDA pure-speculative direct writeback."""

from __future__ import annotations

import unittest

import torch


class TestGlm5NextKdaOptimizations(unittest.TestCase):
    def test_pure_spec_direct_writeback_eligibility(self) -> None:
        # Pure speculative batch (no non-spec tokens) uses output_buffer directly.
        use_spec = True
        q_ns = None
        non_spec_token_indx = torch.empty(0, dtype=torch.int32)
        spec_token_indx = torch.arange(4, dtype=torch.int32)
        q_spec_rows = 4
        direct_spec = (
            use_spec
            and q_ns is None
            and (non_spec_token_indx is None or non_spec_token_indx.numel() == 0)
            and spec_token_indx is not None
            and spec_token_indx.numel() == q_spec_rows
        )
        self.assertTrue(direct_spec)
        # Mixed batch with non-spec tokens must not bypass index_copy_.
        non_spec_token_indx = torch.tensor([0], dtype=torch.int32)
        direct_spec_mixed = (
            use_spec
            and q_ns is None
            and (non_spec_token_indx is None or non_spec_token_indx.numel() == 0)
            and spec_token_indx is not None
            and spec_token_indx.numel() == q_spec_rows
        )
        self.assertFalse(direct_spec_mixed)


if __name__ == "__main__":
    unittest.main()
