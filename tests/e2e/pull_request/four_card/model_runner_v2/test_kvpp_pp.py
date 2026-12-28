# SPDX-License-Identifier: Apache-2.0
import json
from typing import Any

import pytest
from vllm.transformers_utils.utils import maybe_model_redirect
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kvpp import MODEL, PROMPTS, complete, server_args
from tests.e2e.conftest import RemoteOpenAIServer, wait_until_npu_memory_free

pytestmark = pytest.mark.e2e_model(MODEL)

_OUTPUT_TOKENS = 16
# Distinct short/long batch pair whose first 4 greedy tokens on the 3-layer
# pruned checkpoint differ from token 0 and have wide top-2 margins (>=0.3125
# on row 0 and >=0.1875 on row 1 on A2), avoiding the 0.0/0.0625 near-ties
# observed when both prompts share the same suffix.
_BATCH_PROMPTS = [
    "In Python, a dictionary maps keys to",
    "This is background information. " * 80 + "The speed of light in vacuum is",
]
_BATCH_STABLE_PREFIX_LEN = 4


def _extract_completions(
    response: dict[str, Any],
    expected_choices: int,
) -> tuple[int, list[tuple[list[int], str]]]:
    """Validate response choices, 16-token IDs, and APC cached_tokens detail."""
    usage = response.get("usage") or {}
    prompt_tokens = usage.get("prompt_tokens")
    assert type(prompt_tokens) is int and prompt_tokens > 0, (
        f"Missing or invalid usage.prompt_tokens: {prompt_tokens!r}"
    )
    details = usage.get("prompt_tokens_details") or {}
    cached_tokens = details.get("cached_tokens")
    assert type(cached_tokens) is int and 0 <= cached_tokens <= prompt_tokens, (
        f"Missing or invalid prompt_tokens_details.cached_tokens: {cached_tokens!r} (prompt_tokens={prompt_tokens})"
    )

    choices = sorted(response.get("choices") or [], key=lambda choice: choice["index"])
    assert len(choices) == expected_choices, f"Expected {expected_choices} choices, got {len(choices)}"
    assert [choice["index"] for choice in choices] == list(range(expected_choices)), (
        f"Unexpected choice indices: {[choice['index'] for choice in choices]!r}"
    )

    rows: list[tuple[list[int], str]] = []
    for choice in choices:
        assert choice.get("finish_reason") == "length", f"Unexpected finish_reason: {choice.get('finish_reason')!r}"
        token_ids = choice.get("token_ids")
        assert (
            isinstance(token_ids, list)
            and len(token_ids) == _OUTPUT_TOKENS
            and all(type(token) is int for token in token_ids)
        ), f"Expected {_OUTPUT_TOKENS} int token IDs, got {token_ids!r}"
        text = choice.get("text")
        assert isinstance(text, str), f"Expected text string, got {text!r}"
        rows.append((token_ids, text))

    return cached_tokens, rows


@pytest.mark.e2e_coverage(
    arch="moe",
    feature="kvpp,chunked_prefill,prefix_caching",
    parallel="TP,PP,EP",
    deploy="pd_mix",
    hardware="A3",
    quantization="W8A8",
    graph_mode="eager",
)
@wait_until_npu_memory_free()
def test_kvpp_pipeline_parallel():
    seq_results: list[tuple[tuple[list[int], str], tuple[list[int], str], tuple[list[int], str]]] = []
    batch_results: list[list[tuple[list[int], str]]] = []

    for enabled in (False, True):
        port = get_open_port()
        args = server_args() + [
            "--port",
            str(port),
            "--pipeline-parallel-size",
            "2",
            "--enable-prompt-tokens-details",
            "--additional-config",
            json.dumps({"enable_kvpp": enabled}),
        ]
        with RemoteOpenAIServer(
            maybe_model_redirect(MODEL),
            args,
            server_port=port,
            auto_port=False,
            env_dict={"HCCL_DETERMINISTIC": "strict"},
        ) as server:
            # 1. Sequential parity across cold short, cold long, and warm
            # prefix-cache repeat (exact 16-token ID and text comparison).
            short_cached, short_rows = _extract_completions(
                complete(server.url_root, PROMPTS[0], return_token_ids=True, cache_salt="seq"),
                expected_choices=1,
            )
            assert short_cached == 0, f"Expected cold short prefill, got cached_tokens={short_cached}"

            long_cold_cached, long_cold_rows = _extract_completions(
                complete(server.url_root, PROMPTS[1], return_token_ids=True, cache_salt="seq"),
                expected_choices=1,
            )
            assert long_cold_cached == 0, f"Expected cold long prefill, got cached_tokens={long_cold_cached}"

            long_warm_cached, long_warm_rows = _extract_completions(
                complete(server.url_root, PROMPTS[1], return_token_ids=True, cache_salt="seq"),
                expected_choices=1,
            )
            assert long_warm_cached > 0, f"Expected prefix-cache hit on repeat, got cached_tokens={long_warm_cached}"
            assert long_warm_rows == long_cold_rows, "Warm prefix-cache repeat diverged from cold long prefill"

            seq_results.append((short_rows[0], long_cold_rows[0], long_warm_rows[0]))

            # 2. Cold concurrent short+long batch under a fresh cache_salt so
            # KVPP still runs mixed chunked-prefill + decode without dev-mode
            # cache resets. Compare per-row stable prefixes across arms below,
            # and verify the batch-populated long prefix can be reused cleanly.
            batch_cached, batch_rows = _extract_completions(
                complete(server.url_root, _BATCH_PROMPTS, return_token_ids=True, cache_salt="batch"),
                expected_choices=len(_BATCH_PROMPTS),
            )
            assert batch_cached == 0, f"Expected cold batch prefill, got cached_tokens={batch_cached}"
            batch_warm_cached, batch_warm_rows = _extract_completions(
                complete(server.url_root, _BATCH_PROMPTS[1], return_token_ids=True, cache_salt="batch"),
                expected_choices=1,
            )
            assert batch_warm_cached > 0, (
                f"Expected prefix-cache hit after batched prefill, got cached_tokens={batch_warm_cached}"
            )
            assert batch_warm_rows[0][0][:_BATCH_STABLE_PREFIX_LEN] == batch_rows[1][0][:_BATCH_STABLE_PREFIX_LEN], (
                "Warm repeat after batched prefill diverged from cold batch prefix"
            )
            batch_results.append(batch_rows)

    assert seq_results[0] == seq_results[1]

    off_prefixes = [row[0][:_BATCH_STABLE_PREFIX_LEN] for row in batch_results[0]]
    on_prefixes = [row[0][:_BATCH_STABLE_PREFIX_LEN] for row in batch_results[1]]
    assert off_prefixes[0] != off_prefixes[1], f"Batch prompts must produce distinct prefixes: {off_prefixes!r}"
    assert on_prefixes == off_prefixes, (
        f"Concurrent batch prefix mismatch between KVPP off ({off_prefixes!r}) and on ({on_prefixes!r})"
    )
