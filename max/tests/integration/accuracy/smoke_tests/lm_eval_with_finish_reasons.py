# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Runs the lm-eval CLI and records truncated responses in results*.json.

lm-eval keeps only the answer text, so this wraps
LocalChatCompletion.parse_generations to count responses that hit the token
cap. It then adds num_truncated and num_responses to each results*.json under
--output_path.
"""

import argparse
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

from lm_eval.__main__ import cli_evaluate
from lm_eval.models.openai_completions import LocalChatCompletion


def main() -> None:
    """Runs lm-eval and writes truncation counts into results*.json."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output_path", required=True)
    output_path = Path(parser.parse_known_args()[0].output_path)

    num_truncated = 0
    num_responses = 0
    orig_parse = LocalChatCompletion.parse_generations

    def parse_generations(
        outputs: dict[str, Any] | list[dict[str, Any]], **kwargs: Any
    ) -> list[str]:
        nonlocal num_truncated, num_responses
        for out in outputs if isinstance(outputs, list) else [outputs]:
            for choice in out["choices"]:
                num_responses += 1
                if choice["finish_reason"] == "length":
                    num_truncated += 1
        return orig_parse(outputs, **kwargs)

    with patch.object(
        LocalChatCompletion,
        "parse_generations",
        staticmethod(parse_generations),
    ):
        cli_evaluate()

    # Fails loudly if lm-eval stops calling parse_generations, which would
    # otherwise report 0 truncated responses.
    assert num_responses > 0, "no responses passed through parse_generations"

    for result_file in output_path.glob("**/results*.json"):
        data = json.loads(result_file.read_text(encoding="utf-8"))
        data["num_truncated"] = num_truncated
        data["num_responses"] = num_responses
        result_file.write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
