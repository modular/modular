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

# DOC: develop/custom-kernels-pytorch.mdx

import sys
from pathlib import Path

import numpy as np
import torch
from max.experimental.torch import CustomOpLibrary
from PIL import Image

# Load the Mojo custom operations from the `operations` directory.
mojo_kernels = Path(__file__).parent / "operations"
ops = CustomOpLibrary(mojo_kernels)


@torch.compile
def grayscale(pic: torch.Tensor):  # noqa: ANN201
    output = pic.new_empty(pic.shape[:-1])  # Remove color channel dimension
    ops.grayscale(output, pic)  # Call our custom Mojo operation
    return output


def create_test_image() -> Image.Image:
    # A 64x64 RGB gradient, used when no image path is given
    test_array = np.zeros((64, 64, 3), dtype=np.uint8)
    for i in range(64):
        for j in range(64):
            test_array[i, j] = [i * 4, j * 4, (i + j) * 2]
    return Image.fromarray(test_array)


def main() -> None:
    if len(sys.argv) > 1:
        image = Image.open(sys.argv[1]).convert("RGB")
    else:
        image = create_test_image()

    # Run on the GPU when PyTorch sees one, otherwise on the CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    image_tensor = torch.from_numpy(np.array(image)).to(device)

    gray_image_tensor = grayscale(image_tensor)

    result_image = Image.fromarray(gray_image_tensor.cpu().numpy())
    result_image.save("grayscale_output.png")
    print(f"Ran on {device}; saved the result as 'grayscale_output.png'")


if __name__ == "__main__":
    main()
