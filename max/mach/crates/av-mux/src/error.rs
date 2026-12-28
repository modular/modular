//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the MAX License:
// https://modular.com/legal/max-license
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//

/// Why a mux request failed.
#[derive(Debug, thiserror::Error)]
pub enum MuxError {
    /// The parameters or inputs are unusable; nothing was encoded.
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// openh264 refused a frame or its configuration.
    #[error("h264 encode failed: {0}")]
    Video(String),
    /// libavcodec or libavformat returned an error.
    #[error("ffmpeg `{op}` failed: {text} (code {code})")]
    Ffmpeg {
        op: &'static str,
        code: i32,
        text: String,
    },
}
