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
fn main() {
    // engine-dkv links libmax transitively (through engine-core/engine-kv) only
    // under the `dkv` feature; emit the rpath just then so `cargo test -p
    // engine-dkv --features dkv` resolves it without a wrapping LD_LIBRARY_PATH.
    if std::env::var_os("CARGO_FEATURE_DKV").is_some() {
        engine_build_helper::emit_max_rpath();
    }
}
