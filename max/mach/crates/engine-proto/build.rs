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
use std::{
    env,
    error::Error,
    process::{Command, exit},
};

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo:rerun-if-changed=proto/modular/mach/v1/admin.proto");
    println!("cargo:rerun-if-changed=proto/modular/mach/v1/inference.proto");
    println!("cargo:rerun-if-changed=proto/modular/mach/v1/pipeline.proto");
    println!("cargo:rerun-if-changed=buf.gen.yaml");
    println!("cargo:rerun-if-changed=buf.yaml");

    if env::var("BUF_GEN_DISABLE").is_ok() {
        println!("cargo:warning=buf generation explicitly disabled (using checked-in files)");
        return Ok(());
    }

    // Regenerate through buf when it is available. Generated files are checked
    // in, so this is a no-op in environments (e.g. Docker) where buf is absent.
    match Command::new("buf")
        .arg("generate")
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .status()
    {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            println!(
                "cargo:warning=buf not found, skipping protobuf generation (using checked-in files)"
            );
        }
        Err(e) => return Err(format!("`buf generate` failed: {e}").into()),
        Ok(s) if !s.success() => exit(s.code().unwrap_or(-1)),
        Ok(_) => {}
    }

    Ok(())
}
