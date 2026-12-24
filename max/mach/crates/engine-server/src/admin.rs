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
//! [`EngineAdminImpl`]: the `EngineAdmin` gRPC service, operator controls
//! served beside `InferenceEngine` on the engine's port.
//!
//! Its one control downgrades the import output reserve from `incremental`
//! to `full` without a restart, which would drop every in-flight stream. It
//! never upgrades, so `incremental` only ever starts through the startup flag
//! and its startup checks. The port is in-cluster and unauthenticated, like
//! `ResetPrefixCache`; the most any caller can do is restore `full`.
//!
//! The downgrade lasts as long as the pod's `--runtime-state-dir`: across
//! container restarts, not across a reschedule, eviction or rollout, which
//! starts the new pod from the flag. Setting the deployment's flag to `full`
//! is the durable rollback; this control bridges until it lands.

use std::{path::PathBuf, sync::Arc};

use engine_core::disagg::{
    DisaggConfig, DisaggRole, ImportOutputReserve, persist_output_reserve_downgrade,
};
use engine_proto::{
    ImportOutputReserveMode, SetImportOutputReserveRequest, SetImportOutputReserveResponse,
    engine_admin_server::EngineAdmin,
};
use tonic::{Request, Response, Status};
use tracing::{info, warn};

/// The mode the engine has accepted and whether a restart keeps it.
#[derive(Clone, Copy)]
struct Accepted {
    mode: ImportOutputReserve,
    persisted: bool,
}

/// Downgrades the engine's import output reserve to `full` at its loop's next
/// scheduling pass.
pub type DowngradeOutputReserve = Arc<dyn Fn() + Send + Sync>;

/// Serves `EngineAdmin` for one engine.
pub struct EngineAdminImpl {
    /// `None` on an engine that serves no imports.
    downgrade: Option<DowngradeOutputReserve>,
    role: Option<DisaggRole>,
    startup: ImportOutputReserve,
    state_dir: Option<PathBuf>,
    /// Held across a call, so each reports the mode the one before it left
    /// and one state-file write runs at a time.
    accepted: tokio::sync::Mutex<Accepted>,
}

impl EngineAdminImpl {
    /// Controls for an engine that runs under `disagg` and downgrades its
    /// import output reserve with `downgrade`. A downgrade recorded at
    /// startup ([`DisaggConfig::overridden_output_reserve`]) is already
    /// accepted and persisted.
    #[must_use]
    pub fn new(downgrade: Option<DowngradeOutputReserve>, disagg: &DisaggConfig) -> Self {
        let mode = disagg.output_reserve;
        Self {
            downgrade,
            role: disagg.role,
            startup: disagg.startup_output_reserve(),
            state_dir: disagg.runtime_state_dir.clone(),
            accepted: tokio::sync::Mutex::new(Accepted {
                mode,
                // A restart runs the flag, or the recorded downgrade.
                persisted: mode == ImportOutputReserve::Full,
            }),
        }
    }

    /// Records the downgrade under the runtime state directory. A failure
    /// is logged and reported, never fatal: the downgrade applies anyway.
    async fn persist(&self) -> bool {
        let Some(dir) = self.state_dir.clone() else {
            warn!("engine-admin: no --runtime-state-dir; a restart will not keep the downgrade");
            return false;
        };
        let written = tokio::task::spawn_blocking(move || {
            persist_output_reserve_downgrade(&dir).map(|()| dir)
        })
        .await;
        match written {
            Ok(Ok(dir)) => {
                info!(dir = %dir.display(), "engine-admin: import output reserve downgrade persisted");
                true
            }
            Ok(Err(error)) => {
                warn!(%error, "engine-admin: could not persist the import output reserve downgrade");
                false
            }
            Err(error) => {
                warn!(%error, "engine-admin: the import output reserve write did not finish");
                false
            }
        }
    }
}

fn wire(mode: ImportOutputReserve) -> i32 {
    match mode {
        ImportOutputReserve::Full => ImportOutputReserveMode::Full,
        ImportOutputReserve::Incremental => ImportOutputReserveMode::Incremental,
    }
    .into()
}

#[tonic::async_trait]
impl EngineAdmin for EngineAdminImpl {
    async fn set_import_output_reserve(
        &self,
        request: Request<SetImportOutputReserveRequest>,
    ) -> Result<Response<SetImportOutputReserveResponse>, Status> {
        let request = request.into_inner();
        match request.mode() {
            ImportOutputReserveMode::Full => {}
            ImportOutputReserveMode::Incremental => {
                return Err(Status::failed_precondition(
                    "the import output reserve only downgrades at runtime; incremental starts \
                     from --disagg-import-output-reserve, whose checks run at startup",
                ));
            }
            ImportOutputReserveMode::Unspecified => {
                return Err(Status::invalid_argument(
                    "mode must be IMPORT_OUTPUT_RESERVE_MODE_FULL",
                ));
            }
        }
        if self.role == Some(DisaggRole::Export) {
            return Err(Status::failed_precondition(
                "an export-only engine holds no imported output",
            ));
        }
        let mut accepted = self.accepted.lock().await;
        let previous = accepted.mode;
        if !request.dry_run {
            if previous == ImportOutputReserve::Incremental {
                let Some(downgrade) = &self.downgrade else {
                    return Err(Status::failed_precondition(
                        "this engine holds no imported output",
                    ));
                };
                downgrade();
                accepted.mode = ImportOutputReserve::Full;
                info!(
                    startup_mode = self.startup.label(),
                    "engine-admin: import output reserve downgraded to full"
                );
            }
            // Also retries a write an earlier downgrade could not make.
            if !accepted.persisted {
                accepted.persisted = self.persist().await;
            }
        }
        Ok(Response::new(SetImportOutputReserveResponse {
            startup_mode: wire(self.startup),
            previous_mode: wire(previous),
            current_mode: wire(accepted.mode),
            persisted: accepted.persisted,
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::{
        path::Path,
        sync::atomic::{AtomicUsize, Ordering},
    };

    use ImportOutputReserveMode::{Full, Incremental};
    use engine_core::disagg::{
        OUTPUT_RESERVE_STATE_FILE, OutputReserveState, read_output_reserve_state,
    };
    use tonic::Code;

    use super::*;

    /// Counts the downgrades the service hands the engine.
    #[derive(Default)]
    struct DowngradeSpy(AtomicUsize);

    fn state_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("mach-engine-admin-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn disagg(
        role: Option<DisaggRole>,
        output_reserve: ImportOutputReserve,
        dir: Option<&Path>,
    ) -> DisaggConfig {
        DisaggConfig {
            role,
            output_reserve,
            runtime_state_dir: dir.map(Path::to_path_buf),
            ..DisaggConfig::default()
        }
    }

    fn spied(config: &DisaggConfig) -> (EngineAdminImpl, Arc<DowngradeSpy>) {
        let spy = Arc::new(DowngradeSpy::default());
        let counter = Arc::clone(&spy);
        let downgrade: DowngradeOutputReserve = Arc::new(move || {
            counter.0.fetch_add(1, Ordering::Relaxed);
        });
        (EngineAdminImpl::new(Some(downgrade), config), spy)
    }

    async fn set(
        admin: &EngineAdminImpl,
        mode: ImportOutputReserveMode,
        dry_run: bool,
    ) -> Result<SetImportOutputReserveResponse, Status> {
        admin
            .set_import_output_reserve(Request::new(SetImportOutputReserveRequest {
                mode: mode.into(),
                dry_run,
            }))
            .await
            .map(Response::into_inner)
    }

    fn modes(resp: &SetImportOutputReserveResponse) -> [ImportOutputReserveMode; 3] {
        [
            resp.startup_mode(),
            resp.previous_mode(),
            resp.current_mode(),
        ]
    }

    /// The first call downgrades, hands the engine one downgrade and records
    /// it before answering; a repeat is an idempotent success.
    #[tokio::test]
    async fn a_downgrade_is_handed_to_the_engine_and_persisted_before_the_answer() {
        let dir = state_dir("downgrade");
        let config = disagg(
            Some(DisaggRole::Import),
            ImportOutputReserve::Incremental,
            Some(&dir),
        );
        let (admin, spy) = spied(&config);
        let resp = set(&admin, Full, false).await.unwrap();
        assert_eq!(modes(&resp), [Incremental, Incremental, Full]);
        assert!(resp.persisted);
        assert_eq!(spy.0.load(Ordering::Relaxed), 1);
        assert_eq!(read_output_reserve_state(&dir), OutputReserveState::Full);

        let again = set(&admin, Full, false).await.unwrap();
        assert_eq!(modes(&again), [Incremental, Full, Full]);
        assert!(again.persisted);
        assert_eq!(spy.0.load(Ordering::Relaxed), 1, "one downgrade only");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A kill never waits on a disk: the downgrade applies though the write
    /// fails, and a later call retries the write.
    #[tokio::test]
    async fn a_failed_write_still_downgrades_and_a_retry_persists() {
        let dir = state_dir("unwritable");
        let missing = dir.join("missing");
        let config = disagg(
            Some(DisaggRole::Import),
            ImportOutputReserve::Incremental,
            Some(&missing),
        );
        let (admin, spy) = spied(&config);
        let resp = set(&admin, Full, false).await.unwrap();
        assert_eq!(modes(&resp), [Incremental, Incremental, Full]);
        assert!(!resp.persisted);
        assert_eq!(spy.0.load(Ordering::Relaxed), 1);

        std::fs::create_dir(&missing).unwrap();
        let retry = set(&admin, Full, false).await.unwrap();
        assert_eq!(modes(&retry), [Incremental, Full, Full]);
        assert!(retry.persisted);
        assert_eq!(spy.0.load(Ordering::Relaxed), 1);
        assert_eq!(
            read_output_reserve_state(&missing),
            OutputReserveState::Full
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn a_dry_run_changes_and_writes_nothing() {
        let dir = state_dir("dry-run");
        let config = disagg(
            Some(DisaggRole::Both),
            ImportOutputReserve::Incremental,
            Some(&dir),
        );
        let (admin, spy) = spied(&config);
        let resp = set(&admin, Full, true).await.unwrap();
        assert_eq!(modes(&resp), [Incremental, Incremental, Incremental]);
        assert!(!resp.persisted);
        assert_eq!(spy.0.load(Ordering::Relaxed), 0);
        assert_eq!(read_output_reserve_state(&dir), OutputReserveState::Absent);

        let real = set(&admin, Full, false).await.unwrap();
        assert_eq!(
            real.previous_mode(),
            Incremental,
            "the dry run accepted nothing"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Only an upgrade, an export-only engine or an unset mode is refused.
    /// A colocated engine, or one already in `full`, answers success in
    /// `full`, so a fan-out over pods serving both legs reports no error.
    #[tokio::test]
    async fn only_downgrades_reach_an_engine_serving_imports() {
        let dir = state_dir("refusals");
        let incremental = disagg(
            Some(DisaggRole::Import),
            ImportOutputReserve::Incremental,
            Some(&dir),
        );
        let (admin, spy) = spied(&incremental);
        assert_eq!(
            set(&admin, Incremental, false).await.unwrap_err().code(),
            Code::FailedPrecondition
        );
        assert_eq!(
            set(&admin, ImportOutputReserveMode::Unspecified, false)
                .await
                .unwrap_err()
                .code(),
            Code::InvalidArgument
        );
        let (export, _) = spied(&disagg(
            Some(DisaggRole::Export),
            ImportOutputReserve::Full,
            None,
        ));
        assert_eq!(
            set(&export, Full, false).await.unwrap_err().code(),
            Code::FailedPrecondition
        );
        assert_eq!(spy.0.load(Ordering::Relaxed), 0);

        for role in [None, Some(DisaggRole::Import), Some(DisaggRole::Both)] {
            let (full, spy) = spied(&disagg(role, ImportOutputReserve::Full, None));
            for dry_run in [true, false] {
                let resp = set(&full, Full, dry_run).await.unwrap();
                assert_eq!(modes(&resp), [Full, Full, Full], "{role:?}");
                assert!(resp.persisted, "a restart starts in full");
            }
            assert_eq!(spy.0.load(Ordering::Relaxed), 0);
            assert_eq!(
                set(&full, Incremental, false).await.unwrap_err().code(),
                Code::FailedPrecondition
            );
        }
        assert_eq!(read_output_reserve_state(&dir), OutputReserveState::Absent);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A container restarted after a downgrade reports it as accepted and
    /// persisted, and keeps the flag as its startup mode.
    #[tokio::test]
    async fn a_downgrade_recorded_at_startup_is_already_accepted() {
        let dir = state_dir("restart");
        let mut config = disagg(
            Some(DisaggRole::Import),
            ImportOutputReserve::Incremental,
            Some(&dir),
        );
        config.overridden_output_reserve = Some(config.output_reserve);
        config.output_reserve = ImportOutputReserve::Full;
        let (admin, spy) = spied(&config);
        let resp = set(&admin, Full, false).await.unwrap();
        assert_eq!(modes(&resp), [Incremental, Full, Full]);
        assert!(resp.persisted);
        assert_eq!(spy.0.load(Ordering::Relaxed), 0);
        assert!(
            !dir.join(OUTPUT_RESERVE_STATE_FILE).exists(),
            "nothing to rewrite"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
