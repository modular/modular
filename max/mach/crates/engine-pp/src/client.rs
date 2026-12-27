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
//! Independent ordered plan and completion connections for every worker.

use std::time::Duration;

use engine_proto::v1::{
    PipelineDrainRequest, PipelineEvent, PipelineEventsRequest, PipelineInitializeRequest,
    PipelinePlan, pipeline_worker_client::PipelineWorkerClient,
};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::transport::{Channel, Endpoint};

use crate::{PROTOCOL_VERSION, coordinator::Coordinator};

/// The arena registration in Initialize can exceed tonic's 4 MiB default.
const MAX_STAGE_MESSAGE_BYTES: usize = 256 * 1024 * 1024;

pub struct WorkerConnection {
    pub endpoint: String,
    pub initialize: PipelineInitializeRequest,
}

pub struct WorkerClients {
    /// Initialize replies in stage order. Taken once before admission opens.
    pub export_descriptors: Vec<Option<engine_proto::v1::PipelineExportDescriptor>>,
    plans: Vec<mpsc::Sender<PipelinePlan>>,
    control: Vec<PipelineWorkerClient<Channel>>,
    pub events: mpsc::Receiver<Result<PipelineEvent, String>>,
    tasks: Vec<tokio::task::JoinHandle<()>>,
    timeout: Duration,
}

impl WorkerClients {
    pub async fn connect(
        workers: Vec<WorkerConnection>,
        window: usize,
        timeout: Duration,
    ) -> Result<Self, String> {
        if workers.is_empty() || !(1..=crate::coordinator::MAX_WINDOW).contains(&window) {
            return Err("invalid worker count or window".into());
        }
        if workers
            .iter()
            .any(|worker| usize::try_from(worker.initialize.num_stages) != Ok(workers.len()))
        {
            return Err("worker count disagrees with declared stage count".into());
        }
        let (event_tx, events) = mpsc::channel(workers.len() * window * 5);
        let mut result = Self {
            export_descriptors: Vec::with_capacity(workers.len()),
            plans: vec![],
            control: vec![],
            events,
            tasks: vec![],
            timeout,
        };
        for (stage, worker) in workers.into_iter().enumerate() {
            let channel = Endpoint::from_shared(worker.endpoint)
                .map_err(|e| e.to_string())?
                .connect_timeout(timeout)
                .connect()
                .await
                .map_err(|e| e.to_string())?;
            let mut client = PipelineWorkerClient::new(channel)
                .max_decoding_message_size(MAX_STAGE_MESSAGE_BYTES);
            let response =
                tokio::time::timeout(timeout, client.initialize(worker.initialize.clone()))
                    .await
                    .map_err(|e| e.to_string())?
                    .map_err(|e| e.to_string())?
                    .into_inner();
            if !response.ready
                || response.protocol_version != PROTOCOL_VERSION
                || response.artifact_digest != worker.initialize.artifact_digest
                || response.stage_id != worker.initialize.stage_id
                || response.leaf_ratios != worker.initialize.leaf_ratios
                || response.huge_pages != worker.initialize.huge_pages
                || usize::try_from(response.stage_id).map_err(|e| e.to_string())? != stage
            {
                return Err(format!("stage {stage} refused pipeline initialization"));
            }
            result.export_descriptors.push(response.export_descriptor);
            let mut stream = tokio::time::timeout(
                timeout,
                client.events(PipelineEventsRequest {
                    identity: worker.initialize.identity.clone(),
                }),
            )
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?
            .into_inner();
            let sender = event_tx.clone();
            result.tasks.push(tokio::spawn(async move {
                loop {
                    let event = match stream.message().await {
                        Ok(Some(event)) => Ok(event),
                        Ok(None) => Err(format!("stage {stage} event stream closed")),
                        Err(error) => Err(format!("stage {stage}: {error}")),
                    };
                    let terminal = event.is_err();
                    if sender.send(event).await.is_err() || terminal {
                        break;
                    }
                }
            }));
            let (sender, receiver) = mpsc::channel(window);
            result.plans.push(sender);
            result.control.push(client.clone());
            let sender = event_tx.clone();
            result.tasks.push(tokio::spawn(async move {
                let reason = match client.plans(ReceiverStream::new(receiver)).await {
                    Ok(_) => format!("stage {stage} plan stream closed"),
                    Err(error) => format!("stage {stage}: {error}"),
                };
                let _ = sender.send(Err(reason)).await;
            }));
        }
        Ok(result)
    }

    /// Acquires every queue credit before any worker can observe the work.
    pub fn publish(
        &self,
        coordinator: &mut Coordinator,
        plan: &PipelinePlan,
    ) -> Result<bool, String> {
        let mut permits = Vec::with_capacity(self.plans.len());
        for sender in &self.plans {
            match sender.clone().try_reserve_owned() {
                Ok(permit) => permits.push(permit),
                Err(mpsc::error::TrySendError::Full(_)) => return Ok(false),
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    return Err("pipeline worker plan connection closed".into());
                }
            }
        }
        coordinator.publish(plan.work_id)?;
        for permit in permits {
            permit.send(plan.clone());
        }
        Ok(true)
    }

    /// Connections for the PP dKV tier's calls to every stage.
    #[must_use]
    pub fn tier_client(
        &self,
        identity: engine_proto::v1::PipelineIdentity,
    ) -> crate::tier::TierClient {
        crate::tier::TierClient {
            clients: self.control.clone(),
            identity,
        }
    }

    pub async fn drain(
        &mut self,
        identity: engine_proto::v1::PipelineIdentity,
    ) -> Result<(), String> {
        let mut drains = tokio::task::JoinSet::new();
        for mut client in self.control.iter().cloned() {
            let timeout = self.timeout;
            let identity = identity.clone();
            drains.spawn(async move {
                let response = tokio::time::timeout(
                    timeout,
                    client.drain(PipelineDrainRequest {
                        identity: Some(identity),
                    }),
                )
                .await
                .map_err(|e| e.to_string())?
                .map_err(|e| e.to_string())?
                .into_inner();
                if !response.quiescent {
                    return Err("worker did not settle native operations".to_string());
                }
                Ok(())
            });
        }
        while let Some(result) = drains.join_next().await {
            result.map_err(|e| e.to_string())??;
        }
        Ok(())
    }
}

impl Drop for WorkerClients {
    fn drop(&mut self) {
        for task in &self.tasks {
            task.abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use engine_proto::v1::{PipelineIdentity, PipelineRow};

    use super::*;

    #[test]
    fn saturated_worker_queue_does_not_partially_publish() {
        let identity = PipelineIdentity {
            replica_id: "test".into(),
            epoch: 1,
        };
        let mut coordinator = Coordinator::new(identity, 2, 1).unwrap();
        let plan = coordinator
            .reserve(
                vec![PipelineRow {
                    sampling: None,
                    request_id: 1,
                    chunk_end: 1,
                    ..PipelineRow::default()
                }],
                vec![1],
                vec![0, 1],
                Instant::now(),
            )
            .unwrap();
        let (first, mut first_rx) = mpsc::channel(1);
        let (second, mut second_rx) = mpsc::channel(1);
        second.try_send(plan.clone()).unwrap();
        let (_events_tx, events) = mpsc::channel(1);
        let clients = WorkerClients {
            export_descriptors: Vec::new(),
            plans: vec![first, second],
            control: vec![],
            events,
            tasks: vec![],
            timeout: Duration::from_secs(1),
        };
        assert!(!clients.publish(&mut coordinator, &plan).unwrap());
        assert!(matches!(
            first_rx.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));
        assert_eq!(second_rx.try_recv().unwrap(), plan);
        // The unpublished reservation remains rollbackable, and credits were returned.
        coordinator.rollback(plan.work_id).unwrap();
        let plan = coordinator
            .reserve(plan.rows, plan.token_ids, plan.row_offsets, Instant::now())
            .unwrap();
        assert!(clients.publish(&mut coordinator, &plan).unwrap());
        assert_eq!(first_rx.try_recv().unwrap(), plan);
        assert_eq!(second_rx.try_recv().unwrap(), plan);
    }
}
