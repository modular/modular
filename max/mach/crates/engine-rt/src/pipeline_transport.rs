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
//! Host-fenced BF16 pipeline boundaries over independent native NCCL channels.

use std::{
    ffi::CStr,
    ptr::NonNull,
    time::{Duration, Instant},
};

use engine_core::{RuntimeBridge, TensorHandle};
use max_sys_internal::{
    MExtPPChannel, MExtPPCompletion, m_ext_pp_nccl_abort, m_ext_pp_nccl_completion_free,
    m_ext_pp_nccl_create_for_device, m_ext_pp_nccl_destroy, m_ext_pp_nccl_last_error,
    m_ext_pp_nccl_poll, m_ext_pp_nccl_recv_bf16, m_ext_pp_nccl_send_bf16, m_ext_pp_nccl_unique_id,
};

/// Boundary operations on the stage's execution thread.
///
/// Receive returns only once MAX can read the destination; send returns only
/// once its source can be released. A posted send returns at once: its source
/// stays leased until [`Self::poll_sends`] reports it complete, in posting
/// order. An error never grants buffer reuse, so the owning runner
/// quarantines its runtime until process exit.
pub trait PipelineActivationTransport: Send {
    fn receive(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        tensor: &TensorHandle,
        elements: usize,
    ) -> Result<(), String>;
    fn send(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        tensor: &TensorHandle,
        elements: usize,
    ) -> Result<(), String>;
    /// Starts a send without waiting for the peer and returns whether it has
    /// already completed; the default waits, so it always has.
    fn post_send(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        tensor: &TensorHandle,
        elements: usize,
    ) -> Result<bool, String> {
        self.send(rt, tensor, elements).map(|()| true)
    }
    /// How many of the oldest posted sends completed since the last call.
    fn poll_sends(&mut self) -> Result<usize, String> {
        Ok(0)
    }
    fn drain(&mut self) -> Result<(), String>;
}

/// Owns one communicator and its independently polled communication stream.
///
/// The MAX runtime used to create this channel must outlive it. Native
/// initialization and abort require a separate process watchdog.
pub struct PipelineNcclChannel {
    channel: Option<NonNull<MExtPPChannel>>,
    pending: Vec<NonNull<MExtPPCompletion>>,
    /// When the oldest pending transfer was posted.
    oldest_posted: Option<Instant>,
    peer: i32,
    timeout: Duration,
    poisoned: bool,
}

// Every native operation is serialized on the worker's dedicated execution
// thread. The shim restores the captured CUDA context on each call.
unsafe impl Send for PipelineNcclChannel {}

impl PipelineNcclChannel {
    /// Produces a bootstrap ID to distribute unchanged to the edge's workers.
    ///
    /// # Errors
    /// Returns native bootstrap/library errors.
    pub fn unique_id() -> Result<[u8; 128], String> {
        let mut id = [0; 128];
        // SAFETY: id is writable for the exact native bootstrap ID size.
        if unsafe { m_ext_pp_nccl_unique_id(id.as_mut_ptr(), id.len()) } != 0 {
            return Err(native_error());
        }
        Ok(id)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn create(
        device: *const max_sys::M_Device,
        id: &[u8; 128],
        rank: i32,
        ranks: i32,
        ordinal: i32,
        peer: i32,
        timeout: Duration,
    ) -> Result<Self, String> {
        if device.is_null()
            || ranks < 2
            || rank < 0
            || rank >= ranks
            || peer < 0
            || peer >= ranks
            || peer == rank
            || ordinal < 0
            || timeout.is_zero()
        {
            return Err("invalid NCCL pipeline channel geometry".into());
        }
        let mut raw = std::ptr::null_mut();
        // SAFETY: device belongs to the initialized runtime; id lives across
        // initialization and raw is an exclusive output pointer.
        if unsafe {
            m_ext_pp_nccl_create_for_device(
                device,
                id.as_ptr(),
                id.len(),
                rank,
                ranks,
                ordinal,
                &raw mut raw,
            )
        } != 0
        {
            return Err(native_error());
        }
        Ok(Self {
            channel: Some(NonNull::new(raw).ok_or("native NCCL creation returned null")?),
            pending: vec![],
            oldest_posted: None,
            peer,
            timeout,
            poisoned: false,
        })
    }

    /// Posts one transfer and leases its completion handle at the back of
    /// `pending`. A receive or blocking send requires no earlier one pending.
    fn post(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        tensor: &TensorHandle,
        elements: usize,
        receive: bool,
    ) -> Result<NonNull<MExtPPCompletion>, String> {
        if self.poisoned
            || tensor.is_null()
            || elements == 0
            || rt.tensor_dtype(tensor) != engine_core::Dtype::Bfloat16
            || elements > rt.tensor_num_elements(tensor)
        {
            return Err("pipeline transport is poisoned or its transfer is invalid".into());
        }
        let channel = self.channel.ok_or("pipeline channel has drained")?;
        let mut completion = std::ptr::null_mut();
        // SAFETY: runner retains the tensor and its runtime across completion,
        // or quarantines both on error. Send's producer has been host-fenced.
        let rc = unsafe {
            let data = rt.tensor_data(tensor);
            if receive {
                m_ext_pp_nccl_recv_bf16(
                    channel.as_ptr(),
                    data.cast_mut().cast(),
                    elements,
                    self.peer,
                    &raw mut completion,
                )
            } else {
                m_ext_pp_nccl_send_bf16(
                    channel.as_ptr(),
                    data.cast(),
                    elements,
                    self.peer,
                    &raw mut completion,
                )
            }
        };
        let completion = NonNull::new(completion);
        if let Some(completion) = completion {
            self.pending.push(completion);
            self.oldest_posted.get_or_insert_with(Instant::now);
        }
        if rc != 0 {
            self.poisoned = true;
            return Err(native_error());
        }
        completion.ok_or_else(|| {
            self.poisoned = true;
            "native NCCL transfer returned no completion".to_owned()
        })
    }

    /// Whether `completion`, this channel's oldest, has finished; frees it if so.
    fn try_complete(&mut self, completion: NonNull<MExtPPCompletion>) -> Result<bool, String> {
        let channel = self.channel.ok_or("pipeline channel has drained")?;
        // SAFETY: completion belongs to this live channel and remains owned.
        match unsafe { m_ext_pp_nccl_poll(channel.as_ptr(), completion.as_ptr()) } {
            1 => {}
            0 => return Ok(false),
            _ => {
                self.poisoned = true;
                return Err(native_error());
            }
        }
        // SAFETY: polling proved completion, so the native lease can be freed.
        if unsafe { m_ext_pp_nccl_completion_free(channel.as_ptr(), completion.as_ptr()) } != 0 {
            self.poisoned = true;
            return Err(native_error());
        }
        self.pending.remove(0);
        self.oldest_posted = (!self.pending.is_empty()).then(Instant::now);
        Ok(true)
    }

    fn transfer(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        tensor: &TensorHandle,
        elements: usize,
        receive: bool,
    ) -> Result<(), String> {
        if !self.pending.is_empty() {
            return Err("pipeline transport is poisoned or its transfer is invalid".into());
        }
        let completion = self.post(rt, tensor, elements, receive)?;
        let started = Instant::now();
        while !self.try_complete(completion)? {
            if started.elapsed() >= self.timeout {
                self.poisoned = true;
                return Err(format!(
                    "pipeline activation {} of {elements} elements timed out after {:?}: \
                     peer rank {} never {}",
                    if receive { "receive" } else { "send" },
                    self.timeout,
                    self.peer,
                    if receive { "sent" } else { "received" },
                ));
            }
            // Short: a receive that lands is on the next stage's critical path.
            std::thread::sleep(Duration::from_micros(50));
        }
        Ok(())
    }
}

impl PipelineActivationTransport for PipelineNcclChannel {
    fn receive(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        tensor: &TensorHandle,
        elements: usize,
    ) -> Result<(), String> {
        self.transfer(rt, tensor, elements, true)
    }

    fn send(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        tensor: &TensorHandle,
        elements: usize,
    ) -> Result<(), String> {
        self.transfer(rt, tensor, elements, false)
    }

    fn post_send(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        tensor: &TensorHandle,
        elements: usize,
    ) -> Result<bool, String> {
        self.post(rt, tensor, elements, false).map(|_| false)
    }

    /// Times out the oldest send `timeout` after the one before it finished,
    /// so a peer that stops receiving fails the stage as a blocking send would.
    fn poll_sends(&mut self) -> Result<usize, String> {
        let mut completed = 0;
        while let Some(&oldest) = self.pending.first() {
            if !self.try_complete(oldest)? {
                if self
                    .oldest_posted
                    .is_some_and(|posted| posted.elapsed() >= self.timeout)
                {
                    self.poisoned = true;
                    return Err(format!(
                        "pipeline activation send timed out after {:?} with {} sends pending: \
                         peer rank {} stopped receiving",
                        self.timeout,
                        self.pending.len(),
                        self.peer,
                    ));
                }
                break;
            }
            completed += 1;
        }
        Ok(completed)
    }

    fn drain(&mut self) -> Result<(), String> {
        let Some(channel) = self.channel else {
            return Ok(());
        };
        // Posted sends finish once their peer receives them; give them the
        // transfer timeout before aborting.
        let started = Instant::now();
        while !self.poisoned && !self.pending.is_empty() && started.elapsed() < self.timeout {
            self.poll_sends()?;
            std::thread::sleep(Duration::from_millis(1));
        }
        if self.poisoned || !self.pending.is_empty() {
            // SAFETY: channel is live; buffers remain quarantined by the runner.
            if unsafe { m_ext_pp_nccl_abort(channel.as_ptr()) } != 0 {
                return Err(native_error());
            }
        }
        while let Some(&completion) = self.pending.first() {
            // SAFETY: after abort these handles can be freed, but buffers cannot
            // be reused until the complete runtime has been torn down.
            if unsafe { m_ext_pp_nccl_completion_free(channel.as_ptr(), completion.as_ptr()) } != 0
            {
                return Err(native_error());
            }
            self.pending.remove(0);
        }
        // SAFETY: channel has no remaining native completion handles.
        if unsafe { m_ext_pp_nccl_destroy(channel.as_ptr()) } != 0 {
            return Err(native_error());
        }
        self.channel = None;
        Ok(())
    }
}

impl Drop for PipelineNcclChannel {
    fn drop(&mut self) {
        // A failed native teardown remains allocated until process termination.
        let _ = self.drain();
    }
}

fn native_error() -> String {
    // SAFETY: bridge owns a NUL-terminated thread-local error string.
    let ptr = unsafe { m_ext_pp_nccl_last_error() };
    if ptr.is_null() {
        return "native NCCL pipeline operation failed".into();
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}
