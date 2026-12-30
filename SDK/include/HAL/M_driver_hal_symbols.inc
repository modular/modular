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

// The manifest of every `M_driver_*` entry point a plugin can export, sorted
// into capability groups. It is the one list of the interface: the C++
// conformance fixture resolves it and a test holds the Mojo bindings to it.
//
// Define either or both macros, then include this file:
//
//   M_DRIVER_HAL_GROUP(group, required)
//   M_DRIVER_HAL_SYMBOL(group, name)
//
// A group comes before its symbols, and `name` omits the `M_driver_` prefix.
// Every plugin exports each symbol of a required group (`required` is 1). A
// plugin exports every symbol of an optional group (`required` is 0) or none of
// them; a host treats a missing optional group as an absent capability and
// still loads the plugin, and refuses a plugin that exports part of one. This
// file undefines both macros at its end.
//
// A group tells what a plugin exports, and a device property tells what one
// device supports. A capability that every device of a plugin has or lacks
// together needs only its group: a plugin without it exports no stubs. When a
// capability can differ between devices of one plugin, a device capability
// property (`M_driver_device.h`) also reports it for each device, and a device
// that reports 0 returns M_DRIVER_STATUS_UNSUPPORTED from the group's entry
// points. A device reports 1 only when its plugin exports the group.
//
// To change the interface:
//
// - Add a capability as a new optional group. A host finds it by its symbols,
//   so the interface version (`M_driver_version`) does not change.
// - Never add, remove or change a symbol of a group that a plugin already
//   exports. A plugin built against the old list exports part of the new one,
//   and a host then refuses it. Extend a group with a new group that needs it,
//   as `completion_flag_reset` does.
// - A change to the `core` group changes the interface version.

#ifndef M_DRIVER_HAL_GROUP
#define M_DRIVER_HAL_GROUP(group, required)
#endif
#ifndef M_DRIVER_HAL_SYMBOL
#define M_DRIVER_HAL_SYMBOL(group, name)
#endif

M_DRIVER_HAL_GROUP(core, 1)
M_DRIVER_HAL_SYMBOL(core, status_message)
M_DRIVER_HAL_SYMBOL(core, create)
M_DRIVER_HAL_SYMBOL(core, destroy)
M_DRIVER_HAL_SYMBOL(core, property)
M_DRIVER_HAL_SYMBOL(core, device_count)
M_DRIVER_HAL_SYMBOL(core, device_get)
M_DRIVER_HAL_SYMBOL(core, device_attribute)
M_DRIVER_HAL_SYMBOL(core, device_property)
M_DRIVER_HAL_SYMBOL(core, context_create)
M_DRIVER_HAL_SYMBOL(core, context_destroy)
M_DRIVER_HAL_SYMBOL(core, context_memory_info)
M_DRIVER_HAL_SYMBOL(core, memory_alloc_pinned)
M_DRIVER_HAL_SYMBOL(core, memory_alloc_sync)
M_DRIVER_HAL_SYMBOL(core, memory_free_pinned)
M_DRIVER_HAL_SYMBOL(core, memory_free_sync)
M_DRIVER_HAL_SYMBOL(core, memory_wrap)
M_DRIVER_HAL_SYMBOL(core, memory_unwrap)
M_DRIVER_HAL_SYMBOL(core, memory_property)
M_DRIVER_HAL_SYMBOL(core, queue_create)
M_DRIVER_HAL_SYMBOL(core, queue_destroy)
M_DRIVER_HAL_SYMBOL(core, queue_copy_to_device)
M_DRIVER_HAL_SYMBOL(core, queue_copy_from_device)
M_DRIVER_HAL_SYMBOL(core, queue_copy_intra_device)
M_DRIVER_HAL_SYMBOL(core, queue_copy_inter_device)
M_DRIVER_HAL_SYMBOL(core, copy_to_device_sync)
M_DRIVER_HAL_SYMBOL(core, copy_from_device_sync)
M_DRIVER_HAL_SYMBOL(core, copy_intra_device_sync)
M_DRIVER_HAL_SYMBOL(core, copy_inter_device_sync)
M_DRIVER_HAL_SYMBOL(core, set_memory_sync)
M_DRIVER_HAL_SYMBOL(core, fill_sync)
M_DRIVER_HAL_SYMBOL(core, queue_set_memory)
M_DRIVER_HAL_SYMBOL(core, queue_fill)
M_DRIVER_HAL_SYMBOL(core, queue_execute)
M_DRIVER_HAL_SYMBOL(core, queue_record_event)
M_DRIVER_HAL_SYMBOL(core, queue_wait_for_events)
M_DRIVER_HAL_SYMBOL(core, queue_synchronize)
M_DRIVER_HAL_SYMBOL(core, queue_is_stream)
M_DRIVER_HAL_SYMBOL(core, queue_property)
M_DRIVER_HAL_SYMBOL(core, event_create)
M_DRIVER_HAL_SYMBOL(core, event_destroy)
M_DRIVER_HAL_SYMBOL(core, event_synchronize)
M_DRIVER_HAL_SYMBOL(core, is_event_ready)
M_DRIVER_HAL_SYMBOL(core, bundle_load)
M_DRIVER_HAL_SYMBOL(core, bundle_unload)
M_DRIVER_HAL_SYMBOL(core, function_load)
M_DRIVER_HAL_SYMBOL(core, function_unload)
M_DRIVER_HAL_SYMBOL(core, function_property)
M_DRIVER_HAL_SYMBOL(core, function_set_attribute)

// M_driver_context.h: the calling thread's current context, for vendor
// libraries that read it.
M_DRIVER_HAL_GROUP(current_context, 0)
M_DRIVER_HAL_SYMBOL(current_context, context_set_current)
M_DRIVER_HAL_SYMBOL(current_context, context_get_current_driver_context)
M_DRIVER_HAL_SYMBOL(current_context, context_set_current_driver_context)

// M_driver_queue.h: a host function that runs in queue order.
M_DRIVER_HAL_GROUP(host_func, 0)
M_DRIVER_HAL_SYMBOL(host_func, queue_launch_host_func)

// M_driver_queue.h: priority queues and their context's priority range.
M_DRIVER_HAL_GROUP(queue_priority, 0)
M_DRIVER_HAL_SYMBOL(queue_priority, context_queue_priority_range)
M_DRIVER_HAL_SYMBOL(queue_priority, queue_create_with_priority)

// M_driver_memory.h: allocation and free ordered on a queue.
M_DRIVER_HAL_GROUP(memory_async, 0)
M_DRIVER_HAL_SYMBOL(memory_async, memory_alloc_async)
M_DRIVER_HAL_SYMBOL(memory_async, memory_free_async)

// M_driver_function.h: resident blocks per multiprocessor.
M_DRIVER_HAL_GROUP(occupancy, 0)
M_DRIVER_HAL_SYMBOL(occupancy, function_occupancy_max_active_blocks)

// M_driver_tma.h
M_DRIVER_HAL_GROUP(tensor_map, 0)
M_DRIVER_HAL_SYMBOL(tensor_map, tensor_map_encode_tiled)
M_DRIVER_HAL_SYMBOL(tensor_map, tensor_map_encode_im2col)

// M_driver_peer.h
M_DRIVER_HAL_GROUP(peer_access, 0)
M_DRIVER_HAL_SYMBOL(peer_access, device_can_access_peer)
M_DRIVER_HAL_SYMBOL(peer_access, context_enable_peer_access)
M_DRIVER_HAL_SYMBOL(peer_access, device_peer_property)

// M_driver_flag.h. The reset and address groups each need `completion_flag`.
M_DRIVER_HAL_GROUP(completion_flag, 0)
M_DRIVER_HAL_SYMBOL(completion_flag, flag_create)
M_DRIVER_HAL_SYMBOL(completion_flag, flag_destroy)
M_DRIVER_HAL_SYMBOL(completion_flag, flag_signal)
M_DRIVER_HAL_SYMBOL(completion_flag, flag_load)
M_DRIVER_HAL_SYMBOL(completion_flag, flag_conditions)
M_DRIVER_HAL_SYMBOL(completion_flag, queue_wait_flag)
M_DRIVER_HAL_SYMBOL(completion_flag, queue_signal_flag)
M_DRIVER_HAL_GROUP(completion_flag_reset, 0)
M_DRIVER_HAL_SYMBOL(completion_flag_reset, flag_reset)
M_DRIVER_HAL_GROUP(completion_flag_address, 0)
M_DRIVER_HAL_SYMBOL(completion_flag_address, flag_device_address)

// M_driver_trace_capture.h
M_DRIVER_HAL_GROUP(trace_capture, 0)
M_DRIVER_HAL_SYMBOL(trace_capture, trace_capture_start)
M_DRIVER_HAL_SYMBOL(trace_capture, trace_capture_stop)

// M_driver_host_register.h
M_DRIVER_HAL_GROUP(host_register, 0)
M_DRIVER_HAL_SYMBOL(host_register, memory_host_register)
M_DRIVER_HAL_SYMBOL(host_register, memory_host_unregister)
M_DRIVER_HAL_SYMBOL(host_register, memory_host_register_flags)

// M_driver_device_print.h
M_DRIVER_HAL_GROUP(device_print, 0)
M_DRIVER_HAL_SYMBOL(device_print, device_print_set_enabled)
M_DRIVER_HAL_SYMBOL(device_print, device_print_is_enabled)

// M_driver_vmm.h
M_DRIVER_HAL_GROUP(vmm, 0)
M_DRIVER_HAL_SYMBOL(vmm, memory_vmm_granularity)
M_DRIVER_HAL_SYMBOL(vmm, memory_reserve)
M_DRIVER_HAL_SYMBOL(vmm, memory_physical_create)
M_DRIVER_HAL_SYMBOL(vmm, memory_physical_release)
M_DRIVER_HAL_SYMBOL(vmm, memory_map)
M_DRIVER_HAL_SYMBOL(vmm, memory_unmap)
M_DRIVER_HAL_SYMBOL(vmm, memory_set_access)

// M_driver_allocation_range.h
M_DRIVER_HAL_GROUP(allocation_range, 0)
M_DRIVER_HAL_SYMBOL(allocation_range, memory_bytes_to_allocation_end)

// M_driver_dmabuf.h
M_DRIVER_HAL_GROUP(dmabuf_export, 0)
M_DRIVER_HAL_SYMBOL(dmabuf_export, memory_export_dmabuf)

#undef M_DRIVER_HAL_GROUP
#undef M_DRIVER_HAL_SYMBOL
