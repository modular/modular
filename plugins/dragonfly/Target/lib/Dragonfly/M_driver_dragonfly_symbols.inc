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
//
// The manifest of every `M_driver_dragonfly_*` entry point the dragonfly
// plugin exports on top of the HAL, sorted into capability groups. It has the
// format and the rules of `SDK/include/HAL/M_driver_hal_symbols.inc`: define
// either or both macros, then include this file. Every group here is optional,
// so a plugin exports all of a group or none of it. `DragonflyPluginTest`
// checks the plugin's exports against this list, and
// `test_symbol_manifest.mojo` checks the Mojo bindings against it.

#ifndef M_DRIVER_HAL_GROUP
#define M_DRIVER_HAL_GROUP(group, required)
#endif
#ifndef M_DRIVER_HAL_SYMBOL
#define M_DRIVER_HAL_SYMBOL(group, name)
#endif

// M_driver_dragonfly_comm.h
M_DRIVER_HAL_GROUP(dragonfly_collectives, 0)
M_DRIVER_HAL_SYMBOL(dragonfly_collectives, dragonfly_comm_get)
M_DRIVER_HAL_SYMBOL(dragonfly_collectives, dragonfly_all_reduce_sum)
M_DRIVER_HAL_SYMBOL(dragonfly_collectives, dragonfly_broadcast)
M_DRIVER_HAL_SYMBOL(dragonfly_collectives, dragonfly_all_gather)

// M_driver_dragonfly_device.h
M_DRIVER_HAL_GROUP(dragonfly_device, 0)
M_DRIVER_HAL_SYMBOL(dragonfly_device, dragonfly_device_attribute)

// M_driver_dragonfly_profiling.h
M_DRIVER_HAL_GROUP(dragonfly_profiling, 0)
M_DRIVER_HAL_SYMBOL(dragonfly_profiling, dragonfly_profiling_start)
M_DRIVER_HAL_SYMBOL(dragonfly_profiling, dragonfly_profiling_stop)
M_DRIVER_HAL_SYMBOL(dragonfly_profiling, dragonfly_profiling_active)

// M_driver_dragonfly_qshmem.h
M_DRIVER_HAL_GROUP(dragonfly_qshmem, 0)
M_DRIVER_HAL_SYMBOL(dragonfly_qshmem, dragonfly_qshmem_available)
M_DRIVER_HAL_SYMBOL(dragonfly_qshmem, dragonfly_qshmem_get_unique_id)
M_DRIVER_HAL_SYMBOL(dragonfly_qshmem, dragonfly_qshmem_comm_init)
M_DRIVER_HAL_SYMBOL(dragonfly_qshmem, dragonfly_qshmem_malloc)
M_DRIVER_HAL_SYMBOL(dragonfly_qshmem, dragonfly_qshmem_finalize)

// M_driver_dragonfly_queue.h
M_DRIVER_HAL_GROUP(dragonfly_launch, 0)
M_DRIVER_HAL_SYMBOL(dragonfly_launch, dragonfly_queue_execute)

#undef M_DRIVER_HAL_GROUP
#undef M_DRIVER_HAL_SYMBOL
