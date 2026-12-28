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
// The OpenCL entry points this plugin calls, resolved at run time from the
// OpenCL runtime. No OpenCL library is linked, so the plugin builds and loads
// on a host without one and reports no devices there.
//
//===----------------------------------------------------------------------===//

#ifndef PLUGINS_OPENCL_TARGET_LIB_OPENCLDRIVER_OPENCLAPI_H
#define PLUGINS_OPENCL_TARGET_LIB_OPENCLDRIVER_OPENCLAPI_H

#include <CL/cl.h>

/// The types come from the Khronos headers because the out-parameter types
/// vary per entry point, and a hand-written signature with a wrong size
/// truncates silently.
struct OpenCLApi {
  decltype(&::clGetPlatformIDs) clGetPlatformIDs = nullptr;
  decltype(&::clGetPlatformInfo) clGetPlatformInfo = nullptr;
  decltype(&::clGetDeviceIDs) clGetDeviceIDs = nullptr;
  decltype(&::clGetDeviceInfo) clGetDeviceInfo = nullptr;
  decltype(&::clCreateContext) clCreateContext = nullptr;
  decltype(&::clReleaseContext) clReleaseContext = nullptr;
  decltype(&::clCreateCommandQueueWithProperties)
      clCreateCommandQueueWithProperties = nullptr;
  decltype(&::clReleaseCommandQueue) clReleaseCommandQueue = nullptr;
  decltype(&::clFinish) clFinish = nullptr;
  decltype(&::clFlush) clFlush = nullptr;
  decltype(&::clEnqueueMarkerWithWaitList) clEnqueueMarkerWithWaitList =
      nullptr;
  decltype(&::clEnqueueBarrierWithWaitList) clEnqueueBarrierWithWaitList =
      nullptr;
  decltype(&::clWaitForEvents) clWaitForEvents = nullptr;
  decltype(&::clGetEventInfo) clGetEventInfo = nullptr;
  decltype(&::clReleaseEvent) clReleaseEvent = nullptr;
  decltype(&::clGetExtensionFunctionAddressForPlatform)
      clGetExtensionFunctionAddressForPlatform = nullptr;
  decltype(&::clCreateProgramWithIL) clCreateProgramWithIL = nullptr;
  decltype(&::clBuildProgram) clBuildProgram = nullptr;
  decltype(&::clGetProgramBuildInfo) clGetProgramBuildInfo = nullptr;
  decltype(&::clReleaseProgram) clReleaseProgram = nullptr;
  decltype(&::clCreateKernel) clCreateKernel = nullptr;
  decltype(&::clReleaseKernel) clReleaseKernel = nullptr;
  decltype(&::clSetKernelArg) clSetKernelArg = nullptr;
  decltype(&::clEnqueueNDRangeKernel) clEnqueueNDRangeKernel = nullptr;
  /// Optional: null when the runtime lacks it. Only a kernel that takes a
  /// struct holding a pointer needs it, so its absence makes that kernel
  /// unsupported rather than hiding every device.
  decltype(&::clSetKernelExecInfo) clSetKernelExecInfo = nullptr;
};

/// Returns the process-wide entry-point table, or null when no usable OpenCL
/// runtime was found. The runtime is opened on the first call and never
/// closed.
const OpenCLApi *openCLApi();

#endif // PLUGINS_OPENCL_TARGET_LIB_OPENCLDRIVER_OPENCLAPI_H
