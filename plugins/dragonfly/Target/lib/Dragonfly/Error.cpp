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

#include "Error.h"

const char *customStatusMessages[M_DRIVER_NUM_CUSTOM_STATUS_CODES] = {
    /*-0*/ "Timeout",
    /*-1*/ "The device already has a context",
    /*-2*/ "The context already has a queue",
    /*-3*/ "Launch maps more memory into a core than its address window holds",
    /*-4*/ "No capacity for another kernel executable",
};
