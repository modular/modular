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

#include "Support/Telemetry/Telemetry.h"
#include "Support/Configuration.h"
#include "_core/Graph/Bindings.h"
#include "nanobind/nanobind.h"
#include "nanobind/stl/pair.h"
#include "nanobind/stl/string.h"
#include "nanobind/stl/vector.h"

#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;

void M::Graph::Python::bindTelemetryModule(nb::module_ m) {
  m.doc() = R"nbdoc(
      Reads the usage telemetry settings that the MAX engine uses.
  )nbdoc";

  m.def(
      "is_enabled",
      [] {
        auto configOr = M::Config::open();
        // A config that can't be read can't hold an opt-out, so stay silent.
        if (configOr.isError())
          return false;
        return M::Telemetry::isTelemetryEnabled(*configOr);
      },
      R"nbdoc(
      Returns whether usage telemetry is enabled.

      Reads the same setting as the MAX engine: the
      ``MODULAR_TELEMETRY_ENABLED`` environment variable, then the
      ``[telemetry] enabled`` key of ``modular.cfg``. Release builds default
      to enabled and development builds to disabled.
  )nbdoc");

  m.def(
      "is_crash_reporting_enabled",
      [] {
        auto configOr = M::Config::open();
        if (configOr.isError())
          return false;
        return M::Telemetry::isCrashReportingEnabled(*configOr);
      },
      R"nbdoc(
      Returns whether crash reporting is enabled.

      Reads the same setting as the MAX engine: the
      ``MODULAR_CRASH_REPORTING_ENABLED`` environment variable, then the
      ``[crash_reporting] enabled`` key of ``modular.cfg``. Defaults to
      :func:`is_enabled`.
  )nbdoc");

  m.def(
      "logs_export",
      [] {
        using Headers = std::vector<std::pair<std::string, std::string>>;
        auto configOr = M::Config::open();
        if (configOr.isError())
          return std::make_pair(std::string(), Headers());
        // One lookup, so the headers are always filtered for the endpoint
        // they are sent to.
        std::string endpoint = M::Telemetry::getLogsEndpoint(*configOr).str();
        Headers headers = M::Telemetry::getLogsHeaders(endpoint);
        return std::make_pair(std::move(endpoint), std::move(headers));
      },
      R"nbdoc(
      Returns where the MAX engine exports logs and the headers it sends.

      The first item is the OTLP/HTTP base URL. The second is the operator's
      ``OTEL_EXPORTER_OTLP_HEADERS`` and ``OTEL_EXPORTER_OTLP_LOGS_HEADERS``,
      or none when that URL is Modular's collector. Returns ``("", [])`` when
      the configuration can't be read.
  )nbdoc");

  m.def(
      "is_modular_endpoint",
      [](const std::string &endpoint) {
        return M::Telemetry::isModularEndpoint(endpoint);
      },
      nb::arg("endpoint"),
      R"nbdoc(
      Returns whether ``endpoint`` is Modular's collector.

      Exports there never carry the operator's OTLP headers.
  )nbdoc");
}
