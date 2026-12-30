# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""The GLM-5.3-Flash KDA decode layer kernel as a trace component,
AI100.

`glm53_kda_layer_kernel` built with `-D GLM53_LAYER_STAMP=True` records, per
thread, one point event at the end of every stage and barrier
(`layer_trace.mojo`). This module holds the layer's stage program and, from
it, writes one launch of one rank as

- the plan dump (`write_plan`) that the trace tools read, and
- a trace file in the binary trace format (`write_trace`), where every stage is an op
  that runs from the thread's previous event to its own.

The program is a flat list of ops, the same for every thread. A stage a core
may skip (the KDA core's inner stages on a core with no head) is an optional
statement: a loop of trip zero or one. A thread's events must follow the
program, so a trace that is written conforms to its plan. Barriers are ops
too: the time a thread spends in one is its wait for the slowest thread, which
the trace tools show per op.

The cores' PCYCLE counters are not aligned. Each group's anchor is its entry
PCYCLE moved by the group's UTIMER offset to the earliest entry, so the groups
share one time origin.
"""

from std.builtin.sort import sort

from builtin_kernels.qaic.glm53.layer_trace import (
    GLM53_TRACE_HDR_WORDS,
    GLM53_TRACE_MAGIC,
    GLM53_TRACE_SLOT_WORDS,
    GLM53_TRACE_SLOTS,
    ST_AR_A,
    ST_AR_F,
    ST_BAR_CORE,
    ST_BAR_PROJ,
    ST_BAR_GATES,
    ST_BAR_MHC_A,
    ST_BAR_MHC_F,
    ST_BAR_MOE_PHASE1,
    ST_BAR_MOE_PHASE2,
    ST_BAR_MOE_ROUTE,
    ST_BAR_MOE_ROUTER,
    ST_BAR_NORM_A,
    ST_BAR_NORM_F,
    ST_GEMV_PROJ,
    ST_GEMV_GATES,
    ST_GEMV_O,
    ST_KC_CONV,
    ST_KC_LOAD,
    ST_KC_NORM,
    ST_KC_PREP,
    ST_KC_RECUR,
    ST_KC_STORE,
    ST_MHC_COLLAPSE,
    ST_MHC_DEFER,
    ST_MHC_EPI,
    ST_MHC_LOAD,
    ST_MHC_MAP_A,
    ST_MHC_MAP_F,
    ST_MHC_MIX,
    ST_MOE_COMBINE,
    ST_MOE_PHASE1,
    ST_MOE_PHASE2,
    ST_MOE_ROUTE,
    ST_MOE_ROUTER,
    ST_NORM_A,
    ST_NORM_F,
    ST_RT_LOAD,
    ST_RT_ROUTE,
    ST_RT_SORT,
    ST_RT_TABLES,
    ST_WB_F,
)
from qaic_max.target import NPU_NUM_THREADS

comptime NUM_AGENTS: Int = NPU_NUM_THREADS
comptime HVX_AGENTS: Int = 4
"""Threads 0 to 3 compute; thread 4 is the DMA and HMX thread."""
comptime UTIMER_HZ: Float64 = 19.2e6
comptime TRACE_MAGIC: UInt64 = 0x3243525441544B4D
comptime TRACE_VERSION: UInt64 = 2
comptime TRACE_HDR: Int = 8
comptime TRACE_WORDS_QUANTUM: Int = 512
comptime NUM_KARGS: Int = 1


@fieldwise_init
struct Stage(Copyable, Movable):
    """One op of the layer's program: the stage whose end event has `id`,
    `optional` for a stage a thread may skip."""

    var id: Int
    var name: String
    var optional: Bool


def _stage(id: Int, name: String) -> Stage:
    return Stage(id, name, False)


def _maybe(id: Int, name: String) -> Stage:
    return Stage(id, name, True)


def layer_program() -> List[Stage]:
    """The MoE decode layer's stages in kernel order."""
    var p = List[Stage]()
    p.append(_maybe(ST_MHC_LOAD, "mhc_load_a"))
    p.append(_maybe(ST_MHC_MIX, "mhc_mix_a"))
    p.append(_maybe(ST_MHC_EPI, "mhc_epilogue_a"))
    p.append(_maybe(ST_MHC_COLLAPSE, "mhc_collapse_a"))
    p.append(_stage(ST_MHC_MAP_A, "mhc_map_a"))
    p.append(_stage(ST_BAR_MHC_A, "bar_mhc_a"))
    p.append(_maybe(ST_NORM_A, "norm_a"))
    p.append(_maybe(ST_BAR_NORM_A, "bar_norm_a"))
    p.append(_stage(ST_GEMV_PROJ, "gemv_qkv_fa_beta_ga"))
    p.append(_stage(ST_BAR_PROJ, "bar_g_a"))
    p.append(_stage(ST_GEMV_GATES, "gemv_fb_gb"))
    p.append(_stage(ST_BAR_GATES, "bar_g_b"))
    p.append(_maybe(ST_KC_LOAD, "kc_load"))
    p.append(_maybe(ST_KC_CONV, "kc_conv"))
    p.append(_maybe(ST_KC_PREP, "kc_prep"))
    p.append(_maybe(ST_KC_RECUR, "kc_recur"))
    p.append(_maybe(ST_KC_NORM, "kc_norm"))
    p.append(_maybe(ST_KC_STORE, "kc_store"))
    p.append(_stage(ST_BAR_CORE, "bar_core"))
    p.append(_stage(ST_GEMV_O, "gemv_o"))
    p.append(_stage(ST_AR_A, "ar_a_prebar"))
    p.append(_stage(ST_AR_A + 1, "ar_a_collective"))
    p.append(_maybe(ST_MHC_DEFER, "mhc_defer_a"))
    p.append(_stage(ST_AR_A + 2, "ar_a_postbar"))
    p.append(_maybe(ST_MHC_LOAD, "mhc_load_f"))
    p.append(_maybe(ST_MHC_MIX, "mhc_mix_f"))
    p.append(_maybe(ST_MHC_EPI, "mhc_epilogue_f"))
    p.append(_maybe(ST_MHC_COLLAPSE, "mhc_collapse_f"))
    p.append(_stage(ST_MHC_MAP_F, "mhc_map_f"))
    p.append(_stage(ST_BAR_MHC_F, "bar_mhc_f"))
    p.append(_maybe(ST_NORM_F, "norm_f"))
    p.append(_maybe(ST_BAR_NORM_F, "bar_norm_f"))
    p.append(_stage(ST_MOE_ROUTER, "moe_router"))
    p.append(_stage(ST_BAR_MOE_ROUTER, "bar_router"))
    p.append(_maybe(ST_RT_LOAD, "route_load"))
    p.append(_maybe(ST_RT_ROUTE, "route_rows"))
    p.append(_maybe(ST_RT_SORT, "route_sort"))
    p.append(_maybe(ST_RT_TABLES, "route_tables"))
    p.append(_stage(ST_MOE_ROUTE, "moe_route"))
    p.append(_stage(ST_BAR_MOE_ROUTE, "bar_route"))
    p.append(_stage(ST_MOE_PHASE1, "moe_gate_up"))
    p.append(_stage(ST_BAR_MOE_PHASE1, "bar_gate_up"))
    p.append(_stage(ST_MOE_PHASE2, "moe_down"))
    p.append(_stage(ST_BAR_MOE_PHASE2, "bar_down"))
    p.append(_stage(ST_MOE_COMBINE, "moe_combine"))
    p.append(_stage(ST_AR_F, "ar_f_prebar"))
    p.append(_stage(ST_AR_F + 1, "ar_f_collective"))
    p.append(_maybe(ST_MHC_DEFER, "mhc_defer_f"))
    p.append(_stage(ST_AR_F + 2, "ar_f_postbar"))
    p.append(_stage(ST_WB_F, "wb_f"))
    return p^


def moe_program() -> List[Stage]:
    """The stages of a stand-alone `glm53_moe_decode_kernel` launch of one
    pass (the feed-forward site of `layer_program` without the mHC, norm and
    all-reduce stages around it)."""
    var p = List[Stage]()
    p.append(_stage(ST_MOE_ROUTER, "moe_router"))
    p.append(_stage(ST_BAR_MOE_ROUTER, "bar_router"))
    p.append(_maybe(ST_RT_LOAD, "route_load"))
    p.append(_maybe(ST_RT_ROUTE, "route_rows"))
    p.append(_maybe(ST_RT_SORT, "route_sort"))
    p.append(_maybe(ST_RT_TABLES, "route_tables"))
    p.append(_stage(ST_MOE_ROUTE, "moe_route"))
    p.append(_stage(ST_BAR_MOE_ROUTE, "bar_route"))
    p.append(_stage(ST_MOE_PHASE1, "moe_gate_up"))
    p.append(_stage(ST_BAR_MOE_PHASE1, "bar_gate_up"))
    p.append(_stage(ST_MOE_PHASE2, "moe_down"))
    p.append(_stage(ST_BAR_MOE_PHASE2, "bar_down"))
    p.append(_stage(ST_MOE_COMBINE, "moe_combine"))
    return p^


def mhc_program() -> List[Stage]:
    """The stages of a stand-alone one-token `mhc_mapping_shifted_body`
    launch. Only the cores with tokens run them, so each is optional."""
    var p = List[Stage]()
    p.append(_maybe(ST_MHC_LOAD, "mhc_load"))
    p.append(_maybe(ST_MHC_MIX, "mhc_mix"))
    p.append(_maybe(ST_MHC_EPI, "mhc_epilogue"))
    p.append(_maybe(ST_MHC_COLLAPSE, "mhc_collapse"))
    return p^


def _agent_block(agent: Int) -> Int:
    """Threads 0 to 3 are block 0, the DMA thread is block 1."""
    return 0 if agent < HVX_AGENTS else 1


struct ThreadSlot(Copyable, Movable):
    """One thread's event slot as the kernel wrote it."""

    var core: Int
    var tid: Int
    var count: Int
    var t_entry: Int
    var t_end: Int
    var u_entry: Int
    var u_end: Int
    var ids: List[Int]
    var clocks: List[Int]

    def __init__(
        out self,
        words: Pointer[UInt64, MutUnsafeAnyOrigin],
        core: Int,
        tid: Int,
    ) raises:
        """Reads the slot at `words`, which must hold a finished stamp."""
        self.core = core
        self.tid = tid
        self.count = Int(words.unsafe_offset(0)[])
        self.t_entry = Int(words.unsafe_offset(1)[])
        self.t_end = Int(words.unsafe_offset(2)[])
        self.u_entry = Int(words.unsafe_offset(5)[])
        self.u_end = Int(words.unsafe_offset(6)[])
        if words.unsafe_offset(4)[] != GLM53_TRACE_MAGIC:
            raise Error(String("core ", core, " thread ", tid, ": no stamp"))
        if words.unsafe_offset(3)[] != UInt64(core) | (UInt64(tid) << 16):
            raise Error(String("core ", core, " thread ", tid, ": wrong tag"))
        var kept = min(
            self.count, GLM53_TRACE_SLOT_WORDS - GLM53_TRACE_HDR_WORDS
        )
        self.ids = List[Int]()
        self.clocks = List[Int]()
        for i in range(kept):
            var w = words.unsafe_offset(GLM53_TRACE_HDR_WORDS + i)[]
            self.ids.append(Int(w >> 56))
            self.clocks.append(Int(w & 0x00FFFFFFFFFFFFFF))

    def dropped(self) -> Int:
        return self.count - len(self.ids)


def read_slots(
    tail: Pointer[UInt64, MutUnsafeAnyOrigin], num_cores: Int
) raises -> List[ThreadSlot]:
    """Every thread of every core, core-major. `tail` is the region the
    kernel wrote: `NUM_AGENTS` slots per core."""
    var slots = List[ThreadSlot]()
    for core in range(num_cores):
        for tid in range(NUM_AGENTS):
            var base = (core * NUM_AGENTS + tid) * GLM53_TRACE_SLOT_WORDS
            slots.append(ThreadSlot(tail.unsafe_offset(base), core, tid))
    return slots^


# ---------------------------------------------------------------- plan dump

comptime _TARGET_JSON: StaticString = (
    '{"name":"qaic","agent":"thread","group":"core","place":"core",'
    '"agents_per_group":5,"matrix_agent":4,"clock":{"name":"pcycle",'
    '"scope":"group","bits":64,"anchor":"cross_core_barrier"},'
    '"binding":{"ring":"slot_counters","rendezvous":"counting_barrier",'
    '"async_done":"issuer_wait"},"memory":{"local":"vtcm","global":"ddr"}}'
)

comptime _TRACE_JSON_HEAD: StaticString = '{"enabled":true,"hdr":8,"words":'
comptime _TRACE_JSON_TAIL: StaticString = (
    ',"vtcm_offset":0,"record":{"kind_shift":30,"stmt_shift":18,'
    '"stmt_bits":12,"point_shift":16,"iter_bits":16},"kinds":{"stamp":0,'
    '"loop":1},"points":{"begin":0,"end":1,"issued":2},"header":["events",'
    '"building_block","t_entry","t_barrier","t_anchor",'
    '"t_building_block_start","t_building_block_end","group_agent"],'
    '"idle_building_block":65535}'
)


def _stmt_row(
    kind: String,
    block: Int,
    op: Int,
    opname: String,
    val: Int,
    lid: Int,
    link: Int,
) -> String:
    return String(
        '{"kind":"',
        kind,
        '","building_block":',
        block,
        ',"dataflow":-1,"side":null,"op":',
        op,
        ',"opname":"',
        opname,
        '","o_lo":0,"o_n":0,"val":',
        val,
        ',"lid":',
        lid,
        ',"link":',
        link,
        ',"done":"none","commits":-1}',
    )


def _statements_per_block(program: List[Stage]) -> Int:
    var n = 0
    for s in program:
        n += 3 if s.optional else 1
    return n


def plan_text(
    program: List[Stage], name: String, vtcm_bytes: Int, trace_words: Int
) -> String:
    """The plan dump (format 6) of the program, as the trace tools read it. Both
    building blocks run the same statement list."""
    var per_block = _statements_per_block(program)
    var ops = List[String]()
    for s in program:
        ops.append(s.name)
    var stmts = List[String]()
    var nloops = 0
    for block in range(2):
        var first = block * per_block
        for i in range(len(program)):
            if program[i].optional:
                var here = len(stmts)
                stmts.append(
                    _stmt_row("loop", block, -1, "", 1, nloops, here + 2)
                )
                nloops += 1
                stmts.append(
                    _stmt_row("op", block, i, program[i].name, -1, -1, -1)
                )
                stmts.append(_stmt_row("end", block, -1, "", -1, -1, here))
            else:
                stmts.append(
                    _stmt_row("op", block, i, program[i].name, -1, -1, -1)
                )
        _ = first

    var out = String('{"version":6,"name":"', name, '"')
    out += String(',\n"target":', _TARGET_JSON)
    out += String(
        ',\n"vtcm_bytes":',
        vtcm_bytes,
        ',"sync_lines":0',
        ',\n"trace":',
        _TRACE_JSON_HEAD,
        trace_words,
        _TRACE_JSON_TAIL,
    )
    out += String(
        ',\n"nloops":', nloops, ',"kargs":["tokens"],"gtensors":["x","weights"]'
    )
    out += String(',\n"building_blocks":[\n')
    out += String(
        ' {"name":"hvx","kind":"vec","lo":0,"units":4,"first":0,"last":',
        per_block,
        "},\n",
    )
    out += String(
        ' {"name":"dma","kind":"vec","lo":4,"units":1,"first":',
        per_block,
        ',"last":',
        2 * per_block,
        "}]",
    )
    out += String(',\n"bufs":[]')
    out += String(',\n"dataflows":[]')
    out += String(
        ',\n"vals":[\n'
        ' {"kind":"karg","a":0,"b":-1,"k":0},\n'
        ' {"kind":"const","a":-1,"b":-1,"k":1}]'
    )
    out += String(',\n"stmts":[\n')
    for i in range(len(stmts)):
        out += String(" ", stmts[i], ",\n" if i + 1 < len(stmts) else "]")
    out += String(',\n"opnds":[]')
    out += String(',\n"ops":[\n')
    for i in range(len(ops)):
        out += String(
            ' {"name":"',
            ops[i],
            '","arity":0,"async":false,"writes":0,"lane_part":0,"whole":0}',
            ",\n" if i + 1 < len(ops) else "]",
        )
    out += String(',\n"tables":{}}\n')
    return out^


# ------------------------------------------------------------ trace export


struct _Walker(Movable):
    """Walks a thread's events against the program and writes its records."""

    var slot: ThreadSlot
    var pos: Int
    var cur: Int
    var records: List[UInt64]

    def __init__(out self, var slot: ThreadSlot):
        self.cur = slot.t_entry
        self.slot = slot^
        self.pos = 0
        self.records = List[UInt64]()

    def _where(self) -> String:
        return String("core ", self.slot.core, " thread ", self.slot.tid)

    def _put(mut self, kind: Int, stmt: Int, point: Int, it: Int, lo: Int):
        var hi = (
            (UInt64(kind) << 30)
            | (UInt64(stmt) << 18)
            | (UInt64(point) << 16)
            | UInt64(it & 0xFFFF)
        )
        self.records.append((hi << 32) | UInt64(lo & 0xFFFFFFFF))

    def _widen(self, lo: Int) -> Int:
        return self.cur + ((lo - self.cur) & 0xFFFFFFFF)

    def _take(mut self, stmt: Int, it: Int) raises:
        var end = self._widen(self.slot.clocks[self.pos])
        self._put(0, stmt, 0, it, self.cur)
        self._put(0, stmt, 1, it, end)
        self.cur = end
        self.pos += 1

    def run(mut self, program: List[Stage], first: Int) raises:
        var stmt = first
        for s in program:
            var next = (
                self.slot.ids[self.pos] if self.pos < len(self.slot.ids) else -1
            )
            if s.optional:
                var taken = next == s.id
                self._put(1, stmt, 0, 0, 1 if taken else 0)
                if taken:
                    self._take(stmt + 1, 0)
                stmt += 3
            else:
                if next != s.id:
                    raise Error(
                        String(
                            self._where(),
                            ": want stage ",
                            s.id,
                            " (",
                            s.name,
                            "), got ",
                            next,
                            " at event ",
                            self.pos,
                        )
                    )
                self._take(stmt, 0)
                stmt += 1
        if self.pos != len(self.slot.ids):
            raise Error(
                String(
                    self._where(),
                    ": ",
                    len(self.slot.ids) - self.pos,
                    " events past the program",
                )
            )


def _median(var values: List[Float64]) -> Float64:
    sort(values)
    var n = len(values)
    if n % 2 == 1:
        return values[n // 2]
    return (values[n // 2 - 1] + values[n // 2]) / 2.0


struct TraceSummary(Copyable, Movable):
    """What `write_layer_mtrace` found, for the run log."""

    var clock_hz: Int
    var span_us: Float64
    var events_dropped: Int

    def __init__(out self):
        self.clock_hz = 0
        self.span_us = 0.0
        self.events_dropped = 0


def _write_words(path: String, words: List[UInt64]) raises:
    with open(path, "w") as f:
        f.write_all(
            Span(
                unsafe_ptr=words.unsafe_ptr().unsafe_bitcast[UInt8](),
                length=len(words) * 8,
            )
        )


def write_layer_mtrace(
    slots: List[ThreadSlot],
    name: String,
    vtcm_bytes: Int,
    plan_path: String,
    trace_path: String,
) raises -> TraceSummary:
    """Writes the plan dump and the trace of one launch of one rank of
    the layer kernel; see `write_program_mtrace`."""
    return write_program_mtrace(
        layer_program(), slots, name, vtcm_bytes, plan_path, trace_path
    )


def write_program_mtrace(
    program: List[Stage],
    slots: List[ThreadSlot],
    name: String,
    vtcm_bytes: Int,
    plan_path: String,
    trace_path: String,
) raises -> TraceSummary:
    """Writes the plan dump and the trace of one launch of one rank.
    `slots` is `read_slots` of the launch. The trace has one group per core
    in ascending core order. Raises if a thread's events do not follow
    `program`."""
    var summary = TraceSummary()
    var num_cores = len(slots) // NUM_AGENTS

    var rates = List[Float64]()
    var u_min = slots[0].u_entry
    for s in slots:
        summary.events_dropped += s.dropped()
        u_min = min(u_min, s.u_entry)
        if s.u_end > s.u_entry:
            rates.append(
                Float64(s.t_end - s.t_entry)
                / Float64(s.u_end - s.u_entry)
                * UTIMER_HZ
            )
    var clock_hz = _median(rates^)

    var records = List[List[UInt64]]()
    var longest = 0
    var per_block = _statements_per_block(program)
    for i in range(len(slots)):
        var walker = _Walker(slots[i].copy())
        walker.run(program, _agent_block(slots[i].tid) * per_block)
        longest = max(longest, len(walker.records))
        records.append(walker.records.copy())
    var words = (
        (longest + TRACE_HDR + TRACE_WORDS_QUANTUM - 1)
        // TRACE_WORDS_QUANTUM
        * TRACE_WORDS_QUANTUM
    )

    var out = List[UInt64]()
    out.append(TRACE_MAGIC)
    out.append(TRACE_VERSION)
    out.append(UInt64(num_cores))
    out.append(UInt64(NUM_AGENTS))
    out.append(UInt64(words))
    out.append(UInt64(TRACE_HDR))
    out.append(UInt64(NUM_KARGS))
    out.append(1)
    out.append(0)
    out.append(UInt64(Int(clock_hz)))
    for g in range(num_cores):
        for a in range(NUM_AGENTS):
            var index = g * NUM_AGENTS + a
            ref s = slots[index]
            ref r = records[index]
            # The cycle the earliest core's entry would read on this core.
            var anchor = s.t_entry - Int(
                Float64(s.u_entry - u_min) / UTIMER_HZ * clock_hz
            )
            out.append(UInt64(len(r)))
            out.append(UInt64(_agent_block(a)))
            out.append(UInt64(s.t_entry))
            out.append(UInt64(s.t_entry))
            out.append(UInt64(anchor))
            out.append(UInt64(s.t_entry))
            out.append(UInt64(s.t_end))
            out.append(UInt64(g) | (UInt64(a) << 16))
            for w in r:
                out.append(w)
            for _ in range(words - TRACE_HDR - len(r)):
                out.append(0)
    _write_words(trace_path, out)

    with open(plan_path, "w") as f:
        f.write(plan_text(program, name, vtcm_bytes, words))

    var span = 0.0
    for s in slots:
        span = max(span, Float64(s.t_end - s.t_entry) / clock_hz * 1e6)
    summary.span_us = span
    summary.clock_hz = Int(clock_hz)
    return summary^
