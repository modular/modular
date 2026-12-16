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
"""The fused MoE experts kernel as a trace component, AI100.

`ffn_mega_kernel` built with `-D FFN_STAMP=True` records, per thread, one event
for every barrier, DMA wait, cross-NSP barrier and scheduler fetch, and one
marker with the trip count at every loop entry (`ffn_trace.mojo`). This module
holds the per-thread program of the kernel and, from the same program, writes

- the plan dump (`write_plan`) that the trace tools read, and
- a trace file in the binary trace format (`write_trace`), where every event becomes
  the begin and end record of the statement the program has at that point.

Compute ops (crouton, convert, zero fill, activation, HMX calls, DMA issue) are
not stamped. Each is the gap between two events and is assigned to the op the
program has there, so a trace conforms to its plan by construction and the
clocks are the measured ones.

A program is a flat list of nodes. A node is one plan statement, so its index
(plus the first statement of its building block) is the statement number the
records carry; a loop node and its `end` node enclose the loop body.
"""

from std.builtin.sort import sort

from builtin_kernels.qaic.ffn_mega_moe.ffn_trace import (
    FFN_EV_A_POST,
    FFN_EV_A_PRE,
    FFN_EV_ACT,
    FFN_EV_CPOST,
    FFN_EV_DN_END,
    FFN_EV_DN_POST,
    FFN_EV_DN_PRE,
    FFN_EV_DN_START,
    FFN_EV_DN_STRIP,
    FFN_EV_DRAIN,
    FFN_EV_ENTRY,
    FFN_EV_GU_FOLD,
    FFN_EV_GU_MM,
    FFN_EV_GU_POST,
    FFN_EV_GU_PRE,
    FFN_EV_M_A,
    FFN_EV_M_K,
    FFN_EV_M_N1,
    FFN_EV_M_NT,
    FFN_EV_M_UNIT,
    FFN_EV_MARK,
    FFN_EV_NSP,
    FFN_EV_SCHED,
    FFN_EV_W_A,
    FFN_EV_W_BD,
    FFN_EV_W_C_DN,
    FFN_EV_W_C_DRAIN,
    FFN_EV_W_C_END,
    FFN_EV_W_G,
    FFN_EV_W_PREV,
    FFN_EV_W_U,
    FFN_TRACE_HDR_WORDS,
    FFN_TRACE_MAGIC,
    FFN_TRACE_SLOT_WORDS,
    FFN_TRACE_SLOTS_PER_CORE,
)

comptime NODE_SYNC: Int = 0
comptime NODE_TIMED: Int = 1
comptime NODE_GAP: Int = 2
comptime NODE_LOOP: Int = 3
comptime NODE_UNITS: Int = 4
comptime NODE_OPTIONAL: Int = 5
comptime NODE_END: Int = 6

comptime ROLE_ANY: Int = -1
comptime ROLE_LANE: Int = 1
comptime ROLE_HMX: Int = 2

comptime NUM_AGENTS: Int = 5
comptime HMX_AGENT: Int = 4
comptime UTIMER_HZ: Float64 = 19.2e6
comptime TRACE_MAGIC: UInt64 = 0x3243525441544B4D
comptime TRACE_VERSION: UInt64 = 2
comptime TRACE_HDR: Int = 8
comptime TRACE_WORDS_QUANTUM: Int = 512
comptime NUM_KARGS: Int = 7


@fieldwise_init
struct Node(Copyable, Movable):
    """One plan statement of a building block's program.

    `ev` is the event the node consumes (`SYNC`, `TIMED`, `OPTIONAL`) or the
    marker that carries the trip count (`LOOP`). `role` limits a `GAP` op to
    one kind of thread; elsewhere it costs nothing.
    """

    var kind: Int
    var ev: Int
    var name: String
    var role: Int


def _sync(ev: Int) -> Node:
    return Node(NODE_SYNC, ev, String(""), ROLE_ANY)


def _timed(ev: Int, name: String) -> Node:
    return Node(NODE_TIMED, ev, name, ROLE_ANY)


def _gap(name: String, role: Int = ROLE_ANY) -> Node:
    return Node(NODE_GAP, -1, name, role)


def _loop(marker: Int) -> Node:
    return Node(NODE_LOOP, marker, String(""), ROLE_ANY)


def _units() -> Node:
    return Node(NODE_UNITS, FFN_EV_M_UNIT, String(""), ROLE_ANY)


def _optional(ev: Int) -> Node:
    return Node(NODE_OPTIONAL, ev, String(""), ROLE_ANY)


def _end() -> Node:
    return Node(NODE_END, -1, String(""), ROLE_ANY)


def _dma_program() -> List[Node]:
    """The DMA thread, T0."""
    var p = List[Node]()
    p.append(_gap("table_load"))
    p.append(_sync(FFN_EV_ENTRY))
    p.append(_timed(FFN_EV_SCHED, "sched_fetch"))
    p.append(_units())
    p.append(_optional(FFN_EV_W_PREV))
    p.append(_timed(FFN_EV_W_PREV, "wait_prev_store"))
    p.append(_end())
    p.append(_gap("issue_a"))
    p.append(_loop(FFN_EV_M_A))
    p.append(_optional(FFN_EV_W_A))
    p.append(_timed(FFN_EV_W_A, "wait_a"))
    p.append(_end())
    p.append(_sync(FFN_EV_A_PRE))
    p.append(_sync(FFN_EV_A_POST))
    p.append(_gap("issue_after_a"))
    p.append(_end())
    p.append(_loop(FFN_EV_M_N1))
    p.append(_loop(FFN_EV_M_K))
    p.append(_optional(FFN_EV_W_G))
    p.append(_timed(FFN_EV_W_G, "wait_gate"))
    p.append(_end())
    p.append(_optional(FFN_EV_W_U))
    p.append(_timed(FFN_EV_W_U, "wait_up"))
    p.append(_end())
    p.append(_sync(FFN_EV_GU_PRE))
    p.append(_sync(FFN_EV_GU_POST))
    p.append(_gap("issue_gate_up"))
    p.append(_sync(FFN_EV_GU_MM))
    p.append(_optional(FFN_EV_GU_FOLD))
    p.append(_sync(FFN_EV_GU_FOLD))
    p.append(_end())
    p.append(_end())
    p.append(_sync(FFN_EV_ACT))
    p.append(_end())
    p.append(_gap("issue_down"))
    p.append(_sync(FFN_EV_DN_START))
    p.append(_loop(FFN_EV_M_NT))
    p.append(_timed(FFN_EV_W_BD, "wait_down"))
    p.append(_optional(FFN_EV_W_C_DN))
    p.append(_timed(FFN_EV_W_C_DN, "wait_store"))
    p.append(_end())
    p.append(_sync(FFN_EV_DN_PRE))
    p.append(_sync(FFN_EV_DN_POST))
    p.append(_gap("issue_down_next"))
    p.append(_end())
    p.append(_optional(FFN_EV_W_C_END))
    p.append(_timed(FFN_EV_W_C_END, "wait_store_end"))
    p.append(_end())
    p.append(_sync(FFN_EV_DN_END))
    p.append(_gap("tail_final"))
    p.append(_timed(FFN_EV_SCHED, "sched_fetch"))
    p.append(_end())
    p.append(_optional(FFN_EV_W_C_DRAIN))
    p.append(_timed(FFN_EV_W_C_DRAIN, "wait_store_drain"))
    p.append(_end())
    p.append(_sync(FFN_EV_DRAIN))
    p.append(_timed(FFN_EV_NSP, "nsp_barrier"))
    p.append(_sync(FFN_EV_CPOST))
    p.append(_gap("combine"))
    return p^


def _lane_program() -> List[Node]:
    """The HVX lanes, T1..T4. T4 is also the HMX thread: its HMX calls are the
    `hmx` ops, which cost nothing on T1..T3, and `store_tail`, the lanes' store
    of the previous down tile, costs nothing on T4."""
    var p = List[Node]()
    p.append(_gap("hmx_init", ROLE_HMX))
    p.append(_sync(FFN_EV_ENTRY))
    p.append(_timed(FFN_EV_SCHED, "sched_fetch"))
    p.append(_units())
    p.append(_loop(FFN_EV_M_A))
    p.append(_sync(FFN_EV_A_PRE))
    p.append(_gap("crouton_a"))
    p.append(_sync(FFN_EV_A_POST))
    p.append(_end())
    p.append(_loop(FFN_EV_M_N1))
    p.append(_loop(FFN_EV_M_K))
    p.append(_gap("zero_fill_gate_up"))
    p.append(_sync(FFN_EV_GU_PRE))
    p.append(_gap("convert_gate_up"))
    p.append(_sync(FFN_EV_GU_POST))
    p.append(_gap("hmx_gate_up", ROLE_HMX))
    p.append(_sync(FFN_EV_GU_MM))
    p.append(_optional(FFN_EV_GU_FOLD))
    p.append(_gap("fold"))
    p.append(_sync(FFN_EV_GU_FOLD))
    p.append(_end())
    p.append(_end())
    p.append(_gap("activation"))
    p.append(_sync(FFN_EV_ACT))
    p.append(_end())
    p.append(_sync(FFN_EV_DN_START))
    p.append(_loop(FFN_EV_M_NT))
    p.append(_gap("zero_fill_down_pad"))
    p.append(_sync(FFN_EV_DN_PRE))
    p.append(_gap("convert_down"))
    p.append(_sync(FFN_EV_DN_POST))
    p.append(_gap("store_tail", ROLE_LANE))
    p.append(_gap("hmx_down", ROLE_HMX))
    p.append(_sync(FFN_EV_DN_STRIP))
    p.append(_end())
    p.append(_sync(FFN_EV_DN_END))
    p.append(_gap("tail_final"))
    p.append(_timed(FFN_EV_SCHED, "sched_fetch"))
    p.append(_end())
    p.append(_sync(FFN_EV_DRAIN))
    p.append(_sync(FFN_EV_CPOST))
    p.append(_gap("combine"))
    return p^


def _flow_name(ev: Int) raises -> String:
    """The barrier a sync event belongs to."""
    if ev == FFN_EV_ENTRY:
        return "entry"
    if ev == FFN_EV_A_PRE:
        return "a_pre"
    if ev == FFN_EV_A_POST:
        return "a_post"
    if ev == FFN_EV_GU_PRE:
        return "gu_pre"
    if ev == FFN_EV_GU_POST:
        return "gu_post"
    if ev == FFN_EV_GU_MM:
        return "gu_mm"
    if ev == FFN_EV_GU_FOLD:
        return "gu_fold"
    if ev == FFN_EV_ACT:
        return "act"
    if ev == FFN_EV_DN_START:
        return "dn_start"
    if ev == FFN_EV_DN_PRE:
        return "dn_pre"
    if ev == FFN_EV_DN_POST:
        return "dn_post"
    if ev == FFN_EV_DN_STRIP:
        return "dn_strip"
    if ev == FFN_EV_DN_END:
        return "dn_end"
    if ev == FFN_EV_DRAIN:
        return "drain"
    if ev == FFN_EV_CPOST:
        return "combine_barrier"
    raise Error(String("no barrier for event ", ev))


struct Program(Movable):
    """Both building blocks' programs as one statement list.

    Block 0 (`dma`) is the DMA thread, block 1 (`hvx`) the four HVX threads.
    `link` maps a loop node to its `end` node and back.
    """

    var nodes: List[Node]
    var link: List[Int]
    var block_first: List[Int]
    var block_last: List[Int]

    def __init__(out self) raises:
        self.nodes = List[Node]()
        self.link = List[Int]()
        self.block_first = List[Int]()
        self.block_last = List[Int]()
        self._append_block(_dma_program())
        self._append_block(_lane_program())

    def _append_block(mut self, var block: List[Node]) raises:
        var open_loops = List[Int]()
        self.block_first.append(len(self.nodes))
        for node in block:
            var index = len(self.nodes)
            self.nodes.append(node.copy())
            self.link.append(-1)
            if (
                node.kind == NODE_LOOP
                or node.kind == NODE_UNITS
                or node.kind == NODE_OPTIONAL
            ):
                open_loops.append(index)
            elif node.kind == NODE_END:
                if len(open_loops) == 0:
                    raise Error("program: end without a loop")
                var opened = open_loops.pop()
                self.link[opened] = index
                self.link[index] = opened
        if len(open_loops) != 0:
            raise Error("program: loop without an end")
        self.block_last.append(len(self.nodes))


def _agent_block(agent: Int) -> Int:
    """The DMA thread is block 0; T1..T4 are block 1."""
    return 0 if agent == 0 else 1


def _agent_role(agent: Int) -> Int:
    if agent == HMX_AGENT:
        return ROLE_HMX
    return ROLE_LANE


# -------------------------------------------------------------- plan dump


@fieldwise_init
struct PlanBuffer(Copyable, Movable):
    """A VTCM region of the kernel's arena, as the plan lists it."""

    var name: String
    var bytes: Int
    var slots: Int
    var offset: Int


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

comptime _KARGS_JSON: StaticString = (
    '["units", "a_blocks", "n1_passes", "k_tiles", "n2_tiles", "tokens",'
    ' "rows"]'
)


def _index_of(names: List[String], name: String) -> Int:
    for i in range(len(names)):
        if names[i] == name:
            return i
    return -1


def _stmt_row(
    kind: String,
    block: Int,
    dataflow: Int,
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
        ',"dataflow":',
        dataflow,
        ',"side":null,"op":',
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


def plan_text(
    program: Program,
    name: String,
    buffers: List[PlanBuffer],
    vtcm_bytes: Int,
    trace_words: Int,
) raises -> String:
    """The plan dump (format 6) of the program, as the trace tools read it."""
    var flows = List[String]()
    var flow_threads = List[Int]()
    var ops = List[String]()
    var stmts = List[String]()
    var nloops = 0
    for block in range(len(program.block_first)):
        for i in range(program.block_first[block], program.block_last[block]):
            var node = program.nodes[i].copy()
            if node.kind == NODE_SYNC:
                var flow = _flow_name(node.ev)
                var f = _index_of(flows, flow)
                if f < 0:
                    flows.append(flow)
                    flow_threads.append(
                        4 if node.ev == FFN_EV_DN_STRIP else NUM_AGENTS
                    )
                    f = len(flows) - 1
                stmts.append(
                    _stmt_row("sync", block, f, -1, String(""), -1, -1, -1)
                )
            elif node.kind == NODE_TIMED or node.kind == NODE_GAP:
                var op = _index_of(ops, node.name)
                if op < 0:
                    ops.append(node.name)
                    op = len(ops) - 1
                stmts.append(
                    _stmt_row("op", block, -1, op, node.name, -1, -1, -1)
                )
            elif node.kind == NODE_END:
                stmts.append(
                    _stmt_row(
                        "end",
                        block,
                        -1,
                        -1,
                        String(""),
                        -1,
                        -1,
                        program.link[i],
                    )
                )
            else:
                # A loop's trip comes from kernel arg 0 (val 0); an optional
                # statement is a loop of trip one (val 1).
                var val = 1 if node.kind == NODE_OPTIONAL else 0
                stmts.append(
                    _stmt_row(
                        "loop",
                        block,
                        -1,
                        -1,
                        String(""),
                        val,
                        nloops,
                        program.link[i],
                    )
                )
                nloops += 1

    var out = String('{"version":6,"name":"', name, '"')
    out += String(',\n"target":', _TARGET_JSON)
    out += String(
        ',\n"vtcm_bytes":',
        vtcm_bytes,
        ',"sync_lines":',
        len(flows),
        ',\n"trace":',
        _TRACE_JSON_HEAD,
        trace_words,
        _TRACE_JSON_TAIL,
    )
    out += String(
        ',\n"nloops":',
        nloops,
        ',"kargs":',
        _KARGS_JSON,
        ',"gtensors":["x","weights"]',
    )
    out += String(',\n"building_blocks":[\n')
    out += String(
        ' {"name":"dma","kind":"vec","lo":0,"units":1,"first":',
        program.block_first[0],
        ',"last":',
        program.block_last[0],
        "},\n",
    )
    out += String(
        ' {"name":"hvx","kind":"vec","lo":1,"units":4,"first":',
        program.block_first[1],
        ',"last":',
        program.block_last[1],
        "}]",
    )
    out += String(',\n"bufs":[\n')
    for i in range(len(buffers)):
        var b = buffers[i].copy()
        out += String(
            ' {"name":"',
            b.name,
            '","bytes":',
            max(b.bytes, 1),
            ',"slots":',
            b.slots,
            ',"align":2048,"offset":',
            b.offset,
            ',"space":"vtcm"}',
            ",\n" if i + 1 < len(buffers) else "]",
        )
    out += String(',\n"dataflows":[\n')
    for i in range(len(flows)):
        var parties = "[1]" if flow_threads[i] == 4 else "[0,1]"
        out += String(
            ' {"name":"',
            flows[i],
            '","sync":"rendezvous","depth":1,"prod":-1,"cons":-1,"parties":',
            parties,
            ',"line":',
            i,
            ',"threads":',
            flow_threads[i],
            "}",
            ",\n" if i + 1 < len(flows) else "]",
        )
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


struct ThreadSlot(Copyable, Movable):
    """One thread's event slot as the kernel wrote it."""

    var core: Int
    var tid: Int
    var count: Int
    var t_entry: Int
    var t_end: Int
    var units: Int
    var rows: Int
    var utimer: Int
    var events: List[UInt64]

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
        self.units = Int(words.unsafe_offset(5)[])
        self.rows = Int(words.unsafe_offset(6)[])
        self.utimer = Int(words.unsafe_offset(7)[])
        if words.unsafe_offset(4)[] != FFN_TRACE_MAGIC:
            raise Error(String("core ", core, " thread ", tid, ": no stamp"))
        if words.unsafe_offset(3)[] != UInt64(core) | (UInt64(tid) << 16):
            raise Error(String("core ", core, " thread ", tid, ": wrong tag"))
        var kept = min(self.count, FFN_TRACE_SLOT_WORDS - FFN_TRACE_HDR_WORDS)
        self.events = List[UInt64]()
        for i in range(kept):
            self.events.append(words.unsafe_offset(FFN_TRACE_HDR_WORDS + i)[])

    def dropped(self) -> Int:
        return self.count - len(self.events)


@always_inline
def _event_id(word: UInt64) -> Int:
    return Int(word >> 56)


@always_inline
def _event_duration(word: UInt64) -> Int:
    return Int((word >> 32) & 0xFFFFFF)


@always_inline
def _event_clock(word: UInt64) -> Int:
    return Int(word & 0xFFFFFFFF)


struct _Walker(Movable):
    """Walks a thread's program against its events and writes the records."""

    var events: List[UInt64]
    var pos: Int
    var cur: Int
    var core: Int
    var tid: Int
    var t_end: Int
    var records: List[UInt64]

    def __init__(out self, slot: ThreadSlot):
        self.events = slot.events.copy()
        self.pos = 0
        self.cur = slot.t_entry
        self.core = slot.core
        self.tid = slot.tid
        self.t_end = slot.t_end
        self.records = List[UInt64]()

    def _where(self) -> String:
        return String("core ", self.core, " thread ", self.tid)

    def _put(mut self, kind: Int, stmt: Int, point: Int, it: Int, lo: Int):
        var hi = (
            (UInt64(kind) << 30)
            | (UInt64(stmt) << 18)
            | (UInt64(point) << 16)
            | UInt64(it & 0xFFFF)
        )
        self.records.append((hi << 32) | UInt64(lo & 0xFFFFFFFF))

    def _next_timed(self) -> Int:
        var j = self.pos
        while j < len(self.events) and _event_id(self.events[j]) >= FFN_EV_MARK:
            j += 1
        return j

    def _widen(self, lo: Int) -> Int:
        return self.cur + ((lo - self.cur) & 0xFFFFFFFF)

    def _stamp(mut self, stmt: Int, begin: Int, end: Int, it: Int):
        self._put(0, stmt, 0, it, begin)
        self._put(0, stmt, 1, it, end)
        self.cur = end

    def _take_timed(mut self, ev: Int, stmt: Int, it: Int) raises:
        var j = self._next_timed()
        if j >= len(self.events) or _event_id(self.events[j]) != ev:
            raise Error(
                String(
                    self._where(),
                    ": want event ",
                    ev,
                    ", got ",
                    _event_id(self.events[j]) if j < len(self.events) else -1,
                    " at event ",
                    j,
                )
            )
        self.pos = j + 1
        var begin = self._widen(_event_clock(self.events[j]))
        self._stamp(stmt, begin, begin + _event_duration(self.events[j]), it)

    def _take_marker(mut self, marker: Int) raises -> Int:
        var j = self.pos
        if j >= len(self.events) or _event_id(self.events[j]) != marker:
            raise Error(
                String(
                    self._where(),
                    ": want marker ",
                    marker,
                    " at event ",
                    j,
                )
            )
        self.pos = j + 1
        return _event_duration(self.events[j])

    def _count_markers(self, marker: Int) -> Int:
        var n = 0
        for w in self.events:
            if _event_id(w) == marker:
                n += 1
        return n

    def run(mut self, program: Program, first: Int, last: Int, it: Int) raises:
        var i = first
        while i < last:
            var node = program.nodes[i].copy()
            if node.kind == NODE_SYNC or node.kind == NODE_TIMED:
                self._take_timed(node.ev, i, it)
                i += 1
            elif node.kind == NODE_GAP:
                if node.role != ROLE_ANY and node.role != _agent_role(self.tid):
                    self._stamp(i, self.cur, self.cur, it)
                else:
                    var j = self._next_timed()
                    var end = (
                        self._widen(_event_clock(self.events[j])) if j
                        < len(self.events) else self.t_end
                    )
                    if end < self.cur:
                        raise Error(
                            String(
                                self._where(),
                                ": op ",
                                node.name,
                                " runs backwards",
                            )
                        )
                    self._stamp(i, self.cur, end, it)
                i += 1
            else:
                var end_node = program.link[i]
                var trips: Int
                if node.kind == NODE_LOOP:
                    trips = self._take_marker(node.ev)
                elif node.kind == NODE_UNITS:
                    trips = self._count_markers(FFN_EV_M_UNIT)
                else:
                    var j = self._next_timed()
                    var taken = (
                        j < len(self.events)
                        and _event_id(self.events[j]) == node.ev
                    )
                    trips = 1 if taken else 0
                self._put(1, i, 0, 0, trips)
                for t in range(trips):
                    if node.kind == NODE_UNITS:
                        _ = self._take_marker(FFN_EV_M_UNIT)
                    self.run(program, i + 1, end_node, t)
                i = end_node + 1

    def finish(self) raises:
        if self._next_timed() != len(self.events) or self.pos != len(
            self.events
        ):
            raise Error(
                String(
                    self._where(),
                    ": ",
                    len(self.events) - self.pos,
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
    """What `write_trace` found, for the run log."""

    var clock_hz: Int
    var critical_core: Int
    var span_us: Float64
    var events_dropped: Int
    var records_longest: Int

    def __init__(out self):
        self.clock_hz = 0
        self.critical_core = -1
        self.span_us = 0.0
        self.events_dropped = 0
        self.records_longest = 0


def read_slots(
    tail: Pointer[UInt64, MutUnsafeAnyOrigin], num_cores: Int
) raises -> List[ThreadSlot]:
    """Every stamped thread (T0..T4) of every core, core-major.

    `tail` is the scratch region the kernel wrote the slots to: per core,
    `FFN_TRACE_SLOTS_PER_CORE` slots of `FFN_TRACE_SLOT_WORDS` words.
    """
    var slots = List[ThreadSlot]()
    for core in range(num_cores):
        for tid in range(NUM_AGENTS):
            var base = (
                core * FFN_TRACE_SLOTS_PER_CORE + tid
            ) * FFN_TRACE_SLOT_WORDS
            slots.append(ThreadSlot(tail.unsafe_offset(base), core, tid))
    return slots^


def _write_words(path: String, words: List[UInt64]) raises:
    with open(path, "w") as f:
        f.write_all(
            Span(
                unsafe_ptr=words.unsafe_ptr().unsafe_bitcast[UInt8](),
                length=len(words) * 8,
            )
        )


def write_moe_mtrace(
    program: Program,
    slots: List[ThreadSlot],
    num_tokens: Int,
    name: String,
    buffers: List[PlanBuffer],
    vtcm_bytes: Int,
    plan_path: String,
    trace_path: String,
) raises -> TraceSummary:
    """Writes the plan dump and the trace of one launch.

    `slots` is `read_slots` of the launch. The trace has one group per core
    in ascending core order. Raises if a thread's events do not follow the
    program, so a file that is written always conforms to its plan.
    """
    var summary = TraceSummary()
    var num_cores = len(slots) // NUM_AGENTS

    var records = List[List[UInt64]]()
    var longest = 0
    for s in slots:
        var walker = _Walker(s)
        walker.run(
            program,
            program.block_first[_agent_block(s.tid)],
            program.block_last[_agent_block(s.tid)],
            0,
        )
        walker.finish()
        longest = max(longest, len(walker.records))
        summary.events_dropped += s.dropped()
        records.append(walker.records.copy())
    summary.records_longest = longest
    var words = (
        (longest + TRACE_HDR + TRACE_WORDS_QUANTUM - 1)
        // TRACE_WORDS_QUANTUM
        * TRACE_WORDS_QUANTUM
    )

    # PCYCLE over UTIMER across the kernel: the clock rate under load.
    var rates = List[Float64]()
    for s in slots:
        if s.utimer != 0:
            rates.append(
                Float64(s.t_end - s.t_entry) / Float64(s.utimer) * UTIMER_HZ
            )
    var clock_hz = _median(rates^)

    # The critical core arrives last at the cross-core barrier, so it waits
    # the least there.
    var critical = -1
    var least = Int.max
    for s in slots:
        if s.tid != 0:
            continue
        for w in s.events:
            if _event_id(w) == FFN_EV_NSP and _event_duration(w) < least:
                least = _event_duration(w)
                critical = s.core
    if critical < 0:
        raise Error("no core waited at the cross-core barrier")

    var first_marker = List[Int]()
    var markers = List[Int]()
    markers.append(FFN_EV_M_A)
    markers.append(FFN_EV_M_N1)
    markers.append(FFN_EV_M_K)
    markers.append(FFN_EV_M_NT)
    for _ in range(len(markers)):
        first_marker.append(0)
    var total_rows = 0
    var critical_units = 0
    for s in slots:
        if s.tid == 0:
            total_rows += s.rows
            if s.core == critical:
                critical_units = s.units
        if s.tid == 1 and s.core == critical:
            for m in range(len(markers)):
                for w in s.events:
                    if _event_id(w) == markers[m]:
                        first_marker[m] = _event_duration(w)
                        break

    var kargs = List[UInt64]()
    kargs.append(UInt64(critical_units))
    for m in range(len(markers)):
        kargs.append(UInt64(first_marker[m]))
    kargs.append(UInt64(num_tokens))
    kargs.append(UInt64(total_rows))

    var out = List[UInt64]()
    out.append(TRACE_MAGIC)
    out.append(TRACE_VERSION)
    out.append(UInt64(num_cores))
    out.append(UInt64(NUM_AGENTS))
    out.append(UInt64(words))
    out.append(UInt64(TRACE_HDR))
    out.append(UInt64(NUM_KARGS))
    for k in kargs:
        out.append(k)
    out.append(0)
    out.append(UInt64(Int(clock_hz)))
    for g in range(num_cores):
        for a in range(NUM_AGENTS):
            var index = g * NUM_AGENTS + a
            ref s = slots[index]
            ref r = records[index]
            out.append(UInt64(len(r)))
            out.append(UInt64(_agent_block(a)))
            for _ in range(4):
                out.append(UInt64(s.t_entry))
            out.append(UInt64(s.t_end))
            out.append(UInt64(g) | (UInt64(a) << 16))
            for w in r:
                out.append(w)
            for _ in range(words - TRACE_HDR - len(r)):
                out.append(0)
    _write_words(trace_path, out)

    with open(plan_path, "w") as f:
        f.write(plan_text(program, name, buffers, vtcm_bytes, words))

    for s in slots:
        if s.core == critical and s.tid == 0:
            summary.span_us = Float64(s.t_end - s.t_entry) / clock_hz * 1e6
    summary.clock_hz = Int(clock_hz)
    summary.critical_core = critical
    return summary^
