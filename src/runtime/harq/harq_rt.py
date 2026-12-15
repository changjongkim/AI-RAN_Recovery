#!/usr/bin/env python3
"""Closed-loop HARQ runtime (E1, docs/plan_unify_2026-12.md): L1, recoveries, retransmission grants and link adaptation of
many cells in one real-time run on shared GPUs.

Processes (one clock, one shared state file): a cell process per cell (L1 of the cell, HARQ of its two users, Recovery Gate,
link adaptation), a recovery process per GPU (the large NRx), and one controller (Recovery Scheduler).  Built on the
receivers of the slot runtime (airan_cloudlab/scripts_for_node/backstop_slot: slot_radio, cell_ring; read only).

Model of one run
  Every cell receives one uplink slot per 2.5 ms (DDDSU).  Each of its two users sends one TB per uplink slot (full
  buffer): a retransmission when a grant for one was sent early enough for the slot, otherwise a new TB.  Times count from
  the arrival of the samples of a slot (its end).  A grant sent at time g allows the uplink slots that start at or after
  g + L (grant lead), and a slot starts 0.5 ms before its samples arrive.  The user takes its granted retransmissions in the
  order of the grants, one per slot.
  Measured: the time of every L1 result and of every recovery, on the GPUs, for received slots of the traces.
  Looked up: whether each TB decodes.  src/decode_hist.py decoded the same slots with the same receivers for every
  transmission and for every history of rejected recoveries; the real decode of a first transmission is compared with the
  table in every run (agree_*).
Schemes
  conventional  the L1 only; the grant of a failed TB leaves at the L1 result
  ai_for_ran    the real-time NRx is the L1 of every TB; the grant leaves at its result
  reverb        the L1, then recovery by the large NRx.  gate "full": every failed TB waits; "select": at the first
                transmission a TB waits only with at most K failed code blocks, at a retransmission every TB waits.
                A waiting TB gets its grant when its recovery fails, when the controller rejects it, or at the recovery
                deadline, whichever comes first.  A TB that does not wait gets the grant at the L1 result.
usage: harq_rt.py launch --config C.json --output OUT.json         (inside the slot container, under MPS; run.sh)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

MS = 1_000_000
HEADER, CW, LW = 512, 16, 8
H_EPOCH, H_ABORT, H_READY = 0, 1, 64
# per (cell, period)
L1_STATUS, L1_START, L1_DONE, REC_STATUS, REC_START, REC_DONE, REC_LANE, WAIT, LEVEL, RINGPOS, REC_MASK, VALUE, RECEIVER = range(13)
L1_OK, L1_FAIL = 1, 2
NONE, RUN, DONE, REJECTED = 0, 1, 2, 3
SEQ, LCELL, LPERIOD, LDONE, NSTART, NEND, NSEQ, NDONE = range(8)     # N*: the NRx inference of the assignment (times, sequence numbers)

now = time.monotonic_ns


class State:
    def __init__(self, path, cells, periods, lanes, create=False):
        words = HEADER + cells * periods * CW + lanes * LW
        if create:
            with open(path, "wb") as f:
                f.truncate(words * 8)
        m = np.memmap(path, dtype=np.int64, mode="r+", shape=(words,))
        self.header = m[:HEADER]
        self.cells = m[HEADER:HEADER + cells * periods * CW].reshape(cells, periods, CW)
        self.lanes = m[HEADER + cells * periods * CW:].reshape(lanes, LW)

    def ready(self, slot):
        self.header[H_READY + slot] = 1

    def epoch(self):
        while True:
            e = int(self.header[H_EPOCH])
            if e:
                return e
            if self.header[H_ABORT]:
                raise RuntimeError("aborted")
            time.sleep(0.0005)


# ---------------------------------------------------------------------------------------------------- decode tables
class Tables:
    """Decode outcomes of decode_hist.py for every MCS: arrays [slot of the trace, user]."""

    def __init__(self, cfg):
        self.t = []
        point = None
        for files in cfg["tables"]:                      # one list of files per MCS level, the same order of slots
            parts = [np.load(f) for f in files]
            names = [k for k in parts[0].files if k.startswith(("conv_", "sep_", "small_", "cbfail", "use_", f"rec_{cfg['engine_name']}_"))]
            d = {k: np.concatenate([p[k] for p in parts]) for k in names}
            p = np.concatenate([p["point"] for p in parts])
            assert point is None or np.array_equal(point, p), "the MCS levels must list the same slots"
            point = p
            self.t.append(d)
        self.total = 1 + max(int(k[5:]) for k in self.t[0] if k.startswith("sep_c"))
        self.point = point
        rows = np.arange(len(point))
        if cfg.get("rows"):                              # the slots of the evaluation, or the ones kept for profiling
            rows = rows[cfg["rows"][0]:cfg["rows"][1]]
        if cfg.get("point") is not None:
            rows = rows[np.isclose(point[rows], cfg["point"])]
        self.rows = rows
        e = cfg["engine_name"]
        self.l1 = [[d["conv_t0"]] + [d[f"sep_c{t}"] for t in range(1, self.total)] for d in self.t]
        self.ai = [[d[f"small_c{t}"] for t in range(self.total)] for d in self.t]
        self.rec = [[[d[f"rec_{e}_t{t}_h{h}"] for h in range(1 << t)] for t in range(self.total)] for d in self.t]
        self.cb = [[d["cbfail_t0"]] + [d[f"cbfail_c{t}"] for t in range(1, self.total)] for d in self.t]
        self.blocks = [int(d["cbfail_t0"].max()) for d in self.t]        # code blocks of a TB of this MCS
        # Receiver Selector: slots whose noise estimate of the L1 selects the NRx trained with interference (src/analysis/e6_select.py)
        self.use = [d[cfg["use_key"]] if cfg.get("use_key") else None for d in self.t]


class TB:
    __slots__ = ("row", "user", "mcs", "t", "q", "wait", "cb", "first", "grant", "delivered", "n_rec", "learned", "waited0",
                 "l1fail0", "open", "tgrant", "sdelay", "ndelay")

    def __init__(self, row, user, mcs, period):
        self.row, self.user, self.mcs, self.t = row, user, mcs, 0
        self.q = [period]                # period of each transmission
        self.first = period
        self.wait = False
        self.cb = 0
        self.grant = None                # time of the grant of the next transmission
        self.delivered = None
        self.n_rec = 0                   # recoveries that ran
        self.learned = False             # link adaptation has used the outcome of the first transmission
        self.waited0 = False
        self.l1fail0 = False
        self.open: list[int] = []        # transmissions whose recovery has no outcome yet
        self.tgrant = 0                  # grants that the timer sent at the recovery deadline
        self.sdelay = self.ndelay = 0    # uplink periods that granted retransmissions waited behind another TB of the user, and how often


def cell_main(a, cfg):
    import cupy as cp
    from cell_ring import CellRing
    from slot_radio import conv_path, nrx_path, result_masks

    c = a.cell
    gpu = cfg["cell_gpu"][c]
    cp.cuda.Device(gpu).use()
    P, period = cfg["periods"], int(cfg["period_ms"] * MS)
    st = State(a.state, cfg["cells"], P, cfg["lanes"])
    stream = cp.cuda.Stream(non_blocking=True)
    scheme, names, R = cfg["scheme"], cfg["profiles"], cfg["ring"]
    total_t = len(cfg["datasets"])
    rings = [CellRing(Path(cfg["datasets"][t]), n, R, 0) for t in range(total_t) for n in names]     # t-major
    M = len(names)
    top = rings[M - 1]
    if scheme == "ai_for_ran":
        path = nrx_path({"engine": cfg["small_engine"], "nrx_ldpc_iterations": 20}, top.profile, top.tb_bytes, stream)
    else:
        path = conv_path(top.profile, top.tb_bytes, stream, 20)
    for r in rings[:M - 1]:
        path.add_level(r.profile, r.tb_bytes)
    if scheme == "reverb":
        f = Path(a.work) / f"cell{c}.ipc"
        f.with_suffix(".tmp").write_text(json.dumps([r.ipc_record() for r in rings]))
        f.with_suffix(".tmp").replace(f)
    for i in range(30):
        path.run(top.views[i % R], top.slots[i % R])
    for m in range(M - 1):
        path.use(names[m])
        for i in range(6):
            path.run(rings[m].views[i % R], rings[m].slots[i % R])
    if M > 1:
        path.use(names[-1])

    entry = None
    if cfg.get("combine"):                                  # the L1 writes the LLRs of a failed transmission to the recovery buffer
        size = int(cfg.get("users", 2)) * 10 * 26112 * 2
        entry = [cp.cuda.runtime.malloc(size), cp.cuda.runtime.malloc(size), size]
    tab = Tables(cfg)
    l1_tab = tab.ai if scheme == "ai_for_ran" else tab.l1
    total = tab.total
    assert total == total_t
    rng = np.random.default_rng([cfg["seed"], c])
    order = np.concatenate([rng.permutation(tab.rows) for _ in range(P // len(tab.rows) + 1)])[:P]
    # partial load: in an idle uplink period the users of the cell send no new TB; granted retransmissions are still sent, and a
    # slot without any TB has no L1 run and no recovery.  bursty: busy and idle runs, a mean busy run of cfg["activity"]["run"] periods
    active = np.ones(P, bool)
    act = cfg.get("activity")
    if act:
        q, arng = float(act["p"]), np.random.default_rng([cfg["seed"], c, 77])
        if act.get("mode", "bursty") == "bursty":
            busy_run = float(act.get("run", 8)); idle_run = busy_run * (1 - q) / q
            state = bool(arng.random() < q)
            for i in range(P):
                active[i] = state
                state = bool(arng.random() >= 1 / busy_run) if state else bool(arng.random() < 1 / idle_run)
        else:
            active = arng.random(P) < q
    # mixed slots: when one user of the cell retransmits and the other sends a new TB, the new TB shares the channel of the slot
    # and fails more often than a TB of an independent trace (results/e2_partner.json: 21.9/21.8/19.0% at the first, second
    # and third retransmission of the other user, against 13% for first transmissions).  With cfg["partner_new"], the new TB takes
    # a row whose first transmission fails with the measured share for the transmission of the other user; its later
    # transmissions follow the trace of that row.
    pn = cfg.get("partner_new")
    if pn:
        prng = np.random.default_rng([cfg["seed"], c, 91])
        pools = [[(tab.rows[~l1_tab[m][0][tab.rows, u]], tab.rows[l1_tab[m][0][tab.rows, u]]) for u in (0, 1)] for m in range(len(l1_tab))]
    L = int(cfg["lead_ms"] * MS) + int(0.5 * MS)            # a grant at g allows the slots whose samples arrive at >= g + L + 0.5 ms
    D = int(cfg["deadline_ms"] * MS)
    full, K, parallel = cfg.get("gate", "full") == "full", int(cfg.get("k", 5)), bool(cfg.get("parallel", 1))
    # expected number of TBs that the recovery of a slot decodes, from its L1 result: value[0: first transmission, 1: every
    # earlier recovery ran, 2: one was rejected][every code block failed][0: the other TB of the pair passed, 1: it failed
    # too, 2: the slot holds TBs of two pairs] (src/analysis/e1_value.py)
    value = cfg.get("value")
    ev = np.zeros(4, np.int64)       # in the measured part: TBs the L1 failed (every transmission), recovered by the deadline, not run, late or failed
    # review of Reverb (10), corner cases: [0] requests not sent because an earlier recovery delivered the TB before them (S2 fix of
    # 2026-12-14; before the fix these requests were sent), [1] recoveries whose outcome used an earlier recovery of the TB that ended after the current one started,
    # [2] ... that ended after the current one ended, [3] recoveries of a TB with an earlier recovery still open at its start
    cx = np.zeros(4, np.int64)
    la = cfg.get("la")
    if la:
        down, target = float(la["down"]), float(la["target"])
        up = down * target / (1 - target)
        ptr = [float(la["start"])] * 2
    open_tbs: list[TB] = []          # every TB with an open outcome or an unused grant
    log, slots = [], []
    agree = [0, 0]
    gc.collect(); gc.disable()
    st.ready(a.slot)
    epoch = st.epoch()
    cells = st.cells[c]

    strict = bool(cfg.get("strict_history"))     # review of Reverb (10): an earlier recovery counts only if it ended before this one started

    def recovered(tb, t):
        """Result of the recovery of transmission t, with the LLRs of the NRx of every earlier recovery that ran."""
        h = 0
        start_t = int(cells[tb.q[t]][REC_START])
        for j in range(t):
            r = cells[tb.q[j]]
            if int(r[REC_STATUS]) == DONE and (not strict or int(r[REC_DONE]) <= start_t):
                h |= 1 << j
        return bool(tab.rec[tb.mcs][t][h][tb.row, tb.user])

    def resolve(tb, at):
        """Update grant and delivery of a TB from the recoveries that ended or were rejected, and from the recovery deadline."""
        for t in list(tb.open):
            r = cells[tb.q[t]]
            rel = epoch + tb.q[t] * period
            s = int(r[REC_STATUS])
            last = t == tb.t
            if s in (DONE, REJECTED) and cfg["warmup"] <= tb.q[t] < P - 24:
                ev[0] += 1
                ev[2 if s == REJECTED else 1 if recovered(tb, t) and int(r[REC_DONE]) <= rel + D else 3] += 1
            if s == DONE:
                f, good = int(r[REC_DONE]), recovered(tb, t)
                for j in range(t):
                    rj = cells[tb.q[j]]
                    if int(rj[REC_STATUS]) == DONE and int(rj[REC_DONE]) > int(r[REC_START]):
                        cx[1] += 1
                        cx[2] += int(int(rj[REC_DONE]) > f)
                        break
                tb.n_rec += 1
                tb.open.remove(t)
                if good and (tb.delivered is None or f < tb.delivered):
                    tb.delivered = f
                if last and tb.grant is None and (not good or f > rel + D):
                    g = min(f, rel + D)
                    if tb.delivered is not None and tb.delivered <= g and not good:
                        cx[0] += 1                   # review (10), S2: an earlier recovery delivered the TB before this request
                    else:
                        tb.grant = g
                        tb.tgrant += int(f > rel + D)
            elif s == REJECTED:
                tb.open.remove(t)
                if last and tb.grant is None:
                    if tb.delivered is not None and tb.delivered <= int(r[REC_DONE]):
                        cx[0] += 1
                    else:
                        tb.grant = int(r[REC_DONE])
            elif last and tb.grant is None and at >= rel + D:
                if tb.delivered is not None and tb.delivered <= rel + D:
                    cx[0] += 1
                else:
                    tb.grant = rel + D
                    tb.tgrant += 1

    def close(tb, lost):
        base = epoch + tb.first * period
        log.append((tb.first, tb.user, tb.row, tb.mcs, tb.t + 1, -1.0 if tb.delivered is None else (tb.delivered - base) / MS,
                    int(lost), int(tb.l1fail0), tb.cb, int(tb.waited0), tb.n_rec, tb.tgrant, tb.sdelay, tb.ndelay))

    for p in range(P):
        rel = epoch + p * period
        # ---- content of slot p: grants sent by rel - L - 0.5 ms
        at = now()
        cut = rel - L
        still = []
        for tb in open_tbs:
            if tb.open:
                resolve(tb, at)
            if la and not tb.learned:
                ok_at = tb.delivered if (tb.delivered is not None and tb.grant is None) else None
                if ok_at is not None and ok_at <= cut:
                    ptr[tb.user] += up; tb.learned = True
                elif tb.grant is not None and tb.grant <= cut and tb.t == 0:
                    ptr[tb.user] -= down; tb.learned = True
            if tb.grant is None and tb.delivered is not None and (tb.learned or not la):
                close(tb, False)                           # delivered, and no grant was sent since the last transmission
                continue
            if tb.grant is not None and tb.t == total - 1 and (tb.delivered is not None or not tb.open):
                close(tb, tb.delivered is None)            # no transmission is left
                continue
            still.append(tb)
        open_tbs = still
        if la:
            ptr = [min(M - 1 + 0.49, max(-0.49, x)) for x in ptr]
        send = [None, None]
        for u in (0, 1):
            best = None
            for tb in open_tbs:
                if tb.user == u and tb.grant is not None and tb.grant <= cut and tb.t < total - 1 and (best is None or tb.grant < best.grant):
                    best = tb
            send[u] = best
        row = int(order[p])
        phys_t, phys_row, phys_m = 0, row, 0
        for u in (0, 1):
            tb = send[u]
            if tb is None:
                if not active[p]:
                    continue
                m = int(round(ptr[u])) if la else 0
                r_new = row
                other = send[1 - u]
                if pn and other is not None and other.t > 0:   # the other user retransmits in this slot
                    fails, oks = pools[m][u]
                    pool = fails if prng.random() < float(pn[str(min(other.t, 3))]) / 100 else oks
                    r_new = int(pool[prng.integers(len(pool))])
                tb = TB(r_new, u, m, p)
                send[u] = tb
                open_tbs.append(tb)
            else:
                earliest = -(-(tb.grant + L - epoch) // period)       # first uplink period that the grant reaches
                if p > earliest:                                       # another TB of the user took that slot
                    tb.sdelay += p - earliest; tb.ndelay += 1
                tb.t += 1
                tb.q.append(p)
                tb.grant = None
                phys_t, phys_row = tb.t, tb.row
            phys_m = max(phys_m, tb.mcs)
        if send[0] is None and send[1] is None:            # an idle period without retransmissions: no uplink transmission
            r = cells[p]
            r[L1_START] = r[L1_DONE] = rel
            r[L1_STATUS] = L1_OK
            continue
        level = phys_t * M + phys_m
        pos = phys_row % R
        ring = rings[level]
        if M > 1:
            path.use(names[phys_m])
        r = cells[p]
        r[LEVEL], r[RINGPOS] = level, pos
        while now() < rel:
            pass
        start = now()
        ok, payload = path.run(ring.views[pos], ring.slots[pos])
        done = now()
        # ---- L1 result: the outcome of each TB from the table, Recovery Gate
        r[L1_START], r[L1_DONE] = start, done
        fail = waiting = 0
        expect = expect_wait = 0.0
        both = send[0] is not None and send[1] is not None
        pair = both and send[0].row == send[1].row and send[0].t == send[1].t and send[0].mcs == send[1].mcs
        l1_ok = [bool(l1_tab[send[u].mcs][send[u].t][send[u].row, u]) if send[u] is not None else True for u in (0, 1)]
        for u in (0, 1):
            tb = send[u]
            if tb is None:                                 # the user sends nothing in this slot (partial load)
                continue
            if tb.open:                                    # a recovery may have ended since the content of the slot was decided
                resolve(tb, done)
            if tb.delivered is not None:                   # the granted retransmission of a TB that a recovery delivered since
                open_tbs.remove(tb); close(tb, False)
                continue
            if l1_ok[u]:
                tb.delivered = done
                if not la or tb.learned:                   # link adaptation uses the result when it is old enough (above)
                    open_tbs.remove(tb); close(tb, False)
                continue
            if tb.t == 0:
                tb.l1fail0 = True
                tb.cb = int(tab.cb[tb.mcs][0][tb.row, u])
            fail += 1
            tb.wait = scheme == "reverb" and (full or tb.t > 0 or 0 <= tb.cb <= K)
            if tb.t == 0:
                tb.waited0 = tb.wait
            waiting += int(tb.wait)
            if value:
                every = int(tab.cb[tb.mcs][tb.t][tb.row, u]) >= tab.blocks[tb.mcs]
                kind = 0 if tb.t == 0 else 1 if all(int(cells[q][REC_STATUS]) == DONE for q in tb.q[:-1]) else 2
                decoded = value[kind][int(every)][(0 if l1_ok[1 - u] else 1) if pair else 2 if both else 0]
                expect += decoded
                expect_wait += decoded if tb.wait else 0.0
            if not tb.wait:
                tb.grant = done
            if tb.wait or (scheme == "reverb" and parallel):
                tb.open.append(tb.t)
        # the order counts the TBs whose retransmission the recovery can still avoid; without a waiting TB, all failed TBs
        if entry and fail:
            cp.cuda.runtime.memcpyAsync(entry[0], entry[1], entry[2], 3, stream.ptr)
        r[WAIT], r[VALUE] = waiting, int(1000 * (expect_wait if waiting and cfg.get("value_waiting") else expect))
        if tab.use[phys_m] is not None:
            r[RECEIVER] = int(tab.use[phys_m][phys_row])
        r[L1_STATUS] = L1_FAIL if fail and (waiting or parallel) else L1_OK
        if both and phys_t == 0 and send[0].t == 0 and send[1].t == 0 and phys_row < R and send[0].mcs == send[1].mcs:
            _, good = result_masks(path, ok, payload, ring.blocks[pos], ring.tb_bytes)
            want = sum(1 << u for u in (0, 1) if l1_tab[phys_m][0][phys_row, u])
            agree[0] += 1; agree[1] += int(good == want)
        slots.append((p, start - rel, done - rel, phys_t, phys_m, fail, waiting))
    # the last slots: wait for their recoveries, then close what is open
    time.sleep(0.05)
    for tb in open_tbs:
        if tb.open:
            resolve(tb, now())
        log.append((tb.first, tb.user, tb.row, tb.mcs, tb.t + 1,
                    -1.0 if tb.delivered is None else (tb.delivered - epoch - tb.first * period) / MS, 2, int(tb.l1fail0), tb.cb, int(tb.waited0), tb.n_rec, tb.tgrant, tb.sdelay, tb.ndelay))
    gc.enable()
    sizes = [r.tb_bytes for r in rings[:M]]
    np.savez(Path(a.work) / f"cell{c}.npz", tbs=np.asarray(log, np.float64), slots=np.asarray(slots, np.int64), agree=np.asarray(agree), events=ev, cx=cx,
             tb_bytes=np.asarray(sizes))
    for r in rings:
        r.close()


# ---------------------------------------------------------------------------------------------------- recovery process
def staged_run(nrx, view, slot, box, seq, lock, buffers=None, earlier=0, home=0):
    """mu_radio.MuNrxPath._run_fast in three stages: the inputs of the NRx, the inference with the GPU lock of the recovery
    processes, and rate recovery, LDPC decoding and CRC.  Two processes per GPU then overlap the copy and the decoding of
    one recovery with the inference of the other, and one inference runs at a time."""
    import cupy as cp
    from aerial import pycuphy
    import fcntl

    with nrx.stream:
        estimate = nrx._ls_fast(view, slot)
        window = view[None, ...]
        inputs = nrx.engine.inputs
        cp.copyto(inputs["rx_slot_real"], window.real)
        cp.copyto(inputs["rx_slot_imag"], window.imag)
        cp.copyto(inputs["h_hat_real"], estimate.real)
        cp.copyto(inputs["h_hat_imag"], estimate.imag)
    nrx.stream.synchronize()
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            pass
    box[NSTART] = now()
    box[NSEQ] = seq
    with nrx.stream:
        outputs = nrx.engine.launch(use_graph=True)
    nrx.stream.synchronize()
    box[NEND] = now()
    box[NDONE] = seq
    fcntl.flock(lock, fcntl.LOCK_UN)
    with nrx.stream:
        llrs = cp.take(outputs["output_1"][0, ...], nrx.data_symbols, axis=3)
        for u in range(nrx.num_ue):
            nrx.padded[u][:nrx.bits, :] = cp.transpose(llrs[:, u], (0, 2, 1)).reshape(nrx.bits, -1)
        c = nrx.chain
        coded = nrx.derate.pycuphy_ldpc_derate_match.derate_match(
            [pycuphy.CudaArrayHalf(x) for x in nrx.padded], c["tb"], c["rate"], c["length"], c["mod"], c["layers"], c["rv"], c["ndi"],
            c["cinit"], c["group"])
        if buffers is not None:                        # cfg["combine"]: the recovery buffer of the slot on the GPU of its cell
            buffers.add(coded, earlier, home, nrx.stream)
        decoded = nrx.decoder.pycuphy_ldpc_decoder.decode(coded, c["tb"], c["rate"], c["rv"], c["length"])
        blocks = [cp.asarray(d) for d in decoded]
        if nrx.crc_input is None:
            nrx.crc_input = cp.zeros((8448, sum(b.shape[1] for b in blocks)), dtype=cp.float16, order="F")
        column = 0
        for b in blocks:
            nrx.crc_input[:nrx.cb_size, column:column + b.shape[1]] = b[:nrx.cb_size, :]
            column += b.shape[1]
        payloads = nrx.crc.crc_checker.check_crc(pycuphy.CudaArrayHalf(nrx.crc_input), c["tb"], c["rate"])
        crcs = nrx.crc.crc_checker.get_tb_crcs()
    nrx.stream.synchronize()
    mask = 0
    for u in range(nrx.num_ue):
        cp.asnumpy(cp.asarray(payloads[u]))
        if int(cp.asnumpy(cp.asarray(crcs[u])).reshape(-1)[0]) == 0:
            mask |= 1 << u
    nrx.last_crc_mask = mask


class RecoveryBuffers:
    """The GPU work of the recovery buffer that the table of decoded TBs stands for (Section 4.5): for a slot with earlier
    transmissions, their rate-recovered LLRs are copied from the GPU of the cell and added to those of the NRx before LDPC
    decoding; the LLRs of this transmission are then written to the buffer.  The entries contain zeros, so that the decoded
    bits stay those of the received slot; size, copies and additions are those of real entries."""

    def __init__(self, gpus, coded, earlier=3):
        import cupy as cp
        self.cp = cp
        arrays = [cp.asarray(x) for x in coded]
        self.entries = {}
        for g in range(gpus):
            with cp.cuda.Device(g):
                self.entries[g] = [[cp.zeros_like(x) if g == arrays[0].device.id else cp.zeros(x.shape, x.dtype, order="F") for x in arrays] for _ in range(earlier + 1)]
                cp.cuda.get_current_stream().synchronize()
        self.local = [cp.zeros_like(x) for x in arrays]

    def add(self, coded, earlier, home, stream):
        cp = self.cp
        arrays = [cp.asarray(x) for x in coded]
        for t in range(earlier):
            for u, x in enumerate(arrays):
                cp.cuda.runtime.memcpyAsync(self.local[u].data.ptr, self.entries[home][t][u].data.ptr, self.local[u].nbytes, 4, stream.ptr)
                cp.add(x, self.local[u], out=x)
        for u, x in enumerate(arrays):
            cp.cuda.runtime.memcpyAsync(self.entries[home][min(earlier, 3)][u].data.ptr, self.local[u].data.ptr, self.local[u].nbytes, 4, stream.ptr)


def lane_main(a, cfg):
    import cupy as cp
    from cell_ring import SLOT_BYTES
    from slot_radio import fortran_slot_views, nrx_path
    from ul_profiles import PROFILES

    g = cfg["lane_gpu"][a.lane]
    cp.cuda.Device(g).use()
    st = State(a.state, cfg["cells"], cfg["periods"], cfg["lanes"])
    box = st.lanes[a.lane]
    names = cfg["profiles"]
    M = len(names)
    rings = {}
    for c in range(cfg["cells"]):
        f = Path(a.work) / f"cell{c}.ipc"
        while not f.is_file():
            time.sleep(0.01)
        rings[c] = [(cp.cuda.runtime.ipcOpenMemHandle(bytes.fromhex(e["handle"]), cp.cuda.runtime.cudaIpcMemLazyEnablePeerAccess))
                    for e in json.loads(f.read_text())]
    metas = [json.loads((Path(cfg["datasets"][0]) / f"{n}_meta.json").read_text()) for n in names]
    slot = int(metas[0]["slots"][0])
    ptr = cp.cuda.runtime.malloc(SLOT_BYTES)
    local = fortran_slot_views(ptr, rings, 1)[0]
    stream = cp.cuda.Stream(non_blocking=True)
    nrx = nrx_path({"engine": cfg["engine"], "nrx_ldpc_iterations": 20}, PROFILES[names[-1]], int(metas[-1]["tb_bytes"]), stream)
    for n, m in list(zip(names, metas))[:-1]:
        nrx.add_level(PROFILES[n], int(m["tb_bytes"]))
    published, trained = nrx, None
    if cfg.get("engine_interference"):
        assert M == 1
        trained = nrx_path({"engine": cfg["engine_interference"], "nrx_ldpc_iterations": 20}, PROFILES[names[-1]], int(metas[-1]["tb_bytes"]), stream)
        for i in range(30):
            trained.run(local, slot)

    def fetch(c, level, pos):
        cp.cuda.runtime.memcpyAsync(ptr, rings[c][level] + pos * SLOT_BYTES, SLOT_BYTES, 4, stream.ptr)
        stream.synchronize()
    for i in range(30):
        fetch(i % cfg["cells"], M - 1, i % cfg["ring"])
        nrx.run(local, slot)
    for m in range(M - 1):
        nrx.use(names[m])
        for i in range(4):
            fetch(0, m, i)
            nrx.run(local, slot)
    lock = open(f"{a.state}_gpu{g}.lock", "w")
    pipeline = bool(cfg.get("pipeline"))
    buffers = None
    if pipeline:
        for i in range(10):
            staged_run(nrx, local, slot, box, 0, lock)
        if cfg.get("combine"):
            class Shape:                              # the arrays of the rate recovery, from one run
                def add(self, coded, *_):
                    self.coded = [cp.asarray(x) for x in coded]
            probe = Shape()
            staged_run(nrx, local, slot, box, 0, lock, probe)
            buffers = RecoveryBuffers(cfg["gpus"], probe.coded)
            for i in range(12):
                staged_run(nrx, local, slot, box, 0, lock, buffers, i % 4, i % cfg["gpus"])
    gc.collect(); gc.disable()
    st.ready(a.slot)
    st.epoch()
    rec, last = [], 0
    while True:
        s = int(box[SEQ])
        if s == last:
            if st.header[H_ABORT]:
                break
            continue
        c, p = int(box[LCELL]), int(box[LPERIOD])
        if c < 0:
            break
        r = st.cells[c, p]
        start = now()
        r[REC_START], r[REC_LANE] = start, a.lane
        r[REC_STATUS] = RUN
        level = int(r[LEVEL])
        if M > 1:
            nrx.use(names[level % M])
        if trained is not None:
            nrx = trained if int(r[RECEIVER]) else published
        fetch(c, level, int(r[RINGPOS]))
        if pipeline:
            staged_run(nrx, local, slot, box, s, lock, buffers, level // M, cfg["cell_gpu"][c])
        else:
            nrx.run(local, slot)
        done = now()
        r[REC_MASK] = nrx.last_crc_mask
        r[REC_DONE] = done
        r[REC_STATUS] = DONE
        rec.append((c, p, start, done, nrx.last_crc_mask, level, int(r[RINGPOS]), int(box[NSTART]), int(box[NEND])))
        last = s
        box[LDONE] = s
    np.save(Path(a.work) / f"lane{a.lane}.npy", np.asarray(rec, np.int64).reshape(-1, 9))
    for v in rings.values():
        for h in v:
            cp.cuda.runtime.ipcCloseMemHandle(h)
    cp.cuda.runtime.free(ptr)


# ---------------------------------------------------------------------------------------------------- Recovery Scheduler
def controller_main(a, cfg):
    """One inference at a time on each GPU; slots with a waiting TB first, then the order of cfg["order"]; a slot that is
    predicted to start after its latest start (plus the margin) is rejected at the L1 result, any other late slot at its
    latest start.  With cfg["pipeline"], a GPU accepts the next slot `ahead_ms` before its running inference is expected to end
    (the time to copy the samples and prepare the inputs)."""
    C, P, period = cfg["cells"], cfg["periods"], int(cfg["period_ms"] * MS)
    st = State(a.state, C, P, cfg["lanes"])
    D, guard = int(cfg["deadline_ms"] * MS), int(cfg.get("guard_ms", 0.5) * MS)
    margin, est = int(cfg["margin_ms"] * MS), float(cfg["path_ms"] * MS)

    def slack():
        """Latest start of a recovery after the arrival of its slot: the recovery deadline minus the running mean of the recovery
        path and a guard (the 99th percentile of the path is about 0.5 ms above its median)."""
        return D - int(est) - guard
    reject = bool(cfg.get("reject", 1))
    at_l1 = reject and cfg.get("reject_at", "l1_result") == "l1_result"      # comparison "latest_start": no prediction at the L1 result
    at_d0 = reject and cfg.get("reject_at") == "d0"           # comparison: the prediction at D0, the latest grant for the first retransmission slot
    lead_total = int(cfg["lead_ms"] * MS) + int(0.5 * MS)
    d0_due: dict[tuple[int, int], int] = {}
    local, cell_gpu = bool(cfg.get("local")), cfg["cell_gpu"]                 # comparison: each cell has a fixed GPU for its recoveries
    by_value = cfg.get("order", "latest") == "value"
    early = cfg.get("start", "l1_result") == "arrival"         # comparison: every slot is recovered from its arrival, before its CRC
    lanes, gpu_of, L = list(range(cfg["lanes"])), cfg["lane_gpu"], cfg["lanes"]
    seq, job, seen = [0] * L, [None] * L, [0] * L
    horizon = -(-D // period) + 1
    queue: dict[tuple[int, int], tuple[int, int, int]] = {}    # (cell, period) -> (0 waiting / 1 granted, order, latest start)
    done_at = np.zeros((C, P), bool)
    count = {"assigned": 0, "rejected_at_l1": 0, "rejected_at_latest": 0, "loops": 0, "resets": 0}
    adapt = bool(cfg.get("adapt", 1))
    gc.collect(); gc.disable()
    st.ready(a.slot)
    epoch = st.epoch()
    end = epoch + P * period + D + 20 * MS
    heard = epoch

    def free(l):
        return int(st.lanes[l][LDONE]) == seq[l]

    pipeline, ahead = bool(cfg.get("pipeline")), int(cfg.get("ahead_ms", 0.4) * MS)
    inference = float(cfg.get("inference_ms", 3.0) * MS)
    on_gpu = [[l for l in lanes if gpu_of[l] == g] for g in range(cfg["gpus"])]

    def gpu_free_at(g, t):
        """Earliest time at which GPU g accepts a slot (pipeline): no inference runs or waits, or the running one ends soon."""
        at = t
        for l in on_gpu[g]:
            b = st.lanes[l]
            if int(b[NDONE]) != seq[l]:                       # assigned, its inference has not ended
                if int(b[NSEQ]) == seq[l]:
                    at = max(at, int(b[NSTART]) + int(inference) - ahead)
                else:
                    at = max(at, t + int(inference))
        return at

    def predicted(order, latest, t, home):
        if pipeline:
            at = sorted(gpu_free_at(g, t) for g in range(cfg["gpus"]) if not local or g == home)
        else:
            at = sorted(t if free(l) else max(t, (int(st.cells[job[l][0], job[l][1], REC_START]) or t) + int(est)) for l in lanes if not local or gpu_of[l] == home)
        for o, late in sorted(v[1:] for k, v in queue.items() if v[0] == 0 and (not local or cell_gpu[k[0]] == home)):
            if (o, late) > (order, latest):
                break
            if at[0] > late:
                continue
            at[0] += int(inference if pipeline else est); at.sort()
        return at[0]
    while True:
        t = now()
        if t > end or st.header[H_ABORT]:
            break
        k = (t - epoch) // period
        if k < 0:
            continue
        count["loops"] += 1
        if t - heard > 100 * MS:                              # no recovery ended: the estimate returns to the profile (probe)
            est, heard = float(cfg["path_ms"] * MS), t
            count["resets"] += 1
        for l in lanes:
            if job[l] is not None and seen[l] != seq[l] and free(l):
                seen[l] = seq[l]
                inference = 0.95 * inference + 0.05 * (int(st.lanes[l][NEND]) - int(st.lanes[l][NSTART])) if pipeline else inference
                r = st.cells[job[l][0], job[l][1]]
                if adapt:
                    est = 0.95 * est + 0.05 * (int(r[REC_DONE]) - int(r[REC_START]))
                heard = t
        for p in range(max(0, k - horizon), min(P, k + 1)):
            for c in np.flatnonzero(~done_at[:, p]):
                c = int(c)
                r = st.cells[c, p]
                s = int(r[L1_STATUS])
                if early:
                    if t >= epoch + p * period:
                        done_at[c, p] = True
                        queue[(c, p)] = (0, 0, epoch + p * period + slack())
                    continue
                if s == 0:
                    continue
                done_at[c, p] = True
                if s == L1_OK:
                    continue
                latest, prio = epoch + p * period + slack(), 0 if int(r[WAIT]) else 1
                order = -int(r[VALUE]) if by_value else 0         # the most expected TBs first, then the latest start
                if prio == 0 and at_l1 and predicted(order, latest, t, cell_gpu[c]) > latest + margin:
                    r[REC_DONE] = now(); r[REC_STATUS] = REJECTED
                    count["rejected_at_l1"] += 1
                    continue
                queue[(c, p)] = (prio, order, latest)
                if prio == 0 and at_d0:
                    first = -(-(int(r[L1_DONE]) + lead_total - epoch) // period)
                    d0_due[(c, p)] = epoch + first * period - lead_total - int(cfg.get("d0_ahead_ms", cfg["margin_ms"]) * MS)   # check before D0: the decision must reach the cell by D0 despite the loop time of the controller (fixes of e12_d0)
        if at_d0 and d0_due:
            for key in [kk for kk, v in d0_due.items() if t >= v]:
                del d0_due[key]
                if key in queue and queue[key][0] == 0:
                    entry = queue.pop(key)
                    if predicted(entry[1], entry[2], t, cell_gpu[key[0]]) > entry[2] + margin:
                        r = st.cells[key[0], key[1]]
                        r[REC_DONE] = now(); r[REC_STATUS] = REJECTED
                        count["rejected_at_d0"] = count.get("rejected_at_d0", 0) + 1
                    else:
                        queue[key] = entry
        if queue:
            for (c, p), (prio, order, latest) in sorted(queue.items(), key=lambda x: (x[1], x[0][0])):
                if early and int(st.cells[c, p, L1_STATUS]) == L1_OK:       # the L1 decoded both TBs before the recovery started
                    del queue[(c, p)]
                    continue
                if reject and t > latest:
                    r = st.cells[c, p]
                    r[REC_DONE] = now(); r[REC_STATUS] = REJECTED
                    del queue[(c, p)]
                    count["rejected_at_latest"] += 1
                    continue
                home = (cfg["cell_gpu"][c] + 1) % cfg["gpus"]
                busy = [0] * cfg["gpus"]
                for l in lanes:
                    busy[gpu_of[l]] += not free(l)
                ready = [gpu_free_at(g, t) <= t for g in range(cfg["gpus"])] if pipeline else None
                for l in sorted(lanes, key=lambda l: (busy[gpu_of[l]], gpu_of[l] != home, l)):
                    if free(l) and (not pipeline or ready[gpu_of[l]]) and (not local or gpu_of[l] == cell_gpu[c]):
                        b = st.lanes[l]
                        b[LCELL], b[LPERIOD] = c, p
                        seq[l] += 1; job[l] = (c, p)
                        b[SEQ] = seq[l]
                        del queue[(c, p)]
                        count["assigned"] += 1
                        break
                else:
                    if not by_value and not local:
                        break                                     # sorted by the latest start: no later slot can run or expire first
    for l in lanes:
        while not free(l) and not st.header[H_ABORT]:
            time.sleep(0.001)
        st.lanes[l][LCELL] = -1
        st.lanes[l][SEQ] = seq[l] + 1
    count["path_ms_end"] = est / MS
    count["inference_ms_end"] = inference / MS
    (Path(a.work) / "controller.json").write_text(json.dumps(count))


# ---------------------------------------------------------------------------------------------------- results of one run
def summarize(cfg, work, epoch):
    W, P, per = cfg["warmup"], cfg["periods"], cfg["period_ms"]
    tail = P - int(np.ceil(60 / per))                      # TBs first sent in the last 60 ms may still be open
    tb, slots, agree, size, ev = [], [], np.zeros(2, int), None, np.zeros(4, int)
    cxs = np.zeros(4, int)
    for c in range(cfg["cells"]):
        z = np.load(work / f"cell{c}.npz")
        tb.append(np.column_stack([np.full(len(z["tbs"]), c), z["tbs"]])); slots.append(np.column_stack([np.full(len(z["slots"]), c), z["slots"]]))
        agree += z["agree"]; size = z["tb_bytes"]; ev += z["events"]
        cxs = cxs + z["cx"] if "cx" in z.files else cxs
    tb, slots = np.concatenate(tb), np.concatenate(slots)
    np.savez_compressed(work / "records.npz", tbs=tb, slots=slots)
    first, user, mcs, n_tx, deliv, state = tb[:, 1], tb[:, 2], tb[:, 4].astype(int), tb[:, 5], tb[:, 6], tb[:, 7]
    sel = (first >= W) & (first < tail)
    s = slots[(slots[:, 1] >= W) & (slots[:, 1] < tail)]
    fail = sel & (tb[:, 8] > 0)
    d = np.where(deliv < 0, np.inf, deliv)
    out = {"tbs": int(sel.sum()), "open": int((sel & (state == 2)).sum()), "first_fail_pct": 100 * float(fail.sum() / sel.sum()),
           "retx_per_100": 100 * float((n_tx[sel] - 1).mean()), "lost_pct": 100 * float(np.isinf(d[sel]).mean()),
           "mean_mcs_index": float(mcs[sel].mean()),
           "goodput_bits_per_slot": float((np.asarray(size)[mcs[sel]] * 8 * np.isfinite(d[sel])).sum() / n_tx[sel].sum()),
           "delivered_pct_of_failed": {str(t): 100 * float((d[fail] <= t).mean()) for t in (5, 7.5, 9, 10, 12, 15, 20, 30, 50)},
           "l1_late_pct": 100 * float((s[:, 3] > cfg["l1_deadline_ms"] * MS).mean()), "l1_late3_pct": 100 * float((s[:, 3] > 3 * MS).mean()),
           "l1_ms": [float(x) / MS for x in np.percentile(s[:, 3], [50, 99, 99.9])],
           "l1_ms_by_t": {str(t): float(np.median(s[s[:, 4] == t][:, 3] - s[s[:, 4] == t][:, 2])) / MS for t in range(4) if (s[:, 4] == t).any()},
           "slots_with_failure_pct": 100 * float((s[:, 6] > 0).mean()), "agree": agree.tolist()}
    if tb.shape[1] >= 15:                                  # timer grants and retransmissions delayed behind another TB of the same user
        nretx = float((n_tx[sel] - 1).sum())
        out.update({"timer_grants_per_100": 100 * float(tb[sel, 12].sum() / sel.sum()),
                    "retx_delayed_pct": 100 * float(tb[sel, 14].sum() / max(1.0, nretx)),
                    "retx_delay_periods_mean": float(tb[sel, 13].sum() / max(1.0, tb[sel, 14].sum()))})
    out["corner_cases"] = {"grant_after_delivery": int(cxs[0]), "earlier_recovery_ended_after_start": int(cxs[1]), "earlier_recovery_ended_after_end": int(cxs[2])}
    if cfg["scheme"] == "reverb":
        lanes = [np.load(work / f"lane{l}.npy") for l in range(cfg["lanes"])]
        r = np.concatenate(lanes)
        run = (r[:, 3] - r[:, 2]) / MS
        occupied = (r[:, 8] - r[:, 7]) / MS if cfg.get("pipeline") else run
        res = (r[:, 3] - (epoch + r[:, 1] * int(per * MS))) / MS
        out.update({"l1_failures": int(ev[0]), "recovered_pct": 100 * float(ev[1] / max(1, ev[0])), "not_run_pct": 100 * float(ev[2] / max(1, ev[0])),
                    "recovery_runs": int(len(r)), "recovery_ms": [float(x) for x in np.percentile(run, [50, 99])] if len(r) else None,
                    "result_ms": [float(x) for x in np.percentile(res, [50, 90, 99])] if len(r) else None,
                    "on_time_pct_of_runs": 100 * float((res <= cfg["deadline_ms"]).mean()) if len(r) else None,
                    "gpu_busy_pct": 100 * float(occupied.sum() / (cfg["gpus"] * P * per)),
                    "inference_ms": [float(x) for x in np.percentile(occupied, [50, 99])] if len(r) else None,
                    "controller": json.loads((work / "controller.json").read_text())})
        np.save(work / "lanes.npy", r)
    return out


def launch_main(a, cfg):
    work = Path(str(a.output)[:-5] + "_work"); work.mkdir(parents=True, exist_ok=True)
    for f in work.glob("cell*.ipc"):
        f.unlink()
    state = f"/dev/shm/harq_{os.environ.get('SLURM_JOB_ID', 'x')}_{os.getpid()}"
    st = State(state, cfg["cells"], cfg["periods"], cfg["lanes"], create=True)
    procs, slot = [], 0

    def spawn(role, *extra):
        nonlocal slot
        tag = role + "".join(extra[1:2])
        procs.append((tag, subprocess.Popen([sys.executable, __file__, role, "--config", str(a.config), "--state", state, "--work", str(work),
                                             "--slot", str(slot), *extra], stdout=open(work / f"{tag}.log", "w"), stderr=subprocess.STDOUT)))
        slot += 1
    for c in range(cfg["cells"]):
        spawn("cell", "--cell", str(c))
    if cfg["scheme"] == "reverb":
        for l in range(cfg["lanes"]):
            spawn("lane", "--lane", str(l))
        spawn("controller")
    if cfg.get("ai"):                                       # AI inference on every GPU (ai_load.py), the same for every scheme
        env = dict(os.environ, PYTHONPATH="/softwall_runtime/python:/backstop_slot", HF_HOME="/softwall_runtime/cache/huggingface", HF_HUB_OFFLINE="1",
                   PYTHONNOUSERSITE="1", CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=str(cfg["ai"]["pct"]), CUDA_MPS_CLIENT_PRIORITY="1")
        for g in range(cfg["gpus"]):
            procs.append((f"ai{g}", subprocess.Popen([sys.executable, str(Path(__file__).resolve().with_name("ai_load.py")), "--config", str(a.config), "--state", state,
                                                     "--work", str(work), "--slot", str(slot), "--gpu", str(g)], env=env, stdout=open(work / f"ai{g}.log", "w"), stderr=subprocess.STDOUT)))
            slot += 1
    try:
        t0 = time.monotonic()
        while int(st.header[H_READY:H_READY + slot].sum()) < slot:
            bad = [(n, p.returncode) for n, p in procs if p.poll() is not None]
            if bad or time.monotonic() - t0 > 600:
                raise RuntimeError(f"not ready: {bad}")
            time.sleep(0.05)
        ready = time.monotonic() - t0
        epoch = now() + 200 * MS
        st.header[H_EPOCH] = epoch
        for n, p in procs:
            if p.wait() != 0:
                raise RuntimeError(f"{n} exited with {p.returncode}")
    except BaseException:
        st.header[H_ABORT] = 1
        for _, p in procs:
            p.poll() is None and p.kill()
        raise
    finally:
        os.unlink(state)
        for g in range(cfg["gpus"]):
            if os.path.exists(f"{state}_gpu{g}.lock"):
                os.unlink(f"{state}_gpu{g}.lock")
    result = summarize(cfg, work, epoch)
    if cfg.get("ai"):
        ai = [json.loads((work / f"ai{g}.json").read_text()) for g in range(cfg["gpus"])]
        result["ai_tokens_per_s"], result["ai_request_ms"] = sum(x["tokens_per_s"] for x in ai), ai[0]["request_ms"]
    out = {"summary": result, "config": cfg, "ready_s": ready, "job": os.environ.get("SLURM_JOB_ID")}
    a.output.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=["launch", "cell", "lane", "controller"])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--state"); p.add_argument("--work")
    p.add_argument("--slot", type=int, default=0)
    p.add_argument("--cell", type=int); p.add_argument("--lane", type=int)
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    {"launch": launch_main, "cell": cell_main, "lane": lane_main, "controller": controller_main}[a.role](a, cfg)
