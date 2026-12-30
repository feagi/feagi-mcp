"""Timed stimuli, sent by this process as one ``manual_stimulation`` call per trigger.

FEAGI stores no stimulus. A stimulus is a number of triggers (bursts with something due); the
loop sends one ``force_fire`` call per burst period by its own timer at the brain's real rate
until every trigger is out. Stimuli due in one burst share a call, two calls are never in
flight, nothing is sent twice and nothing late is made up for. A call says nothing about what
fired, so only "calls sent" is reported.

A stimulus ends early when: cancelled; its deadline (its bursts plus 0.5 s) passes; the owner
stops beating (0.5 s for motor areas, 1 s for others); no status or identity reading for 0.5 s;
calls have failed for 0.5 s; this process stood still for 0.5 s; the brain is paused; one of its
areas is deleted or resized; another brain is loaded. The same rules bind Studio's Trainer
(shared cases in
``tests/data/stimulus_cases.json``).
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any, Protocol

from feagi_mcp.stimulus_hold import check_applied_potential

logger = logging.getLogger(__name__)

CALL_TIMEOUT_S = 0.25
NO_ANSWER_LIMIT_S = 0.5
STOOD_STILL_LIMIT_S = 0.5
MOTOR_BEAT_LIMIT_S = 0.5
BEAT_LIMIT_S = 1.0
DEADLINE_SLACK_S = 0.5
# Between the starts of two readings. Short enough that one reading lost to the call timeout,
# followed by a fast one, still comes within NO_ANSWER_LIMIT_S of the last good one.
READING_PERIOD_S = 0.15
WATCH_PERIOD_S = 0.05
BEAT_PERIOD_S = 0.1
# The brain's real rate is measured over this long a window, and only once it spans enough.
RATE_WINDOW_S = 3.0
RATE_MIN_SPAN_S = 1.0
# Ended stimuli kept for reading why they ended; the oldest are dropped first.
MAX_ENDED_KEPT = 50

#: ``{area_id: [[x, y, z], ...]}`` as ``manual_stimulation`` takes it.
Payload = dict[str, list[list[int]]]


@dataclass(frozen=True)
class BrainStatus:
    burst_count: int
    paused: bool
    frequency_hz: float


@dataclass(frozen=True)
class AreaInfo:
    dimensions: tuple[int, ...]
    motor: bool


class Feagi(Protocol):
    """What the loop needs from FEAGI. Every method raises when there is no good answer."""

    async def status(self) -> BrainStatus: ...

    async def identity(self) -> tuple[Any, Any]:
        """``(brain, brain_geometry_hash)``; ``brain`` differs for another brain."""
        ...

    async def area(self, area_id: str) -> AreaInfo | None:
        """The area, or None when FEAGI says there is no such area."""
        ...

    async def send(self, payload: Payload, potential: float | None) -> dict[str, Any]: ...


class HttpFeagi:
    """The real FEAGI, over the REST client of ``FeagiClient`` (read on each call)."""

    def __init__(self, base_url: str, client: Callable[[], Any]) -> None:
        self._base = base_url
        self._client = client

    async def _get(self, path: str) -> Any:
        response = await self._client().get(f"{self._base}{path}")
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code} from {path}")
        return response.json()

    async def status(self) -> BrainStatus:
        data = await self._get("/v1/burst_engine/status")
        return BrainStatus(
            burst_count=int(data["burst_count"]),
            paused=bool(data["paused"]) or data.get("active") is False,
            frequency_hz=float(data["frequency_hz"]),
        )

    async def identity(self) -> tuple[Any, Any]:
        data = await self._get("/v1/system/health_check")
        brain = (data["feagi_session"], data["genome_num"], data["genome_timestamp"])
        return brain, data["brain_geometry_hash"]

    async def area(self, area_id: str) -> AreaInfo | None:
        response = await self._client().post(
            f"{self._base}/v1/cortical_area/cortical_area_properties",
            json={"cortical_id": area_id},
        )
        if response.status_code in (400, 404):
            return None
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code} reading area {area_id}")
        data = response.json()
        dimensions = data.get("cortical_dimensions")
        if not dimensions:
            return None
        group = str(data.get("cortical_group") or "").upper()
        # An area of unknown kind gets the stricter motor limit.
        return AreaInfo(tuple(int(d) for d in dimensions), motor=group in ("OPU", ""))

    async def send(self, payload: Payload, potential: float | None) -> dict[str, Any]:
        body: dict[str, Any] = {"stimulation_payload": payload, "mode": "force_fire"}
        if potential is not None:
            body["potential"] = potential
        response = await self._client().post(f"{self._base}/v1/agent/manual_stimulation", json=body)
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}")
        data = response.json()
        return data if isinstance(data, dict) else {}


@dataclass(frozen=True)
class Entry:
    """What fires ``offset`` bursts after the stimulus starts (and every period after that)."""

    offset: int
    payload: Payload
    potential: float | None = None


@dataclass
class Stimulus:
    stimulus_id: int
    kind: str
    label: str | None
    entries: list[Entry]
    period: int | None
    last: int  # relative burst of the last trigger
    position: int  # relative burst the next step sends; negative during a start delay
    areas: dict[str, AreaInfo]
    brain: Any
    geometry: Any
    deadline_from: float
    deadline_bursts: int
    triggers_left: int = 0
    calls_sent: int = 0
    calls_failed: int = 0
    ended: str | None = None
    ended_at: float | None = None
    area_unread_since: float | None = None
    answered: bool = False  # a call of it has been answered or has failed
    refused: bool = False  # FEAGI's answer to a call ended it
    # Readings begun up to this one are older than the stimulus and say nothing about it.
    readings_before: int = 0
    offsets: list[int] = field(default_factory=list)

    @property
    def motor(self) -> bool:
        return any(a.motor for a in self.areas.values())

    def due(self, position: int) -> list[Entry]:
        if position < 0 or position > self.last:
            return []
        return [
            e
            for e in self.entries
            if position >= e.offset
            and (
                position == e.offset
                if self.period is None
                else (position - e.offset) % self.period == 0
            )
        ]

    def count_triggers(self, first: int) -> int:
        """Bursts in ``first..last`` with something due (offsets are smaller than the period)."""
        first = max(first, 0)
        if first > self.last:
            return 0
        if self.period is None:
            return sum(1 for o in self.offsets if first <= o <= self.last)
        total = 0
        for o in self.offsets:
            low = max(0, -((o - first) // self.period))
            high = (self.last - o) // self.period
            total += max(0, high - low + 1)
        return total

    def view(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schedule_id": self.stimulus_id,
            "areas": sorted(self.areas),
            "state": "active"
            if self.ended is None
            else ("finished" if self.ended == "finished" else "ended_early"),
            "triggers_left": self.triggers_left,
            "calls_sent": self.calls_sent,
        }
        if self.label is not None:
            out["label"] = self.label
        if self.calls_failed:
            out["calls_failed"] = self.calls_failed
        if self.ended is not None:
            out["ended"] = self.ended
        return out


class StimulusRefused(Exception):
    """The stimulus was not started; the message says why."""


class StimulusLoop:
    """All timed stimuli of one process.

    ``auto_beat`` beats from this asyncio loop, which in the MCP server only proves that the
    server works; an owner with a work loop of its own passes False and calls :meth:`beat`.
    """

    def __init__(
        self,
        feagi: Feagi,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
        auto_beat: bool = True,
    ) -> None:
        self._feagi = feagi
        self._clock = clock
        self._wall = wall
        self._auto_beat = auto_beat
        self._next_id = 0
        self._stimuli: dict[int, Stimulus] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._samples: list[tuple[float, int]] = []
        self._nominal_s = 0.0
        self._last_beat = self._last_wake = clock()
        self._status_at = self._identity_at = clock()
        self._last_wall = wall()
        self._send_failed_at: float | None = None  # first failed call since a good one
        self._readings = 0  # readings begun
        self._cancels = 0
        self._all_cancelled_at = 0
        self._label_cancelled_at: dict[str, int] = {}
        self._closed = False

    # ------------------------------------------------------------- reading

    def get(self, stimulus_id: int) -> Stimulus | None:
        return self._stimuli.get(stimulus_id)

    def all(self) -> list[Stimulus]:
        return list(self._stimuli.values())

    def active(self) -> list[Stimulus]:
        return [s for s in self._stimuli.values() if s.ended is None]

    def period_s(self) -> float:
        """The brain's burst period: measured, and never shorter than the set one."""
        if len(self._samples) >= 2:
            t0, c0 = self._samples[0]
            t1, c1 = self._samples[-1]
            if t1 - t0 >= RATE_MIN_SPAN_S and c1 > c0:
                return max(self._nominal_s, (t1 - t0) / (c1 - c0))
        return self._nominal_s

    # ------------------------------------------------------------- control

    async def add(
        self,
        entries: list[Entry],
        *,
        period: int | None = None,
        repeats: int | None = None,
        bursts: int | None = None,
        duration_s: float | None = None,
        start_offset: int = 0,
        delay_s: float = 0.0,
        label: str | None = None,
        kind: str = "schedule",
        ticket: int | None = None,
    ) -> Stimulus:
        """Start a stimulus. Its length is given: ``repeats`` of the entries, ``bursts`` from
        the first entry, or ``duration_s`` (in bursts at the set rate). Raises
        :class:`StimulusRefused`, also when it was cancelled after ``ticket`` (see
        :meth:`ticket`) was taken.
        """
        if ticket is None:
            ticket = self.ticket()
        self._refuse_if_stopped(ticket, label)
        if not entries:
            raise StimulusRefused("there is nothing to send")
        if period is not None and repeats is None and bursts is None and duration_s is None:
            raise StimulusRefused(
                "a repeating stimulus needs repeat_bursts: endless is not possible"
            )
        # Each voxel once, so that a call never has to search for doubles.
        entries = [
            Entry(
                e.offset,
                {
                    a: [list(v) for v in dict.fromkeys(map(tuple, vs))]
                    for a, vs in e.payload.items()
                },
                e.potential,
            )
            for e in entries
        ]
        area_ids = sorted({a for e in entries for a in e.payload})
        try:
            status, identity, *infos = await asyncio.gather(
                self._ask(self._feagi.status),
                self._ask(self._feagi.identity),
                *(self._ask(self._feagi.area, a) for a in area_ids),
            )
        except Exception as e:
            raise StimulusRefused(f"FEAGI did not answer: {e or type(e).__name__}") from e
        # Nothing may start after a cancel or close that came while FEAGI was answering.
        self._refuse_if_stopped(ticket, label)
        if status.paused:
            raise StimulusRefused("the brain is paused: resume it, then send the stimulus again")
        if not status.frequency_hz > 0:
            raise StimulusRefused("FEAGI reports no neural step rate")
        areas: dict[str, AreaInfo] = {}
        for area_id, info in zip(area_ids, infos, strict=True):
            if info is None:
                raise StimulusRefused(f"there is no cortical area {area_id}")
            areas[area_id] = info
        for entry in entries:
            for area_id, voxels in entry.payload.items():
                size = areas[area_id].dimensions
                for voxel in voxels:
                    if any(c >= d for c, d in zip(voxel, size, strict=False)):
                        raise StimulusRefused(
                            f"voxel {voxel} is outside area {area_id} of size {list(size)}"
                        )
        first = min(e.offset for e in entries)
        offsets = sorted({e.offset for e in entries})
        if duration_s is not None:
            bursts = max(1, math.ceil(duration_s * status.frequency_hz - 1e-9))
        if delay_s:
            start_offset = math.ceil(delay_s * status.frequency_hz - 1e-9)
        if bursts is not None:
            bound = first + bursts - 1
        elif period is not None:
            assert repeats is not None
            bound = (repeats - 1) * period + offsets[-1]
        else:
            bound = offsets[-1]

        # Only the health check says which brain this is: a burst count that goes back may
        # just be a late reading.
        new_brain = any(s.brain != identity[0] for s in self.active())
        for other in self.active():
            if other.brain != identity[0]:
                self._end(other, "brain_changed")
        nominal = 1.0 / status.frequency_hz
        running = bool(self.active())
        if new_brain or not running or nominal != self._nominal_s:
            self._samples = []
        if not running:
            now = self._clock()
            self._last_beat = self._last_wake = self._status_at = self._identity_at = now
            self._last_wall = self._wall()
            self._send_failed_at = None
        self._nominal_s = nominal
        self._next_id += 1
        stimulus = Stimulus(
            stimulus_id=self._next_id,
            kind=kind,
            label=label,
            entries=entries,
            period=period,
            last=bound,
            position=-start_offset,
            areas=areas,
            brain=identity[0],
            geometry=identity[1],
            deadline_from=self._clock(),
            deadline_bursts=0,
            offsets=offsets,
            readings_before=self._readings,
        )
        stimulus.last = self._last_trigger(stimulus, bound)
        stimulus.deadline_bursts = start_offset + stimulus.last + 1
        stimulus.triggers_left = stimulus.count_triggers(0)
        self._stimuli[stimulus.stimulus_id] = stimulus
        self._forget_old()
        self._start_tasks()
        return stimulus

    def renew(self, stimulus: Stimulus, seconds: float) -> None:
        """A new end: the stimulus runs ``seconds`` from now (never added to what was left)."""
        bursts = max(1, math.ceil(seconds / self._nominal_s - 1e-9))
        first = max(stimulus.position, 0)
        bound = first + bursts - 1
        stimulus.last = self._last_trigger(stimulus, bound)
        stimulus.deadline_from = self._clock()
        stimulus.deadline_bursts = max(0, -stimulus.position) + bursts
        stimulus.triggers_left = stimulus.count_triggers(first)
        if not stimulus.triggers_left:
            self._end(stimulus, "finished")

    def cancel(self, stimuli: list[Stimulus] | None = None) -> list[int]:
        """End the given stimuli, or all of them; the ids that were still active.

        Ending all of them also stops those still being started.
        """
        if stimuli is None:
            self._cancels += 1
            self._all_cancelled_at = self._cancels
        ids = []
        for s in self.active() if stimuli is None else stimuli:
            if s.ended is None:
                self._end(s, "cancelled")
                ids.append(s.stimulus_id)
        return ids

    def cancel_label(self, label: str) -> list[int]:
        """End every stimulus with ``label``, also one still being started."""
        self._cancels += 1
        self._label_cancelled_at[label] = self._cancels
        return self.cancel([s for s in self.active() if s.label == label])

    def all_cancelled_since(self, ticket: int) -> bool:
        """Whether everything was cancelled after ``ticket`` was taken."""
        return self._all_cancelled_at > ticket

    async def first_answer(self, stimulus: Stimulus) -> None:
        """Wait for FEAGI's answer to the first call of a stimulus that sends one at once.

        A caller stopped in this wait never learns the id, so its stimulus ends with it.
        """
        if stimulus.position != 0 or not stimulus.due(0):
            return
        until = self._clock() + 2 * CALL_TIMEOUT_S
        try:
            while not stimulus.answered and stimulus.ended is None and self._clock() < until:
                await asyncio.sleep(0.005)
        except BaseException:
            self.cancel([stimulus])
            raise

    def ticket(self) -> int:
        """Taken before the first wait of a start, so that a later cancel covers it."""
        return self._cancels

    def beat(self) -> None:
        """The owner's work loop is alive."""
        self._check_stood_still()
        self._last_beat = self._clock()

    async def close(self) -> None:
        """Cancel everything, stop the tasks and start nothing from now on."""
        self._closed = True
        self.cancel()
        loop = asyncio.get_running_loop()
        tasks = [t for t in self._tasks.values() if t.get_loop() is loop and not t.done()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks = {}

    # ------------------------------------------------------------- internals

    def _refuse_if_stopped(self, ticket: int, label: str | None) -> None:
        if self._closed:
            raise StimulusRefused("this server is shutting down")
        if self._all_cancelled_at > ticket or self._label_cancelled_at.get(label or "", 0) > ticket:
            raise StimulusRefused("cancelled while it was starting")

    @staticmethod
    def _last_trigger(stimulus: Stimulus, bound: int) -> int:
        """The last relative burst up to ``bound`` with something due (-1 when none)."""
        best = -1
        for o in stimulus.offsets:
            if o > bound:
                continue
            step = stimulus.period
            best = max(best, o if step is None else o + (bound - o) // step * step)
        return best

    def _end(self, stimulus: Stimulus, reason: str) -> None:
        if stimulus.ended is None:
            stimulus.ended = reason
            stimulus.ended_at = self._clock()

    def _end_all(self, reason: str) -> None:
        for s in self.active():
            self._end(s, reason)

    def _forget_old(self) -> None:
        ended = [i for i, s in self._stimuli.items() if s.ended is not None]
        for i in ended[: max(0, len(ended) - MAX_ENDED_KEPT)]:
            del self._stimuli[i]

    def _deadline(self, s: Stimulus) -> float:
        return s.deadline_from + s.deadline_bursts * self.period_s() + DEADLINE_SLACK_S

    async def _ask(self, method: Callable[..., Coroutine[Any, Any, Any]], *args: Any) -> Any:
        return await asyncio.wait_for(method(*args), CALL_TIMEOUT_S)

    async def _read_status(self) -> BrainStatus:
        status: BrainStatus = await self._ask(self._feagi.status)
        self._status_at = self._clock()
        return status

    async def _read_identity(self) -> tuple[Any, Any]:
        identity: tuple[Any, Any] = await self._ask(self._feagi.identity)
        self._identity_at = self._clock()
        return identity

    def _check_stood_still(self) -> None:
        now, wall = self._clock(), self._wall()
        # The monotonic clock stops while a computer sleeps, so the wall clock is checked too.
        if now - self._last_wake > STOOD_STILL_LIMIT_S or (
            wall - self._last_wall > STOOD_STILL_LIMIT_S
        ):
            self._end_all("stood_still")
        self._last_wake, self._last_wall = now, wall

    def _check(self) -> None:
        self._check_stood_still()
        now = self._clock()
        # The safety readings age on their own: answered calls say nothing about them.
        if now - min(self._status_at, self._identity_at) > NO_ANSWER_LIMIT_S:
            self._end_all("feagi_lost")
        for s in self.active():
            if now - self._last_beat > (MOTOR_BEAT_LIMIT_S if s.motor else BEAT_LIMIT_S):
                self._end(s, "owner_silent")
            elif now >= self._deadline(s):
                self._end(s, "deadline")

    def _start_tasks(self) -> None:
        loop = asyncio.get_running_loop()
        wanted: dict[str, Callable[[], Coroutine[Any, Any, None]]] = {
            "send": self._send_loop,
            "watch": self._watch_loop,
            "read": self._read_loop,
        }
        if self._auto_beat:
            wanted["beat"] = self._beat_loop
        for name, run in wanted.items():
            task = self._tasks.get(name)
            if task is None or task.done() or task.get_loop() is not loop:
                self._tasks[name] = loop.create_task(run())
                self._tasks[name].add_done_callback(self._task_done)

    def _task_done(self, task: asyncio.Task[None]) -> None:
        if not task.cancelled() and task.exception() is not None:
            logger.error("stimulus loop failed: %s", task.exception())
            self._end_all("error")

    async def _beat_loop(self) -> None:
        while self.active():
            self.beat()
            await asyncio.sleep(BEAT_PERIOD_S)

    async def _watch_loop(self) -> None:
        while self.active():
            self._check()
            now = self._clock()
            due = min((self._deadline(s) - now for s in self.active()), default=WATCH_PERIOD_S)
            await asyncio.sleep(min(WATCH_PERIOD_S, max(due, 0.001)))

    async def _send_loop(self) -> None:
        next_at = self._clock()
        while self.active():
            await asyncio.sleep(max(0.0, next_at - self._clock()))
            self._check()
            started = self._clock()
            await self._step()
            period = self.period_s()
            # On its own timer, so a slow call does not slow the ones after it. What is more
            # than a period late stays late (no batch), and two steps are never close together.
            next_at = max(next_at + period, self._clock(), started + period / 2)

    async def _step(self) -> None:
        """One burst period: send what is due, then move every stimulus one burst on."""
        stimuli = self.active()
        batch: dict[float | None, list[tuple[Stimulus, Payload]]] = {}
        for s in stimuli:
            due = s.due(s.position)
            s.position += 1
            for e in due:
                batch.setdefault(e.potential, []).append((s, e.payload))
        counted: set[int] = set()
        for potential, parts in batch.items():
            self._check()
            alive = [(s, p) for s, p in parts if s.ended is None]
            if alive:
                await self._send(potential, alive, counted)
        for s in stimuli:
            if s.position > s.last:
                self._end(s, "finished")

    async def _send(
        self,
        potential: float | None,
        parts: list[tuple[Stimulus, Payload]],
        counted: set[int],
    ) -> None:
        payload = parts[0][1]
        if len(parts) > 1:
            merged: dict[str, dict[tuple[int, ...], list[int]]] = {}
            for _, part in parts:
                for area_id, voxels in part.items():
                    merged.setdefault(area_id, {}).update((tuple(v), v) for v in voxels)
            payload = {area_id: list(voxels.values()) for area_id, voxels in merged.items()}
        senders = list({s.stimulus_id: s for s, _ in parts}.values())
        for s in senders:
            s.calls_sent += 1
            if s.stimulus_id not in counted:
                counted.add(s.stimulus_id)
                s.triggers_left -= 1
        try:
            answer = await self._ask(self._feagi.send, payload, potential)
        except Exception as e:
            logger.warning("stimulus call failed: %s", e or type(e).__name__)
            for s in senders:
                s.answered = True
                s.calls_failed += 1
            # A lost call is part of the game while the readings are good. Calls that keep
            # failing, with no good one between, for NO_ANSWER_LIMIT_S end everything.
            if self._send_failed_at is None:
                self._send_failed_at = self._clock()
            elif self._clock() - self._send_failed_at >= NO_ANSWER_LIMIT_S:
                await self._end_after_failed_calls()
            return
        self._send_failed_at = None
        for s in senders:
            s.answered = True
        if answer.get("success") is False:
            await self._apply_refusal(answer, parts)
        if check_applied_potential(potential, answer):
            for s in senders:
                self._end(s, "potential_not_applied")

    async def _apply_refusal(
        self, answer: dict[str, Any], parts: list[tuple[Stimulus, Payload]]
    ) -> None:
        """End the stimuli whose areas or voxels FEAGI did not stimulate; the others go on."""
        error = str(answer.get("error") or "FEAGI refused the stimulus")
        failed = answer.get("failed_areas") or []
        for s, payload in parts:
            for area_id in payload:
                if area_id not in failed:
                    continue
                named = f"Cortical area {area_id} "
                start = error.find(named)
                reason = error if start < 0 else error[start:].split(". ")[0].rstrip(".")
                # An area that is gone is the same case as one the readings find deleted.
                s.refused = True
                self._end(s, "area_changed" if reason == f"{named}does not exist" else reason)
        if answer.get("coordinates_not_found"):
            # The answer only counts the missing voxels: the sizes tell whose they are.
            for s, payload in parts:
                for area_id, voxels in payload.items():
                    try:
                        info = await self._ask(self._feagi.area, area_id)
                    except Exception:  # the geometry reading decides
                        continue
                    if info is None or any(
                        c >= d for v in voxels for c, d in zip(v, info.dimensions, strict=False)
                    ):
                        s.refused = True
                        self._end(s, "area_changed")
        elif not failed:
            for s, _ in parts:
                s.refused = True
                self._end(s, error)

    async def _end_after_failed_calls(self) -> None:
        """End everything, naming another brain as the reason when that is why calls fail."""
        try:
            brain, _ = await self._read_identity()
        except Exception:
            brain = None
        for s in self.active():
            self._end(s, "brain_changed" if brain not in (None, s.brain) else "feagi_lost")

    async def _read_loop(self) -> None:
        while self.active():
            started = self._clock()
            self._readings += 1
            reading = self._readings
            answers: Any = await asyncio.gather(
                self._read_status(), self._read_identity(), return_exceptions=True
            )
            status, identity = answers
            answered = self._clock()
            if not isinstance(identity, BaseException):
                await self._apply_identity(identity, reading)
            if not isinstance(status, BaseException):
                self._apply_status(status, (started + answered) / 2, reading)
            await asyncio.sleep(max(0.0, READING_PERIOD_S - (self._clock() - started)))

    def _older_than(self, reading: int) -> list[Stimulus]:
        return [s for s in self.active() if s.readings_before < reading]

    def _apply_status(self, status: BrainStatus, at: float, reading: int) -> None:
        if status.paused:
            for s in self._older_than(reading):
                self._end(s, "paused")
        # A count that goes back only spoils the rate measurement, which starts over.
        if self._samples and status.burst_count < self._samples[-1][1]:
            self._samples = []
        if status.frequency_hz > 0 and 1.0 / status.frequency_hz != self._nominal_s:
            self._nominal_s = 1.0 / status.frequency_hz
            self._samples = []
        self._samples.append((at, status.burst_count))
        while at - self._samples[0][0] > RATE_WINDOW_S:
            del self._samples[0]

    async def _apply_identity(self, identity: tuple[Any, Any], reading: int) -> None:
        """Drop stimuli of another brain; re-read area sizes only when the geometry changed."""
        brain, geometry = identity
        for s in self._older_than(reading):
            if s.brain != brain:
                self._end(s, "brain_changed")
        stale = [s for s in self._older_than(reading) if s.geometry != geometry]
        if not stale:
            return
        area_ids = sorted({a for s in stale for a in s.areas})
        answers = await asyncio.gather(
            *(self._ask(self._feagi.area, a) for a in area_ids), return_exceptions=True
        )
        read = dict(zip(area_ids, answers, strict=True))
        now = self._clock()
        for s in stale:
            unread = False
            for area_id, before in s.areas.items():
                info = read[area_id]
                if isinstance(info, BaseException):
                    unread = True
                elif info is None or info.dimensions != before.dimensions:
                    self._end(s, "area_changed")
            if not unread:
                s.geometry, s.area_unread_since = geometry, None
            elif s.area_unread_since is None:
                s.area_unread_since = now
            elif now - s.area_unread_since > NO_ANSWER_LIMIT_S:
                # A size that cannot be read cannot be trusted any longer.
                self._end(s, "area_changed")
