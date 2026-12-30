"""The stimulus loop against the shared cases, on a fake clock and a fake FEAGI.

``data/stimulus_cases.json`` is shared with Studio's Trainer and must stay identical to it.
"""

from __future__ import annotations

import asyncio
import json
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from feagi_mcp.stimulus_loop import (
    AreaInfo,
    BrainStatus,
    Entry,
    Stimulus,
    StimulusLoop,
    StimulusRefused,
)

CASES = json.loads((Path(__file__).parent / "data" / "stimulus_cases.json").read_text())["cases"]
AREA = "area"
LATENCY_S = 0.003


class FakeClockLoop(asyncio.SelectorEventLoop):
    """An event loop whose time jumps to the next timer instead of waiting for it."""

    def __init__(self) -> None:
        super().__init__()
        self.now = 0.0
        selector: Any = self._selector  # type: ignore[attr-defined]

        def fake_select(timeout: float | None = None) -> list[Any]:
            # These tests wait on no sockets, so there is never an event to read.
            self.now += timeout or 0.0
            return []

        selector.select = fake_select

    def time(self) -> float:
        return self.now


@pytest.fixture
def loop() -> Iterator[FakeClockLoop]:
    loop = FakeClockLoop()
    yield loop
    loop.close()


class FakeFeagi:
    def __init__(self, loop: FakeClockLoop, rate_hz: float, motor: bool = False) -> None:
        self.loop = loop
        self.rate_hz = rate_hz
        self.counter_from = 0.0
        self.paused = False
        self.silent = False
        self.latency = LATENCY_S
        self.session, self.genome_num, self.timestamp = 1, 1, 1
        self.geometry = 1
        self.area_info: AreaInfo | None = AreaInfo((8, 8, 8), motor)
        self.calls: list[tuple[float, dict[str, Any], float | None]] = []
        self.in_flight = 0
        self.max_in_flight = 0

    async def _answer(self) -> None:
        await asyncio.sleep(1000.0 if self.silent else self.latency)

    async def status(self) -> BrainStatus:
        count = int((self.loop.time() - self.counter_from) * self.rate_hz)
        await self._answer()
        return BrainStatus(count, self.paused, self.rate_hz)

    async def identity(self) -> tuple[Any, Any]:
        await self._answer()
        return (self.session, self.genome_num, self.timestamp), self.geometry

    async def area(self, area_id: str) -> AreaInfo | None:  # noqa: ARG002
        await self._answer()
        return self.area_info

    async def send(self, payload: dict[str, Any], potential: float | None) -> dict[str, Any]:
        self.calls.append((self.loop.time(), payload, potential))
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await self._answer()
        finally:
            self.in_flight -= 1
        return {"success": True, "applied_potential": potential}


def _entries(offsets: list[int]) -> list[Entry]:
    return [Entry(offset, {AREA: [[i, 0, 0]]}) for i, offset in enumerate(offsets)]


async def _run_case(loop: FakeClockLoop, case: dict[str, Any]) -> None:
    feagi = FakeFeagi(loop, case["rate_hz"], case["motor_area"])
    stimuli = StimulusLoop(feagi, clock=loop.time, wall=loop.time, auto_beat=False)
    expect = case["expect"]
    beating = True

    async def owner() -> None:
        while beating:
            stimuli.beat()
            await asyncio.sleep(0.1)

    add = stimuli.add(
        _entries(case["offsets"]),
        period=case["period"],
        repeats=case["repeats"],
        start_offset=case["start_offset"],
    )
    if expect.get("refused"):
        with pytest.raises(StimulusRefused):
            await add
        assert not feagi.calls
        return
    stimulus = await add
    started = loop.now
    owner_task = loop.create_task(owner())
    reference: list[float] = []

    def apply(event: dict[str, Any]) -> None:
        nonlocal beating
        reference.append(loop.now)
        kind = event["kind"]
        if kind == "answers_take":
            feagi.latency = event["seconds"]
        elif kind == "cancel":
            stimuli.cancel()
        elif kind == "owner_stops_beating":
            beating = False
        elif kind == "feagi_silent":
            feagi.silent = True
        elif kind == "pause":
            feagi.paused = True
        elif kind == "area_deleted":
            feagi.area_info, feagi.geometry = None, 2
        elif kind == "area_resized":
            feagi.area_info, feagi.geometry = AreaInfo((4, 4, 4), case["motor_area"]), 2
        elif kind == "brain_replaced":
            feagi.genome_num, feagi.geometry, feagi.counter_from = 2, 2, loop.now
        elif kind == "loop_stands_still":
            loop.now += event["seconds"]
            reference[-1] = loop.now
        else:
            raise AssertionError(f"unknown event {kind}")

    for event in case["events"]:
        loop.call_at(started + event["at_s"], apply, event)
    while stimulus.ended is None:
        await asyncio.sleep(0.01)
    sent_at_end = len(feagi.calls)
    await asyncio.sleep(1.0)
    beating = False
    await owner_task
    await stimuli.close()
    _check(case, feagi, stimulus, started, reference, sent_at_end)


def _check(
    case: dict[str, Any],
    feagi: FakeFeagi,
    stimulus: Stimulus,
    started: float,
    reference: list[float],
    sent_at_end: int,
) -> None:
    expect = case["expect"]
    assert len(feagi.calls) == sent_at_end == stimulus.calls_sent
    allowed = {
        "deadline_or_finished": {"deadline", "finished"},
        "owner_silent_or_clock_jump": {"owner_silent", "stood_still"},
    }.get(expect["ended"], {expect["ended"]})
    assert stimulus.ended in allowed
    assert stimulus.ended_at is not None
    if expect.get("calls") is not None:
        assert len(feagi.calls) == expect["calls"]
    if "max_calls" in expect:
        assert len(feagi.calls) <= expect["max_calls"]
    if "end_within_s" in expect:
        assert stimulus.ended_at - reference[0] <= expect["end_within_s"]
    if "max_duration_s" in expect:
        assert stimulus.ended_at - started <= expect["max_duration_s"]
    if "first_call_after_s" in expect:
        assert feagi.calls[0][0] - started >= expect["first_call_after_s"]
    if "max_calls_in_flight" in expect:
        assert feagi.max_in_flight <= expect["max_calls_in_flight"]
    if any(e["kind"] == "loop_stands_still" for e in case["events"]):
        assert all(at < reference[0] - 4 for at, _, _ in feagi.calls)


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_shared_case(loop: FakeClockLoop, case: dict[str, Any]) -> None:
    loop.run_until_complete(_run_case(loop, case))


async def _until_ended(stimuli: StimulusLoop) -> None:
    while stimuli.active():
        await asyncio.sleep(0.01)


def test_stimuli_due_in_one_burst_share_a_call_per_potential(loop: FakeClockLoop) -> None:
    async def run() -> None:
        feagi = FakeFeagi(loop, 50)
        stimuli = StimulusLoop(feagi, clock=loop.time, wall=loop.time)
        # The first is added one burst period ahead of the others, so it waits one longer.
        first = await stimuli.add(
            [Entry(0, {AREA: [[0, 0, 0]]})], period=1, repeats=3, start_offset=2
        )
        second = await stimuli.add(
            [Entry(0, {AREA: [[1, 0, 0]]})], period=1, repeats=3, start_offset=1
        )
        third = await stimuli.add(
            [Entry(0, {AREA: [[2, 0, 0]]}, 40.0)], period=1, repeats=3, start_offset=1
        )
        await _until_ended(stimuli)
        plain = [c for c in feagi.calls if c[2] is None]
        assert [c[1] for c in plain] == [{AREA: [[0, 0, 0], [1, 0, 0]]}] * 3
        assert len(feagi.calls) == 6 and feagi.max_in_flight == 1
        assert [s.calls_sent for s in (first, second, third)] == [3, 3, 3]
        assert [s.triggers_left for s in (first, second, third)] == [0, 0, 0]
        await stimuli.close()

    loop.run_until_complete(run())


def test_the_brains_real_rate_slows_the_calls(loop: FakeClockLoop) -> None:
    async def run() -> None:
        feagi = FakeFeagi(loop, 50)
        stimuli = StimulusLoop(feagi, clock=loop.time, wall=loop.time)
        await stimuli.add([Entry(0, {AREA: [[0, 0, 0]]})], period=1, duration_s=10)
        # The brain keeps its set rate of 50 Hz but only reaches 25 Hz.
        real = feagi.status

        async def slow_status() -> BrainStatus:
            status = await real()
            return BrainStatus(status.burst_count // 2, False, 50)

        feagi.status = slow_status  # type: ignore[method-assign]
        await asyncio.sleep(6)
        late = [at for at, _, _ in feagi.calls if at > 4]
        assert (late[-1] - late[0]) / (len(late) - 1) == pytest.approx(0.04, rel=0.05)
        await stimuli.close()

    loop.run_until_complete(run())


def test_renew_replaces_what_was_left(loop: FakeClockLoop) -> None:
    async def run() -> None:
        feagi = FakeFeagi(loop, 50)
        stimuli = StimulusLoop(feagi, clock=loop.time, wall=loop.time)
        stimulus = await stimuli.add([Entry(0, {AREA: [[0, 0, 0]]})], period=1, repeats=100)
        await asyncio.sleep(0.5)
        sent = stimulus.calls_sent
        stimuli.renew(stimulus, 0.2)
        stimuli.renew(stimulus, 0.2)
        assert stimulus.triggers_left == 10
        await _until_ended(stimuli)
        assert stimulus.ended == "finished" and stimulus.calls_sent == sent + 10
        await stimuli.close()

    loop.run_until_complete(run())


def test_a_paused_brain_takes_no_new_stimulus(loop: FakeClockLoop) -> None:
    async def run() -> None:
        feagi = FakeFeagi(loop, 50)
        feagi.paused = True
        stimuli = StimulusLoop(feagi, clock=loop.time, wall=loop.time)
        with pytest.raises(StimulusRefused, match="paused"):
            await stimuli.add([Entry(0, {AREA: [[0, 0, 0]]})])
        feagi.paused, feagi.area_info = False, None
        with pytest.raises(StimulusRefused, match="no cortical area"):
            await stimuli.add([Entry(0, {AREA: [[0, 0, 0]]})])
        feagi.area_info = AreaInfo((1, 1, 1), False)
        with pytest.raises(StimulusRefused, match="outside area"):
            await stimuli.add([Entry(0, {AREA: [[1, 0, 0]]})])
        assert not feagi.calls and not stimuli.all()

    loop.run_until_complete(run())


def _hold(x: int = 0) -> list[Entry]:
    return [Entry(0, {AREA: [[x, 0, 0]]})]


def _fake_loop(loop: FakeClockLoop, hz: float = 50) -> tuple[FakeFeagi, StimulusLoop]:
    feagi = FakeFeagi(loop, hz)
    return feagi, StimulusLoop(feagi, clock=loop.time, wall=loop.time)


async def test_ten_thousand_voxels_go_out_on_time() -> None:
    # On the real clock: the fake one does not move while the loop computes.
    running = asyncio.get_running_loop()
    feagi = FakeFeagi(running, 50)  # type: ignore[arg-type]
    feagi.area_info = AreaInfo((100, 100, 1), False)
    stimuli = StimulusLoop(feagi)
    voxels = [[x, y, 0] for x in range(100) for y in range(100)]
    stimulus = await stimuli.add([Entry(0, {AREA: voxels + voxels[:5]})], period=1, repeats=10)
    async with asyncio.timeout(20):
        await _until_ended(stimuli)
    assert (stimulus.ended, len(feagi.calls)) == ("finished", 10)
    assert len(feagi.calls[0][1][AREA]) == 10_000
    await stimuli.close()


@pytest.mark.parametrize("how", ["all", "label", "close"])
def test_a_cancel_or_close_stops_a_stimulus_still_starting(loop: FakeClockLoop, how: str) -> None:
    async def run() -> None:
        feagi, stimuli = _fake_loop(loop)
        feagi.latency = 0.05
        starting = loop.create_task(stimuli.add(_hold(), period=1, repeats=50, label="g"))
        await asyncio.sleep(0.01)
        if how == "all":
            stimuli.cancel()
        elif how == "label":
            stimuli.cancel_label("g")
        else:
            await stimuli.close()
        with pytest.raises(StimulusRefused):
            await starting
        if how == "close":
            with pytest.raises(StimulusRefused, match="shutting down"):
                await stimuli.add(_hold())
        await asyncio.sleep(0.5)
        assert not feagi.calls and not stimuli.all()
        await stimuli.close()

    loop.run_until_complete(run())


def _slow_old_reading(feagi: FakeFeagi) -> None:
    """The next identity and status readings answer late, with what held before."""
    identity, status = feagi.identity, feagi.status
    late = {"identity": True, "status": True}

    async def old_identity() -> tuple[Any, Any]:
        if not late["identity"]:
            return await identity()
        late["identity"] = False
        before = ((feagi.session, feagi.genome_num, feagi.timestamp), feagi.geometry)
        await asyncio.sleep(0.2)
        return before

    async def old_status() -> BrainStatus:
        if not late["status"]:
            return await status()
        late["status"] = False
        before = BrainStatus(100_000, False, feagi.rate_hz)
        await asyncio.sleep(0.2)
        return before

    feagi.identity, feagi.status = old_identity, old_status  # type: ignore[method-assign]


def test_a_reading_begun_before_a_stimulus_does_not_end_it(loop: FakeClockLoop) -> None:
    async def run() -> None:
        feagi, stimuli = _fake_loop(loop)
        first = await stimuli.add(_hold(), period=1, repeats=200)
        await asyncio.sleep(0.3)
        _slow_old_reading(feagi)
        await asyncio.sleep(0.3)  # the old reading is now on its way
        feagi.genome_num, feagi.counter_from = 2, loop.now
        second = await stimuli.add(_hold(1), period=1, repeats=40)
        assert first.ended == "brain_changed"  # ended by the start itself
        await _until_ended(stimuli)
        assert second.ended == "finished"
        await stimuli.close()

    loop.run_until_complete(run())


@pytest.mark.parametrize("signal", ["session", "genome_num", "timestamp"])
def test_each_sign_of_another_brain_ends_a_stimulus(loop: FakeClockLoop, signal: str) -> None:
    async def run() -> None:
        feagi, stimuli = _fake_loop(loop)
        stimulus = await stimuli.add(_hold(), period=1, repeats=500)
        await asyncio.sleep(1)
        setattr(feagi, signal, 2)
        await _until_ended(stimuli)
        assert stimulus.ended == "brain_changed" and loop.now <= 1.6
        await stimuli.close()

    loop.run_until_complete(run())


def test_a_count_that_goes_back_is_not_another_brain(loop: FakeClockLoop) -> None:
    async def run() -> None:
        feagi, stimuli = _fake_loop(loop)
        first = await stimuli.add(_hold(), period=1, repeats=100)
        await asyncio.sleep(1)
        feagi.counter_from = loop.now  # as a late reading looks
        second = await stimuli.add(_hold(1), period=1, repeats=20)
        await _until_ended(stimuli)
        assert (first.ended, second.ended) == ("finished", "finished")
        await stimuli.close()

    loop.run_until_complete(run())


@pytest.mark.parametrize("reading", ["status", "identity"])
def test_one_slow_reading_ends_nothing(loop: FakeClockLoop, reading: str) -> None:
    async def run() -> None:
        feagi, stimuli = _fake_loop(loop)
        stimulus = await stimuli.add(_hold(), period=1, repeats=150)
        real = getattr(feagi, reading)
        count = [0]

        async def once_slow() -> Any:
            count[0] += 1
            # One reading takes 0.3 s; the next is fast, but not instant.
            await asyncio.sleep({3: 0.3, 4: 0.04}.get(count[0], 0.0))
            return await real()

        setattr(feagi, reading, once_slow)
        await _until_ended(stimuli)
        assert count[0] > 3 and stimulus.ended == "finished"
        await stimuli.close()

    loop.run_until_complete(run())


def _failing_sends(feagi: FakeFeagi, failing: set[int]) -> None:
    send = feagi.send
    count = [0]

    async def flaky(payload: dict[str, Any], potential: float | None) -> dict[str, Any]:
        count[0] += 1
        answer = await send(payload, potential)
        if count[0] in failing:
            raise RuntimeError("HTTP 500")
        return answer

    feagi.send = flaky  # type: ignore[method-assign]


@pytest.mark.parametrize(
    ("failing", "ended", "calls"), [({1}, "finished", 3), ({1, 2}, "feagi_lost", 2)]
)
def test_only_a_second_failed_call_ends_everything(
    loop: FakeClockLoop, failing: set[int], ended: str, calls: int
) -> None:
    async def run() -> None:
        feagi, stimuli = _fake_loop(loop)
        _failing_sends(feagi, failing)
        stimulus = await stimuli.add(_hold(), period=100, repeats=3)  # one call every 2 s
        await _until_ended(stimuli)
        assert (stimulus.ended, len(feagi.calls)) == (ended, calls)
        await stimuli.close()

    loop.run_until_complete(run())


@pytest.mark.parametrize("reading", ["status", "identity"])
def test_answered_calls_do_not_replace_a_missing_reading(loop: FakeClockLoop, reading: str) -> None:
    async def run() -> None:
        feagi, stimuli = _fake_loop(loop)
        stimulus = await stimuli.add(_hold(), period=1, repeats=500)
        await asyncio.sleep(1)

        async def silent() -> Any:
            await asyncio.sleep(1000)

        setattr(feagi, reading, silent)
        await _until_ended(stimuli)
        assert stimulus.ended == "feagi_lost" and loop.now <= 1.6
        await stimuli.close()

    loop.run_until_complete(run())


@pytest.mark.parametrize("potential", [0.001, 40.1, 100_000.1])
def test_a_32_bit_echo_of_the_potential_is_the_potential(
    loop: FakeClockLoop, potential: float
) -> None:
    async def run() -> None:
        feagi, stimuli = _fake_loop(loop)
        send = feagi.send

        async def as_f32(payload: dict[str, Any], value: float | None) -> dict[str, Any]:
            await send(payload, value)
            echo = struct.unpack("f", struct.pack("f", value))[0]
            return {"success": True, "applied_potential": echo}

        feagi.send = as_f32  # type: ignore[method-assign]
        stimulus = await stimuli.add(
            [Entry(0, {AREA: [[0, 0, 0]]}, potential)], period=1, repeats=5
        )
        await _until_ended(stimuli)
        assert stimulus.ended == "finished"
        await stimuli.close()

    loop.run_until_complete(run())


def test_calls_failing_for_less_than_half_a_second_end_nothing(loop: FakeClockLoop) -> None:
    async def run() -> None:
        feagi, stimuli = _fake_loop(loop)
        _failing_sends(feagi, set(range(1, 16)))  # 0.3 s of refused calls
        stimulus = await stimuli.add(_hold(), period=1, repeats=60)
        await _until_ended(stimuli)
        assert (stimulus.ended, stimulus.calls_failed) == ("finished", 15)
        await stimuli.close()

    loop.run_until_complete(run())


def test_calls_refused_by_another_brain_say_brain_changed(loop: FakeClockLoop) -> None:
    async def run() -> None:
        feagi, stimuli = _fake_loop(loop)
        stimulus = await stimuli.add(_hold(), period=1, repeats=500)
        await asyncio.sleep(1.01)
        # A load refuses calls at once, before the next reading is due.
        feagi.genome_num = 2
        _failing_sends(feagi, set(range(1, 100)))
        await _until_ended(stimuli)
        assert stimulus.ended == "brain_changed"
        await stimuli.close()

    loop.run_until_complete(run())


@pytest.mark.parametrize(
    ("refusal", "ended"),
    [
        (
            {
                "failed_areas": ["mem"],
                "error": "Cortical area mem is a memory area, which can't be stimulated.",
            },
            "Cortical area mem is a memory area, which can't be stimulated",
        ),
        (
            {"failed_areas": ["mem"], "error": "Cortical area mem does not exist."},
            "area_changed",
        ),
    ],
)
def test_a_refused_area_ends_only_its_stimuli(
    loop: FakeClockLoop, refusal: dict[str, Any], ended: str
) -> None:
    async def run() -> None:
        feagi, stimuli = _fake_loop(loop)
        real = feagi.send

        async def send(payload: dict[str, Any], potential: float | None) -> dict[str, Any]:
            answer = await real(payload, potential)
            return {**answer, "success": False, **refusal} if "mem" in payload else answer

        feagi.send = send  # type: ignore[method-assign]
        good = await stimuli.add(_hold(), period=1, repeats=20)
        bad = await stimuli.add([Entry(0, {"mem": [[0, 0, 0]]})], period=1, repeats=20)
        await _until_ended(stimuli)
        assert (good.ended, good.calls_sent) == ("finished", 20)
        assert (bad.ended, bad.calls_sent, bad.refused) == (ended, 1, True)
        await stimuli.close()

    loop.run_until_complete(run())


def test_voxels_feagi_did_not_find_are_the_resized_case(loop: FakeClockLoop) -> None:
    async def run() -> None:
        feagi, stimuli = _fake_loop(loop)

        async def send(payload: dict[str, Any], potential: float | None) -> dict[str, Any]:  # noqa: ARG001
            if [6, 0, 0] not in payload[AREA]:
                return {"success": True}
            feagi.area_info = AreaInfo((4, 8, 8), False)  # resized under the call
            return {"success": False, "coordinates_not_found": 1, "error": "Voxels: 1."}

        feagi.send = send  # type: ignore[method-assign]
        fits = await stimuli.add(_hold(1), period=1, repeats=1)
        gone = await stimuli.add(_hold(6), period=1, repeats=20)
        await _until_ended(stimuli)
        assert (fits.ended, gone.ended) == ("finished", "area_changed")
        await stimuli.close()

    loop.run_until_complete(run())
