"""Fire history read page by page, and what a spike recording says about lost bursts."""

from __future__ import annotations

from typing import Any

import httpx

from feagi_mcp.spike_record import LedgerCollector, record_spikes_window
from tests.paged_ledger import PagedLedger, client_on

A = "area_a"
B = "area_b"


def voxels_of(burst: int, count: int = 1) -> list[list[int]]:
    return [[burst, i, 0] for i in range(count)]


def got(payload: dict[str, Any], area: str) -> dict[int, list[list[int]]]:
    return {f["burst"]: f["voxels"] for f in payload["areas"][area]["frames"]}


def ledger(current: int = 40, room: int = 10, sizes: dict[int, int] | None = None) -> PagedLedger:
    """Both areas fire in every burst, one voxel unless ``sizes`` says otherwise for ``A``."""
    fires = {
        A: {n: voxels_of(n, (sizes or {}).get(n, 1)) for n in range(1, current + 1)},
        B: {n: voxels_of(n) for n in range(1, current + 1)},
    }
    return PagedLedger([A, B], current, fires, room=room)


def whole(fake: PagedLedger, area: str, bursts: range) -> dict[int, list[list[int]]]:
    return {n: fake.voxels(area, n) for n in bursts}


async def test_read_larger_than_one_reply_returns_every_burst_held() -> None:
    fake = ledger()
    payload = await fake.client().get_fire_history([A, B], 30)
    assert got(payload, A) == whole(fake, A, range(11, 41))
    assert got(payload, B) == whole(fake, B, range(11, 41))
    assert payload["current_burst"] == 40
    assert "truncated" not in payload and "next_since" not in payload
    assert len(fake.requests) > 1


async def test_bursts_that_pass_while_paging_do_not_extend_the_read() -> None:
    fake = ledger()

    def advance(on: PagedLedger, _page: int) -> None:
        on.current += 3

    fake.after_page = advance
    payload = await fake.client().get_fire_history([A, B], 30)
    assert payload["current_burst"] == 40
    assert list(got(payload, A)) == list(range(11, 41))


async def test_burst_split_over_pages_is_joined() -> None:
    for large in (25, 40):  # in the middle of the read, and the newest one
        fake = ledger(sizes={large: 30})
        payload = await fake.client().get_fire_history([A, B], 30)
        assert got(payload, A) == whole(fake, A, range(11, 41))
        assert got(payload, B) == whole(fake, B, range(11, 41))


async def test_single_burst_split_over_pages_is_joined() -> None:
    fake = ledger(sizes={40: 30})
    payload = await fake.client().get_fire_history([A, B], 1)
    assert got(payload, A) == whole(fake, A, range(40, 41))
    assert got(payload, B) == whole(fake, B, range(40, 41))
    assert int(fake.requests[-1]["skip"]) > 0


async def test_split_burst_of_areas_holding_different_bursts_is_joined() -> None:
    fake = ledger(sizes={})
    fake.fires[B][13] = voxels_of(13, 30)
    fake.oldest[A] = 15  # A holds less than B, and comes before it in the split
    payload = await fake.client().get_fire_history([A, B], 30)
    assert got(payload, A) == whole(fake, A, range(15, 41))
    assert got(payload, B) == whole(fake, B, range(11, 41))


async def test_read_from_burst_zero_skips_none() -> None:
    fake = ledger(current=12, room=1000)  # whole pages, so the next one is stepped to
    payload = await fake.client().get_fire_history([A, B], 5, since=0)
    assert list(got(payload, A)) == list(range(1, 13))


async def test_overwritten_bursts_are_left_out_not_reported_empty() -> None:
    fake = ledger()

    def overwrite(on: PagedLedger, page: int) -> None:
        if page == 1:
            on.oldest[A] = 21

    fake.after_page = overwrite
    payload = await fake.client().get_fire_history([A, B], 30)
    assert got(payload, A) == whole(fake, A, range(21, 41))
    assert got(payload, B) == whole(fake, B, range(11, 41))


async def test_split_burst_overwritten_between_pages_is_dropped() -> None:
    fake = ledger(sizes={25: 30})

    def overwrite(on: PagedLedger, _page: int) -> None:
        if on.requests[-1].get("since") == "25":
            on.oldest[A] = 26

    fake.after_page = overwrite
    payload = await fake.client().get_fire_history([A, B], 30)
    assert 25 not in got(payload, A)  # half of it was read: missing, not a smaller burst
    assert got(payload, B) == whole(fake, B, range(11, 41))
    assert got(payload, A)[26] == fake.voxels(A, 26)


async def test_paging_ends_when_the_server_does_not_move_on() -> None:
    fake = ledger()
    requests: list[str] = []

    def stuck(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        body = fake.reply(dict(request.url.params))
        body["next_since"] = 11
        return httpx.Response(200, json=body)

    payload = await client_on(stuck).get_fire_history([A], 30)
    assert len(requests) == 2  # the newest page and the page from 11, which names itself again
    assert list(got(payload, A))[0] == 11


async def test_older_server_without_paging_fields_is_read_once() -> None:
    fake = ledger()
    requests: list[str] = []

    def old(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        body = fake.reply({"areas": A, "bursts": "3"})
        for key in ("truncated", "next_since", "next_skip"):
            del body[key]
        return httpx.Response(200, json=body)

    payload = await client_on(old).get_fire_history([A], 30, since=5)
    assert len(requests) == 1
    assert list(got(payload, A)) == [38, 39, 40]


async def test_failed_later_page_is_an_error_not_a_short_read() -> None:
    fake = ledger()

    def failing(request: httpx.Request) -> httpx.Response:
        if "since" in request.url.params:
            return httpx.Response(500, text="boom")
        return fake.handler(request)

    payload = await client_on(failing).get_fire_history([A, B], 30)
    assert payload.get("error")
    assert "areas" not in payload


class Running(PagedLedger):
    """The burst counter moves 10 bursts per read of it."""

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/burst_engine/burst_counter":
            self.current += 10
            return httpx.Response(200, json=self.current)
        if request.url.path == "/v1/burst_engine/config":
            return httpx.Response(200, json={"burst_interval_seconds": 0.001})
        return super().handler(request)


async def test_recording_reports_a_burst_lost_in_one_area() -> None:
    fake = Running([A, B], 1000, room=50)

    def lose(on: PagedLedger, _page: int) -> None:
        on.oldest[A] = 1013  # A loses the bursts before this one, B keeps them

    fake.after_page = lose
    result = await record_spikes_window(fake.client(), [A, B], bursts=60)
    assert result["success"] is False
    assert result["gaps"] == list(range(1001, 1013))
    assert result["areas"][A]["bursts_observed"] == 48
    assert result["areas"][B]["bursts_observed"] == 60


async def test_recording_reports_bursts_of_a_failed_last_read() -> None:
    class Failing(Running):
        def handler(self, request: httpx.Request) -> httpx.Response:
            reading = request.url.path.endswith("fire_history") and request.method == "GET"
            if reading and self.requests:
                return httpx.Response(500, text="boom")
            return super().handler(request)

    fake = Failing([A], 1000, room=1000)
    result = await record_spikes_window(fake.client(), [A], bursts=60)
    assert result["success"] is False
    assert result["last_burst"] == 1060
    assert result["gap_count"] == 60


async def test_collector_reads_on_from_the_burst_after_its_last_read() -> None:
    fake = ledger(room=1000)
    collector = LedgerCollector(fake.client(), [A, B], window=30)
    collector.client.get_burst_engine_config = _config  # type: ignore[method-assign]
    assert await collector.start() is None
    fake.current = 50
    fake.fires[A].update({n: voxels_of(n) for n in range(41, 51)})
    assert await collector.read_once()
    assert fake.requests[-1]["since"] == "41"
    assert list(collector.frames[A]) == list(range(11, 51))
    await collector.close()


async def test_stimulus_protocol_reports_a_burst_lost_in_one_area() -> None:
    class Posting(Running):
        def handler(self, request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/v1/agent/manual_stimulation":
                reply = {"success": True, "unique_neuron_ids": 1, "matched_coordinates": 1}
                return httpx.Response(200, json=reply)
            if path == "/v1/burst_engine/burst_counter":
                self.current += 1
                return httpx.Response(200, json=self.current)
            return super().handler(request)

    fake = Posting([A, B], 100, room=1000)

    def lose(on: PagedLedger, _page: int) -> None:
        on.oldest[A] = 104  # after the first read, A has lost all up to burst 103

    fake.after_page = lose
    steps = [{"bursts": 6, "stimuli": [{"area_id": A, "coordinates": [[0, 0, 0]]}]}]
    result = await fake.client().run_stimulus_protocol(steps, [A, B])
    assert result["success"] is True
    assert result["bursts_missed"] == [102, 103]


async def _config() -> dict[str, Any]:
    return {"burst_interval_seconds": 0.001}
