"""Live driven over MCP: freefall_run_task with live.

A driver such as an agent over MCP has no microphone and no bubble on the
screen. Its task goes to the Live model as a typed turn and is tracked like
any task: task_status and tasks carry the turn's log (transcripts, tool calls
with results, delegate notes), and freefall_stop ends Live.
"""

import asyncio

import pytest
from mcp.shared.memory import create_connected_server_and_client_session
from test_live import local_session as live_session

from freefall.live.agent import LOG_LIMIT, live_prompt
from freefall.live.base import LiveEvent
from freefall.mcp import build


def local_session():
    """A session as a connected client's (no screen capture of its own)."""
    s, seen = live_session()
    s.local = False
    return s, seen


async def live_task(s, text="open example.com", **args):
    return await s.call("run_task", text=text, live=True, **args)


async def until_done(s, task_id, timeout=2.0):
    async with asyncio.timeout(timeout):
        while True:
            d = await s.call("task_status", id=task_id)
            if d["state"] == "done":
                return d
            await asyncio.sleep(0.01)


async def live_on(s):
    """Live on, its first task answered: the session is free for the next."""
    await until_done(s, (await live_task(s, text="warm up"))["task_id"])
    return s.live


def quiet(agent):
    """The model takes the typed turn and says nothing yet."""

    async def send_text(text):
        return None

    agent.backend.send_text = send_text


def test_a_live_task_starts_live_and_completes_with_its_log():
    async def run():
        s, _ = local_session()
        try:
            started = await live_task(s, text="  open example.com  ")
            done = await until_done(s, started["task_id"])
            listed = await s.call("tasks")
            return started, done, listed, s.live is not None
        finally:
            await s.call("stop")

    started, done, listed, on = asyncio.run(run())
    assert on and started["title"] == "open example.com" and started["outcome"] is None
    assert started["state"] == "active" and started["live"]["provider"] == "fake:fixture"
    assert done["outcome"] == "completed" and not done["live"]["busy"]
    kinds = [(e["kind"], e.get("text")) for e in done["live"]["events"]]
    assert kinds[0] == ("user", "open example.com")
    assert ("agent", "ok") in kinds  # the fake model answers every text turn "ok"
    assert kinds[-1][0] == "end"
    assert listed[-1]["task_id"] == started["task_id"] and len(listed[-1]["live"]["events"]) <= 3


def test_the_task_stays_busy_while_a_tool_runs_and_until_the_model_answers():
    async def run():
        s, _ = local_session()
        agent = await live_on(s)
        quiet(agent)
        try:
            task_id = (await live_task(s, text="say hello"))["task_id"]
            await agent.backend.q.put(LiveEvent("tool_call", call_id="c1", name="say", args={"text": "hello"}))
            await agent.backend.q.put(LiveEvent("turn_complete"))
            async with asyncio.timeout(2):
                while not any(e["kind"] == "tool" for e in agent.log):
                    await asyncio.sleep(0.01)
            busy = await s.call("task_status", id=task_id)
            await agent.backend.q.put(LiveEvent("transcript_out", text="said it"))
            await agent.backend.q.put(LiveEvent("turn_complete"))
            return busy, await until_done(s, task_id)
        finally:
            await s.call("stop")

    busy, done = asyncio.run(run())
    assert busy["state"] == "active" and busy["outcome"] is None and busy["live"]["busy"]
    tool = next(e for e in done["live"]["events"] if e["kind"] == "tool")
    assert tool["name"] == "say" and tool["ok"] is True and '"ok": true' in tool["result"]
    assert done["outcome"] == "completed" and ("agent", "said it") in [
        (e["kind"], e.get("text")) for e in done["live"]["events"]
    ]


def test_a_second_live_task_waits_for_the_first():
    async def run():
        s, _ = local_session()
        quiet(await live_on(s))
        try:
            first = await live_task(s, text="first")
            with pytest.raises(ValueError, match="busy"):
                await live_task(s, text="second")
            return first, await s.call("tasks")
        finally:
            await s.call("stop")

    first, tasks = asyncio.run(run())
    assert [t["title"] for t in tasks].count("second") == 0 and first["state"] == "active"


def test_stop_ends_live_and_the_running_task_reads_stopped():
    async def run():
        s, _ = local_session()
        quiet(await live_on(s))
        task_id = (await live_task(s, text="wait"))["task_id"]
        first = await s.call("stop")
        second = await s.call("stop")
        return first, second, await s.call("task_status", id=task_id), s.live

    first, second, status, live = asyncio.run(run())
    assert first["stopped"] and "cost_usd" in first["live"]
    assert second == {"stopped": True, "live": None} and live is None
    assert status["outcome"] == "stopped" and not status["live"]["busy"] and not status["live"]["on"]


def test_a_full_duplex_model_refuses_and_live_stays_off():
    async def run():
        s, _ = local_session()
        from freefall.live.agent import LiveAgent

        check = LiveAgent.check_typed

        def duplex(self):
            self.duplex = True
            return check(self)

        LiveAgent.check_typed = duplex
        try:
            with pytest.raises(ValueError, match="typed turns"):
                await live_task(s)
        finally:
            LiveAgent.check_typed = check
        return s.live, await s.call("tasks")

    live, tasks = asyncio.run(run())
    assert live is None and tasks == []


@pytest.mark.parametrize(
    ("args", "match"),
    [
        ({"text": ""}, "needs text"),
        ({"text": "   "}, "needs text"),
        ({"text": "x" * 5000}, "needs text"),
        ({"text": "hi", "decider": "local"}, "decider"),
        ({"text": "hi", "provider": "fake:other"}, "already on"),
    ],
)
def test_bad_live_tasks_are_refused(args, match):
    async def run():
        s, _ = local_session()
        await live_task(s)
        try:
            with pytest.raises(ValueError, match=match):
                await s.call("run_task", live=True, **args)
            return [t["title"] for t in await s.call("tasks")]
        finally:
            await s.call("stop")

    assert asyncio.run(run()) == ["open example.com"]


def test_the_log_keeps_the_newest_entries_and_old_turns_lose_theirs():
    async def run():
        s, _ = local_session()
        first = (await live_task(s, text="first"))["task_id"]
        await until_done(s, first)
        try:
            for i in range(LOG_LIMIT + 5):
                s.live.note("user", text=str(i))
            second = (await live_task(s, text="second"))["task_id"]
            await until_done(s, second)
            return await s.call("task_status", id=first), await s.call("task_status", id=second), len(s.live.log)
        finally:
            await s.call("stop")

    old, new, size = asyncio.run(run())
    assert size == LOG_LIMIT and old["live"]["events"] == [] and old["outcome"] == "completed"
    assert new["live"]["events"][0]["text"] == "second"


def test_the_mcp_tool_passes_live_only_when_asked():
    calls = []

    class Bridge:
        async def call(self, op, **args):
            calls.append((op, args))
            return {"task_id": 1}

        async def close(self):
            return None

    async def run():
        async with create_connected_server_and_client_session(build(Bridge())) as c:
            await c.call_tool("freefall_run_task", {"text": "a"})
            await c.call_tool("freefall_run_task", {"text": "b", "live": True})

    asyncio.run(run())
    assert "live" not in calls[0][1] and calls[1][1]["live"] is True


@pytest.mark.parametrize(
    ("platform", "device", "key"),
    [("macos", "Mac", "cmd+a"), ("windows", "Windows PC", "ctrl+a"), ("linux", "Linux computer", "ctrl+a")],
)
def test_the_live_prompt_names_the_clients_os(platform, device, key):
    text = live_prompt(platform)
    assert f"the user's {device}." in text and f"press {key}" in text and "{" not in text.split("Tools:")[0]


def test_the_live_session_uses_the_clients_platform():
    async def run():
        s, _ = local_session()
        s.platform = "linux"
        seen = []
        from freefall.live.fake import FakeLiveBackend

        connect = FakeLiveBackend.connect

        async def spy(self, system, tools):
            seen.append(system)
            return await connect(self, system, tools)

        FakeLiveBackend.connect = spy
        try:
            await live_task(s)
            await s.call("stop")
        finally:
            FakeLiveBackend.connect = connect
        return seen

    assert "the user's Linux computer." in asyncio.run(run())[0]
