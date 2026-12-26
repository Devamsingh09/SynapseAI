"""Time source for VoiceSession, so tests can control it."""
import asyncio


class LoopClock:
    def now(self) -> float:
        return asyncio.get_running_loop().time() * 1000.0

    def call_later(self, ms: float, fn):
        return asyncio.get_running_loop().call_later(max(0.0, ms) / 1000.0, fn)

    async def wait(self, event: asyncio.Event, ms: float) -> bool:
        try:
            await asyncio.wait_for(event.wait(), max(0.0, ms) / 1000.0)
            return True
        except asyncio.TimeoutError:
            return event.is_set()
