import pytest

from memora import MemoraConfig


@pytest.fixture
def cfg(tmp_path):
    c = MemoraConfig()
    c.sqlite.db_path = str(tmp_path / "test.db")
    c.lancedb.uri = str(tmp_path / "lancedb")
    return c


class TestMemoraAgent:
    @pytest.fixture
    async def agent(self, cfg):
        from memora.agent.base import MemoraAgent
        a = MemoraAgent(config=cfg, source="test")
        yield a
        await a.close()

    async def test_observe_and_remember(self, agent):
        await agent.observe("user likes python", importance=0.8)
        items = await agent.remember(query="python", limit=10)
        assert len(items) >= 1

    async def test_think_and_act(self, agent):
        await agent.think("I should check the weather")
        await agent.act("get_weather", "sunny", importance=0.7)
        ctx = await agent.get_context(limit=10)
        assert "weather" in ctx

    async def test_store_fact(self, agent):
        await agent.store_fact("user", "prefers", "python", importance=0.9)
        ctx = await agent.get_context(query="prefers")
        assert "python" in ctx.lower() or "Python" in ctx

    async def test_episode_complete(self, agent):
        await agent.observe("test observation")
        await agent.think("test thought")
        assert len(agent.get_conversation_history()) == 2
        await agent.episode_complete()
        assert len(agent.get_conversation_history()) == 0

    async def test_estimate_importance(self, agent):
        high = agent._estimate_importance("this is critical and important and must be remembered")
        low = agent._estimate_importance("hello world")
        assert high > low


class TestReActAgent:
    @pytest.fixture
    async def agent(self, cfg):
        from memora.agent.react import ReActAgent
        a = ReActAgent(provider=None, config=cfg, source="test")
        yield a
        await a.close()

    def test_parse_response(self, agent):
        thought, action, inp = agent._parse_response(
            "Thought: I need to search\nAction: search\nAction Input: python"
        )
        assert thought == "I need to search"
        assert action == "search"
        assert inp == "python"

    def test_parse_finish(self, agent):
        thought, action, inp = agent._parse_response("Final answer: 42")
        assert action == "finish"
