from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from memora.agent.base import MemoraAgent


@dataclass
class ReActStep:
    thought: str
    action: str
    action_input: str
    observation: str
    finish: bool = False


class ReActAgent(MemoraAgent):
    def __init__(
        self,
        provider: Any,
        system_prompt: str = "You are a helpful AI assistant with persistent memory.",
        config: Any = None,
        source: str = "react_agent",
        max_steps: int = 15,
    ):
        super().__init__(config=config, source=source)
        self.provider = provider
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.steps: list[ReActStep] = []

    async def run(
        self,
        task: str,
        tools: dict[str, Callable] | None = None,
    ) -> str:
        await self.observe(f"Task: {task}", importance=0.9)
        tools = tools or {}
        final_answer = ""

        for step_num in range(self.max_steps):
            memory_context = await self.get_context(query=task)
            history_lines = [
                (
                    f"Step {i+1}: Thought: {s.thought}"
                    f"\nAction: {s.action}({s.action_input})"
                    f"\nObservation: {s.observation}"
                )
                for i, s in enumerate(self.steps[-5:])
            ]
            history = "\n".join(history_lines)

            tool_descriptions = "\n".join(
                f"- {name}: {tool.__doc__ or 'No description'}"
                for name, tool in tools.items()
            )

            prompt = f"""{self.system_prompt}

{memory_context}

Recent steps:
{history}

Available tools:
{tool_descriptions}

Current task: {task}

Respond with:
Thought: <your reasoning>
Action: <tool_name or "finish">
Action Input: <input to tool or final answer>"""

            response = await self.provider.generate(prompt)
            thought, action, action_input = self._parse_response(response)

            if action == "finish":
                final_answer = action_input
                await self.act(
                    f"finished task: {task}",
                    f"Answer: {action_input}",
                    importance=0.9,
                )
                self.steps.append(ReActStep(
                    thought=thought, action=action,
                    action_input=action_input, observation="",
                    finish=True,
                ))
                break

            if action in tools:
                try:
                    tool_fn = tools[action]
                    if isinstance(action_input, str):
                        observation = tool_fn(action_input)
                    else:
                        observation = tool_fn(**action_input)
                except Exception as e:
                    observation = f"Error: {e}"
            else:
                observation = f"Unknown tool: {action}"

            await self.think(thought, importance=0.6)
            await self.act(f"{action}({action_input})", observation, importance=0.7)

            self.steps.append(ReActStep(
                thought=thought, action=action,
                action_input=action_input, observation=observation,
            ))
        else:
            final_answer = "Max steps reached without finishing."

        await self.episode_complete()
        return final_answer

    def _parse_response(self, response: str) -> tuple[str, str, str]:
        thought = ""
        action = "finish"
        action_input = response

        for line in response.split("\n"):
            line = line.strip()
            if line.startswith("Thought:") or line.startswith("Thought:"):
                thought = line[len("Thought:"):].strip()
            elif line.startswith("Action:"):
                action = line[len("Action:"):].strip()
            elif line.startswith("Action Input:"):
                action_input = line[len("Action Input:"):].strip()

        return thought, action.lower(), action_input
