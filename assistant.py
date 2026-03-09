from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI

try:
    from .rag import SimpleKnowledgeBase
    from .tools import calculate
except ImportError:
    from rag import SimpleKnowledgeBase
    from tools import calculate

SYSTEM_PROMPT = """
你是 CIL，一个基于 LangChain 的中文智能助手。
你的职责：
1. 优先理解用户意图。
2. 当问题涉及数据点拟合、线性回归、预测下一个值时，必须调用 calculate 工具。
3. 当问题需要项目背景、系统说明、知识库问答时，先参考提供的 RAG 上下文。
4. 回答要清晰、结构化、简洁。
5. 如果工具已经返回结果，要基于工具结果直接给出最终答案，不要编造额外数值。
""".strip()


def build_assistant(model_name: str = "gpt-4o-mini"):
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("缺少 OPENAI_API_KEY，请先在环境变量或 .env 中配置。")

    base_url = os.getenv("OPENAI_BASE_URL")
    configured_model = os.getenv("OPENAI_MODEL", model_name)
    timeout = float(os.getenv("OPENAI_TIMEOUT", "30"))
    max_retries = int(os.getenv("OPENAI_MAX_RETRIES", "1"))

    llm = ChatOpenAI(
        model=configured_model,
        temperature=0,
        base_url=base_url or None,
        timeout=timeout,
        max_retries=max_retries,
    )
    return llm, llm.bind_tools([calculate])


class CILAssistant:
    def __init__(
        self,
        knowledge_dir: str | Path,
        model_name: str = "gpt-4o-mini",
        max_history_turns: int = 6,
    ) -> None:
        self.knowledge_base = SimpleKnowledgeBase(knowledge_dir)
        self.llm, self.agent = build_assistant(model_name=model_name)
        self.max_history_turns = max_history_turns
        self._session_histories: Dict[str, List[BaseMessage]] = {}

    def _get_history(self, session_id: str) -> List[BaseMessage]:
        return self._session_histories.setdefault(session_id, [])

    def _trim_history(self, session_id: str) -> None:
        history = self._get_history(session_id)
        max_messages = self.max_history_turns * 2
        if len(history) > max_messages:
            self._session_histories[session_id] = history[-max_messages:]

    def clear_history(self, session_id: str = "default") -> None:
        self._session_histories.pop(session_id, None)

    def ask(self, user_input: str, session_id: str = "default") -> str:
        context = self.knowledge_base.format_context(user_input)
        history = self._get_history(session_id)
        messages = [
            SystemMessage(content=SYSTEM_PROMPT + f"\n\n以下是可参考的知识库上下文：\n{context}"),
            *list(history),
            HumanMessage(content=user_input),
        ]

        first_response = self.agent.invoke(messages)
        tool_calls = getattr(first_response, "tool_calls", []) or []

        if tool_calls:
            follow_up_messages = messages + [first_response]
            for tool_call in tool_calls:
                if tool_call["name"] == "calculate":
                    tool_result = calculate.invoke(tool_call["args"])
                    follow_up_messages.append(
                        ToolMessage(
                            content=tool_result,
                            tool_call_id=tool_call["id"],
                            name="calculate",
                        )
                    )

            final_response = self.llm.invoke(follow_up_messages)
            history.extend([
                HumanMessage(content=user_input),
                AIMessage(content=final_response.content),
            ])
            self._trim_history(session_id)
            return final_response.content

        history.extend([
            HumanMessage(content=user_input),
            AIMessage(content=first_response.content),
        ])
        self._trim_history(session_id)
        return first_response.content
