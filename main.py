from __future__ import annotations

from pathlib import Path

try:
    from cil.assistant import CILAssistant
except ImportError:
    from assistant import CILAssistant


def main() -> None:
    knowledge_dir = Path(__file__).resolve().parent / "knowledge"
    assistant = CILAssistant(knowledge_dir=knowledge_dir)

    print("CIL 已启动，输入你的问题，输入 exit 退出。")
    while True:
        user_input = input("\n你: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "clear":
            assistant.clear_history()
            print("CIL: 已清空当前会话记忆。")
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            print("CIL: 再见！")
            break

        try:
            answer = assistant.ask(user_input)
            print(f"CIL: {answer}")
        except Exception as exc:
            print(f"CIL: 处理失败 - {exc}")


if __name__ == "__main__":
    main()
