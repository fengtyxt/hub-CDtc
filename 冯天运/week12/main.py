"""学习小组入口：派发、回收、组合学习卡。"""
import argparse
import asyncio
import json
from pathlib import Path
import sys

from harness import run

SAMPLE = (
    "渐进式披露：先给模型技能索引，命中任务时才读取完整步骤。"
    "如果每轮都带上所有技能正文，就会增加固定的上下文开销。"
    "例如整理课件时，只加载学习笔记技能，其他技能保留名称和说明。"
)


def render(report):
    lines = [f"\n[汇总] {report['status']}"]
    for item in report["results"]:
        label = "讲解" if item["role"] == "explain" else "自测"
        lines.append(f"\n{item['task_id']} · {label}")
        if item["status"] != "ok":
            lines.append(f"未完成（{item['status']}）：{item['error']}")
            continue
        data = item["data"]
        if item["role"] == "explain":
            lines.append(data["explanation"])
        else:
            lines.extend(["题目｜" + data["question"], "答案｜" + data["answer"]])
        lines.append("依据｜" + data["evidence"])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["both", "explain", "quiz"], default="both")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", help="一段学习材料，最多 4000 字符")
    source.add_argument("--file", type=Path, help="UTF-8 编码的短笔记")
    parser.add_argument("--model", help="本机 Ollama 模型名，默认使用离线规则")
    parser.add_argument("--demo-timeout", action="store_true", help="模拟出题分支超时")
    parser.add_argument("--json", action="store_true", help="只输出结构化结果")
    args = parser.parse_args()
    try:
        material = args.text if args.text is not None else SAMPLE
        if args.file:
            with args.file.open(encoding="utf-8-sig") as f:
                material = f.read(4001)
        if not args.json:
            print("[主任务]", args.task, "·", args.model or "离线规则")
        report = asyncio.run(run(material, args.task, args.model, 250 if args.model else 10,
                                 args.demo_timeout, (lambda line: None) if args.json else print))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2) if args.json else render(report))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
