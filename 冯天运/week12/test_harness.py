"""离线回归。模拟接口只监听本机随机端口，不调用真实模型。"""
import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading
import unittest
from unittest.mock import patch

from harness import plan, run, validate
from main import SAMPLE, render


class HarnessTests(unittest.TestCase):
    def execute(self, **kwargs):
        self.events = []
        return asyncio.run(run(SAMPLE, emit=self.events.append, **kwargs))

    def test_dispatch_and_join(self):
        report = self.execute()
        self.assertEqual(report["status"], "ok")
        self.assertEqual([r["task_id"] for r in report["results"]], ["T1", "T2"])
        self.assertEqual([e.split()[0] for e in self.events], ["[派发]"] * 2 + ["[回收]"] * 2)
        for item in report["results"]:
            self.assertIn(item["data"]["evidence"], SAMPLE)

    def test_single_role(self):
        for role in ("quiz", "explain"):
            report = self.execute(task=role)
            self.assertEqual([r["role"] for r in report["results"]], [role])
            self.assertEqual(report["status"], "ok")

    def test_task_limits(self):
        for text, task in [("", "both"), ("a" * 4001, "quiz"), ("材料", "dispatch")]:
            with self.assertRaises(ValueError):
                plan(text, task)

    def test_timeout_keeps_sibling(self):
        report = self.execute(demo_timeout=True)
        self.assertEqual(report["status"], "partial")
        self.assertEqual([r["status"] for r in report["results"]], ["ok", "timeout"])
        self.assertIn("渐进式披露", render(report))
        self.assertNotIn("答案｜", render(report))

    def test_wrong_id_role_fields_and_quote(self):
        task = plan(SAMPLE)[0]
        good = {"task_id": "T1", "role": "explain",
                "data": {"explanation": "按需读取", "evidence": SAMPLE}}
        for change in [{"task_id": "T2"}, {"role": "quiz"}, {"data": {}},
                       {"data": {"explanation": "内容", "evidence": "凭空捏造"}}]:
            with self.assertRaises(ValueError):
                validate(task, {**good, **change})

    def test_model_contexts_and_bad_branch(self):
        requests = []
        both_ready = threading.Barrier(2)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append(body)
                both_ready.wait(timeout=5)
                if "讲解员" in body["messages"][0]["content"]:
                    data = {"explanation": "根据任务加载技能", "evidence": SAMPLE}
                else:
                    data = {"question": "为什么？", "answer": "不可信", "evidence": "错误引文"}
                payload = json.dumps({"message": {"content": json.dumps(data)}}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with patch.dict(os.environ, STUDY_OLLAMA_PORT=str(server.server_port)):
                    report = self.execute(model="mock")
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(len(requests), 2)
        self.assertEqual(len({b["messages"][0]["content"] for b in requests}), 2)
        for body in requests:
            self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
            self.assertEqual(body["messages"][1]["content"], SAMPLE)
            self.assertNotIn("tools", body)
        self.assertEqual(report["status"], "partial")
        self.assertEqual([r["status"] for r in report["results"]], ["ok", "error"])
        self.assertNotIn("不可信", render(report))


if __name__ == "__main__":
    unittest.main(verbosity=2)
