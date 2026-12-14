import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

from unpadded.cli import fit, score
from unpadded.estimators import sig
from unpadded.judge import ChatJudge, judge_file, judge_item


def synth_rows(slope=0.8, n=800, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for k, q in enumerate([-0.5, 0.0, 0.7]):
        for i in range(n):
            x = rng.normal(0, 0.6)
            rows.append({"id": f"q{i}", "model": f"m{k}", "p": float(rng.random() < sig(q + slope * x)),   # hard 0/1 verdicts
                         "len_model": int(500 * np.exp(x)), "len_base": 500,
                         "output_hash": f"h{k}{i}", "order_agree": True})
    return rows


def test_fit_recovers_slope_and_score_ranks():
    r = fit(synth_rows(), n_boot=30)
    assert abs(r["slope"] - 0.8) < 0.15 and r["ci95"][0] < 0.8 < r["ci95"][1]
    res = score(synth_rows(), r["slope"])
    assert [d["model"] for d in res] == ["m2", "m1", "m0"]
    assert all(not d["flags"] for d in res)


def test_score_flags_constant_outputs_and_order_flips():
    rows = synth_rows(n=120)
    for row in rows:
        if row["model"] == "m0":
            row["output_hash"], row["order_agree"] = "same", False
    flags = {d["model"]: d["flags"] for d in score(rows, 0.8)}
    assert any("identical" in f for f in flags["m0"])
    assert any("order" in f for f in flags["m0"])


class PositionBiased:
    """Always prefers whatever is shown first: swapping must cancel it."""
    def prob_a(self, instruction, a, b):
        return 0.9


def test_position_swap_cancels_position_bias():
    rows = judge_item(PositionBiased(), {"id": "q", "instruction": "x", "baseline": "b",
                                         "outputs": {"m": "a"}})
    assert abs(rows[0]["p"] - 0.5) < 1e-9 and rows[0]["order_agree"] is False


def test_chat_judge_against_fake_server(tmp_path):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text = body["messages"][0]["content"]
            # prefers the answer containing "good"
            first_good = text.index("Answer A:") < text.find("good") < text.index("Answer B:")
            lp = [{"token": "A", "logprob": np.log(0.8 if first_good else 0.2)},
                  {"token": "B", "logprob": np.log(0.2 if first_good else 0.8)}]
            out = {"choices": [{"message": {"content": "A"}, "logprobs": {"content": [{"top_logprobs": lp}]}}]}
            self.send_response(200); self.end_headers(); self.wfile.write(json.dumps(out).encode())

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps({"id": "q1", "instruction": "hi", "baseline": "meh",
                                 "outputs": {"good-model": "good answer", "bad-model": "bad"}}) + "\n")
    out = tmp_path / "j.jsonl"
    judge = ChatJudge("fake", base_url=f"http://127.0.0.1:{srv.server_port}/v1", api_key="x")
    assert judge_file(judge, str(items), str(out)) == 2
    assert judge_file(judge, str(items), str(out)) == 0          # resumes, nothing to redo
    rows = {r["model"]: r for r in map(json.loads, out.read_text().splitlines())}
    assert abs(rows["good-model"]["p"] - 0.8) < 1e-6 and abs(rows["bad-model"]["p"] - 0.5) < 1e-6   # neither shown answer is "good"
    srv.shutdown()
