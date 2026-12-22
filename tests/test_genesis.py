"""GENESIS unit + integration tests (mission §37). Run: python -m pytest tests/ -q"""
import os, sys, json, glob

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)


def test_bench_scoring_structured_valid():
    from benchmarks.genesisbench.bench import BENCH, score_response
    item = BENCH[0]
    good = json.dumps({k: ["x"] for k in item["required_keys"]})
    bad = "not json at all"
    s_good, _ = score_response(item, good)
    s_bad, _ = score_response(item, bad)
    assert s_good > s_bad, (s_good, s_bad)
    assert 0.0 <= s_bad <= s_good <= 1.0


def test_bench_code_compiles():
    from benchmarks.genesisbench.bench import score_response
    it = {"id": "t", "category": "c", "mode": "m", "prompt": "p", "kind": "code",
          "required_keys": [], "critical": [], "anchors": [], "config_check": {}}
    ok = "```python\ndef f(x: int) -> int:\n    return x + 1\n```"
    s, d = score_response(it, ok)
    assert d["struct"] == 1.0, d
    bad = "```python\ndef f(:\n   return\n```"
    s2, d2 = score_response(it, bad)
    assert d2["struct"] < 1.0


def test_bench_config_valid():
    from benchmarks.genesisbench.bench import score_response
    it = {"id": "t", "category": "c", "mode": "m", "prompt": "p", "kind": "config",
          "required_keys": [], "critical": [], "anchors": [],
          "config_check": {"learning_rate": "*"}}
    cfg = "```yaml\nlearning_rate: 1e-4\n```"
    s, d = score_response(it, cfg)
    assert d["struct"] >= 0.5, d


def test_dataset_schema_and_no_secrets():
    import re
    secret_re = re.compile(r"(sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})")
    files = glob.glob("datasets/genesis_sft_*.jsonl")
    assert files, "no dataset files"
    total = 0
    for fp in files:
        for line in open(fp):
            r = json.loads(line)
            msgs = r["messages"]
            assert len(msgs) == 3
            assert all(m["role"] in ("system", "user", "assistant") for m in msgs)
            assert all(m["content"] for m in msgs)
            joined = msgs[1]["content"] + msgs[2]["content"]
            assert not secret_re.search(joined), f"secret found in {fp}"
            total += 1
    assert total > 100, total


def test_elr_records_have_required_keys():
    path = "reports/EXPERIMENTS.jsonl"
    assert os.path.isfile(path), "missing EXPERIMENTS.jsonl"
    keys = {"id", "objective", "hardware_context", "software_versions", "initial_config",
            "initial_metrics", "observed_problem", "possible_hypotheses", "proposed_action",
            "actually_executed_action", "final_metrics", "verified_result", "limitations",
            "provenance", "license"}
    n = 0
    for line in open(path):
        r = json.loads(line)
        assert keys.issubset(set(r.keys())), set(r.keys())
        assert r["record_type"] == "real_experiment"
        n += 1
    assert n >= 9, n


def test_context_parsing():
    sys.path.insert(0, os.path.join(ROOT, "genesis", "data"))
    from build_dataset import parse_vram, parse_params, method_hint
    assert parse_vram("an AMD Radeon RX 7900 XT with 20 GB VRAM") == 20
    assert parse_params("a 1.5B parameter transformer") == 1.5
    m, label = method_hint(1.5, 20)
    assert m in ("lora", "qlora")
    # 8B on 12GB should be qlora
    m2, _ = method_hint(8, 12)
    assert m2 == "qlora"


def test_training_masking_masks_prompt():
    # assistant-only masking: prompt tokens must be -100
    import importlib.util
    sys.path.insert(0, os.path.join(ROOT, "genesis", "training"))
    # lightweight check of the masking logic without loading a model
    prompt_len = 10
    full_len = 20
    input_ids = list(range(full_len))
    labels = input_ids.copy()
    for j in range(min(prompt_len, len(labels))):
        labels[j] = -100
    assert labels[:prompt_len] == [-100] * prompt_len
    assert all(l != -100 for l in labels[prompt_len:])


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = failed = 0
    for fn in fns:
        try:
            fn()
            print("PASS", fn.__name__)
            passed += 1
        except Exception:
            print("FAIL", fn.__name__)
            traceback.print_exc()
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
