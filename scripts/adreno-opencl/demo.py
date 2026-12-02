import argparse
from datetime import datetime
import hashlib
import html
import json
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request


REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT = REPO_ROOT / "build" / "adreno-opencl"
MODEL = "gemma4-mainline-opencl"
MODEL_HASH = "8e30dff3ac4c8434c49a7036fa15564bdbb6044e42bf04550bf1a096ad7e6a52"
OLLAMA_COMMIT = "924cc286cc592f49c481fa84e15fa60dbc75989e"
LLAMA_COMMIT = "f5e6915c28f10330885fcb9243a93ae98d3115ab"
OPTIONS = {
    "num_ctx": 2048,
    "num_predict": 32,
    "num_thread": 6,
    "num_batch": 128,
    "temperature": 0,
    "seed": 1234,
}
CASES = [
    ("arithmetic", "What is 2 + 2? Reply with only the integer.", "4"),
    ("multiplication", "What is 17 times 19? Reply with only the integer.", "323"),
    ("fact", "What is the capital of France? Reply with only the city name.", "Paris"),
    ("context", "The test label is ORCHID-742. What is the test label? Reply with only the label.", "ORCHID-742"),
]


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pe_machine(path):
    with path.open("rb") as source:
        if source.read(2) != b"MZ":
            raise RuntimeError(f"Not a Windows PE binary: {path}")
        source.seek(60)
        header_offset = struct.unpack("<I", source.read(4))[0]
        source.seek(header_offset)
        if source.read(4) != b"PE\x00\x00":
            raise RuntimeError(f"Invalid PE header: {path}")
        return struct.unpack("<H", source.read(2))[0]


def environment(port):
    child_environment = {
        key: value for key, value in os.environ.items()
        if not key.upper().startswith("OLLAMA_")
    }
    child_environment.update(
        OLLAMA_HOST=f"127.0.0.1:{port}",
        OLLAMA_MODELS=str(ROOT / "models"),
        OLLAMA_DEBUG="1",
        OLLAMA_NO_CLOUD="true",
        OLLAMA_NOPRUNE="true",
        OLLAMA_CONTEXT_LENGTH="2048",
        OLLAMA_FLASH_ATTENTION="false",
        OLLAMA_NUM_PARALLEL="1",
    )
    return child_environment


def ensure_free_port(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", port))


def request_api(client, base, path, payload=None, timeout=180):
    request = urllib.request.Request(
        base + path,
        data=None if payload is None else json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    return client.open(request, timeout=timeout)


def api(client, base, path, payload=None, timeout=180):
    with request_api(client, base, path, payload, timeout) as response:
        result = json.load(response)
    if isinstance(result, dict) and "error" in result:
        raise RuntimeError(f"{path}: {result['error']}")
    return result


def chat_payload(messages, stream=False):
    return {
        "model": MODEL,
        "messages": messages,
        "think": False,
        "stream": stream,
        "options": dict(OPTIONS),
        "keep_alive": "5m",
    }


def chat_test(client, base, name, messages, expected, stream=False):
    started = time.monotonic()
    payload = chat_payload(messages, stream)
    print(f"  {name:16} expected={expected!r}", flush=True)
    if stream:
        print("    live stream: ", end="", flush=True)
        frames = []
        chunks = []
        with request_api(client, base, "/api/chat", payload) as response:
            for line in response:
                if not line.strip():
                    continue
                frame = json.loads(line)
                if "error" in frame:
                    raise RuntimeError(frame["error"])
                frames.append(frame)
                chunk = frame.get("message", {}).get("content", "")
                chunks.append(chunk)
                print(chunk, end="", flush=True)
        print(flush=True)
        answer = "".join(chunks).strip()
        terminal_done = bool(frames) and frames[-1].get("done") is True
        response_data = {"frames": frames, "terminal_done": terminal_done}
    else:
        response_data = api(client, base, "/api/chat", payload)
        answer = response_data["message"]["content"].strip()
        terminal_done = response_data.get("done") is True
    passed = answer == expected and terminal_done
    print(f"    {'PASS' if passed else 'FAIL'} answer={answer!r}", flush=True)
    return {
        "test": name,
        "messages": messages,
        "expected": expected,
        "answer": answer,
        "pass": passed,
        "seconds": round(time.monotonic() - started, 3),
        "response": response_data,
    }


def parse_allocations(log):
    allocations = {}
    cache_kind = None
    for line in log.splitlines():
        model_match = re.search(r"load_tensors:\s+OpenCL model buffer size =\s+([\d.]+) MiB", line)
        if model_match:
            allocations = {"model": float(model_match[1])}
            cache_kind = None
        marker = re.search(r"llama_kv_cache_iswa:\s+creating\s+(non-SWA|SWA)\s+KV cache", line)
        if marker:
            cache_kind = marker[1]
        cache_match = re.search(r"llama_kv_cache:\s+OpenCL KV buffer size =\s+([\d.]+) MiB", line)
        if cache_match:
            allocations[f"KV {cache_kind or 'unspecified'}"] = float(cache_match[1])
        compute_match = re.search(r"sched_reserve:\s+OpenCL compute buffer size =\s+([\d.]+) MiB", line)
        if compute_match:
            allocations["compute"] = float(compute_match[1])
    return allocations


def memory_value(value):
    match = re.fullmatch(r"([\d.]+)\s+(B|KiB|MiB|GiB|TiB)", value)
    if not match:
        raise ValueError(f"Unsupported logged memory value: {value}")
    powers = {"B": 0, "KiB": 1, "MiB": 2, "GiB": 3, "TiB": 4}
    return float(match[1]) * 1024 ** powers[match[2]]


def collect_evidence(phase, log):
    lines = log.splitlines()
    phase["evidence"] = [
        line for line in lines
        if any(token in line for token in (
            "initial_count=", 'msg="inference compute"', 'msg="gpu memory"',
            "offloaded ", "OpenCL model buffer size", "creating non-SWA",
            "creating     SWA", "OpenCL KV buffer size", "OpenCL compute buffer size",
            "gpu VRAM free memory converged",
        ))
    ]
    counts = re.findall(r"initial_count=(\d+)", log)
    phase["parent_device_count"] = int(counts[0]) if counts else None
    phase["parent_opencl"] = any(
        'msg="inference compute"' in line and "library=OpenCL" in line and "name=GPUOpenCL" in line
        for line in lines
    )
    phase["parent_cpu_only"] = (
        phase["parent_device_count"] == 0
        and not phase["parent_opencl"]
        and any('msg="inference compute"' in line and "library=cpu" in line for line in lines)
    )
    phase["gpu_scheduler"] = any(
        'msg="gpu memory"' in line and "library=OpenCL" in line for line in lines
    )
    offloads = re.findall(r"offloaded\s+(\d+)/(\d+)\s+layers to GPU", log)
    phase["offload"] = "/".join(offloads[-1]) if offloads else "not found"
    phase["full_offload"] = phase["offload"] == "36/36"
    phase["allocations_mib"] = parse_allocations(log)
    phase["logged_gpu_mib"] = sum(phase["allocations_mib"].values())
    models = phase.get("loaded_models", [])
    phase["reported_gpu_mib"] = models[0]["size_vram"] / 1024**2 if models else None
    phase["missing_gpu_mib"] = (
        phase["logged_gpu_mib"] - phase["reported_gpu_mib"]
        if phase["reported_gpu_mib"] is not None else None
    )
    phase["memory_accounted"] = (
        phase["missing_gpu_mib"] is not None and abs(phase["missing_gpu_mib"]) < 0.1
    )
    phase["recovery_lines"] = [line for line in lines if "gpu VRAM free memory converged" in line]
    phase["memory_recovered"] = False
    if phase["recovery_lines"]:
        recovery = phase["recovery_lines"][-1]
        before = re.search(r'free_before="([^"]+)"', recovery)
        after = re.search(r'free_now="([^"]+)"', recovery)
        if before and after:
            phase["free_before"] = before[1]
            phase["free_after"] = after[1]
            phase["memory_recovered"] = memory_value(after[1]) > memory_value(before[1])


def assertions(phase):
    cache = phase.get("allocations_mib", {})
    native_opencl = any(
        device.get("library") == "OpenCL"
        and device.get("name") == "GPUOpenCL"
        and device.get("index_matches_backend") is True
        and device.get("total_memory", 0) > 0
        for device in phase.get("native_devices", [])
    )
    checks = {
        "actual_36_of_36_gpu_offload": phase.get("full_offload", False),
        "prompt_checks": bool(phase["tests"]) and all(test["pass"] for test in phase["tests"]),
        "both_kv_cache_components": "KV non-SWA" in cache and "KV SWA" in cache,
        "unload_api_done": phase.get("unload", {}).get("done") is True,
        "no_models_after_unload": phase.get("models_after_unload") == [],
        "owned_process_cleanup": phase.get("cleanup_complete", False),
    }
    if phase["variant"] == "before":
        checks.update(
            baseline_native_device_missing=not phase.get("native_devices"),
            baseline_parent_cpu_only=phase.get("parent_cpu_only", False),
            baseline_no_opencl_scheduler=not phase.get("gpu_scheduler", False),
            baseline_12_mib_undercount=(
                phase.get("missing_gpu_mib") is not None
                and abs(phase["missing_gpu_mib"] - 12.0) < 0.1
                and abs(cache.get("KV non-SWA", 0) - 12.0) < 0.1
            ),
        )
    else:
        checks.update(
            native_opencl_device=native_opencl,
            parent_opencl_discovery=phase.get("parent_opencl", False)
            and (phase.get("parent_device_count") or 0) > 0,
            opencl_gpu_scheduler=phase.get("gpu_scheduler", False),
            six_correctness_checks=len(phase["tests"]) == 6,
            exact_gpu_accounting=phase.get("memory_accounted", False),
            gpu_free_memory_recovery=phase.get("memory_recovered", False),
        )
    phase["assertions"] = checks
    phase["pass"] = not phase.get("errors") and all(checks.values())


def stop_owned_process(process):
    if process.poll() is None:
        stopped = subprocess.run(
            ["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
            capture_output=True, text=True, timeout=20,
        )
        if stopped.returncode != 0 and process.poll() is None:
            raise RuntimeError(f"Could not stop owned process {process.pid}: {stopped.stderr or stopped.stdout}")
    process.wait(timeout=10)


def run_phase(phase, output_dir, port, custom_prompt):
    binary = ROOT / phase["binary"]
    child_environment = environment(port)
    log_path = output_dir / f"{phase['variant']}.log"
    phase["log_file"] = log_path.name
    log_path.touch()
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"
    print(f"\n{'=' * 72}\n{phase['variant'].upper()}: {binary.name}\n{'=' * 72}", flush=True)
    probe = subprocess.run(
        [str(binary), "gpu-discover", "--lib-dir", str(ROOT / "lib/ollama")],
        cwd=ROOT, env=child_environment, capture_output=True,
        text=True, encoding="utf-8", errors="replace", timeout=120,
    )
    phase["probe"] = {"exit_code": probe.returncode, "stdout": probe.stdout}
    (output_dir / f"{phase['variant']}-probe.stderr.log").write_text(probe.stderr, encoding="utf-8")
    if probe.returncode:
        raise RuntimeError(f"Native probe failed: {probe.returncode}; inspect probe stderr")
    phase["native_devices"] = json.loads(probe.stdout).get("devices") or []
    print("Native discovery: " + json.dumps(phase["native_devices"]), flush=True)
    ensure_free_port(port)
    with log_path.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(
            [str(binary), "serve"], cwd=ROOT, env=child_environment,
            stdout=output, stderr=output,
        )
        phase["owned_pid"] = process.pid
        ready = False
        try:
            for attempt in range(90):
                if process.poll() is not None:
                    raise RuntimeError(f"Server exited {process.returncode}; see {log_path}")
                try:
                    phase["version"] = api(client, base, "/api/version", timeout=2)
                    ready = True
                    break
                except (OSError, urllib.error.URLError):
                    time.sleep(1)
            if not ready:
                raise RuntimeError("Server readiness timed out")
            print("Server ready. Loading the real Gemma GGUF; no num_gpu override.", flush=True)
            selected_cases = CASES if phase["variant"] == "after" else [CASES[1]]
            for name, prompt, expected in selected_cases:
                phase["tests"].append(chat_test(
                    client, base, name, [{"role": "user", "content": prompt}], expected,
                ))
            if phase["variant"] == "after":
                history = [
                    {"role": "user", "content": "Remember the label ORCHID-742. Reply only ACK."},
                    {"role": "assistant", "content": "ACK"},
                    {"role": "user", "content": "What label did I give you earlier? Reply with only the label."},
                ]
                phase["tests"].append(chat_test(client, base, "history", history, "ORCHID-742"))
                phase["tests"].append(chat_test(
                    client, base, "streaming",
                    [{"role": "user", "content": CASES[1][1]}], "323", stream=True,
                ))
                if custom_prompt:
                    payload = chat_payload([{"role": "user", "content": custom_prompt}])
                    payload["options"]["num_predict"] = 128
                    response = api(client, base, "/api/chat", payload)
                    phase["custom_prompt"] = {"prompt": custom_prompt, "response": response}
                    print(f"  Extra prompt (not a correctness assertion): {custom_prompt}", flush=True)
                    print(f"    {response['message']['content']}", flush=True)
            phase["loaded_models"] = api(client, base, "/api/ps")["models"]
        finally:
            if ready and process.poll() is None:
                try:
                    print("Unloading and observing scheduler memory recovery...", flush=True)
                    phase["unload"] = api(
                        client, base, "/api/generate", {"model": MODEL, "keep_alive": 0}, timeout=30,
                    )
                    deadline = time.monotonic() + (25 if phase["variant"] == "after" else 3)
                    while time.monotonic() < deadline:
                        phase["models_after_unload"] = api(client, base, "/api/ps", timeout=5)["models"]
                        log = log_path.read_text(encoding="utf-8", errors="replace")
                        if not phase["models_after_unload"] and (
                            phase["variant"] == "before" or "gpu VRAM free memory converged" in log
                        ):
                            break
                        time.sleep(0.5)
                except Exception as error:
                    phase["errors"].append(f"Unload/recovery: {error}")
            try:
                stop_owned_process(process)
                phase["cleanup_complete"] = True
            except Exception as error:
                phase["errors"].append(f"Cleanup: {error}")
    collect_evidence(phase, log_path.read_text(encoding="utf-8", errors="replace"))
    assertions(phase)
    print(f"\nParent discovery: count={phase['parent_device_count']}, OpenCL={phase['parent_opencl']}", flush=True)
    print(f"OpenCL scheduler: {phase['gpu_scheduler']}; child offload: {phase['offload']}", flush=True)
    print("GPU allocations (MiB): " + json.dumps(phase["allocations_mib"]), flush=True)
    print(f"Logged={phase['logged_gpu_mib']:.2f}; API={phase['reported_gpu_mib']}; missing={phase['missing_gpu_mib']}", flush=True)
    print(f"Recovery: {phase.get('free_before', 'not recorded')} -> {phase.get('free_after', 'not recorded')}", flush=True)
    for name, passed in phase["assertions"].items():
        print(f"  {'PASS' if passed else 'FAIL'} {name}", flush=True)
    print(
        "EXPECTED BASELINE BUG REPRODUCED" if phase["variant"] == "before" and phase["pass"]
        else "FIXED PATH VERIFIED" if phase["pass"] else "PHASE FAILED",
        flush=True,
    )


def escaped(value):
    return html.escape(str(value), quote=True)


def status_cell(passed, positive, negative):
    return f'<span class="{"good" if passed else "bad"}">{escaped(positive if passed else negative)}</span>'


def render_report(report, output_dir):
    phases = report["phases"]
    cards = []
    for phase in phases:
        baseline = phase["variant"] == "before"
        title = "BEFORE: unmodified mainline" if baseline else "AFTER: patched branch"
        status = (
            "Expected bug reproduced" if baseline and phase.get("pass")
            else "Fixed path verified" if phase.get("pass") else "Experiment failed"
        )
        tests = "".join(
            "<tr>"
            f"<td>{escaped(test['test'])}</td><td><code>{escaped(test['expected'])}</code></td>"
            f"<td><code>{escaped(test['answer'])}</code></td>"
            f"<td>{status_cell(test['pass'], 'PASS', 'FAIL')}</td></tr>"
            for test in phase["tests"]
        )
        allocation_rows = "".join(
            f"<tr><td>{escaped(name)}</td><td>{amount:.2f} MiB</td></tr>"
            for name, amount in phase.get("allocations_mib", {}).items()
        )
        checks = "".join(
            f"<tr><td>{escaped(name)}</td><td>{status_cell(passed, 'PASS', 'FAIL')}</td></tr>"
            for name, passed in phase.get("assertions", {}).items()
        )
        errors = "".join(f"<p class='bad'>{escaped(error)}</p>" for error in phase["errors"])
        discovery = json.dumps(phase.get("native_devices", []), indent=2)
        excerpt = "\n".join(phase.get("evidence", []))
        extra = phase.get("custom_prompt")
        custom_section = ""
        if extra:
            custom_section = (
                "<h3>Additional prompt (not an assertion)</h3>"
                f"<pre>{escaped(extra['prompt'])}</pre>"
                f"<pre>{escaped(extra['response']['message']['content'])}</pre>"
            )
        api_mib = phase.get("reported_gpu_mib")
        api_label = f"{api_mib:.6f} MiB" if api_mib is not None else "not recorded"
        missing = phase.get("missing_gpu_mib")
        missing_label = f"{missing:.6f} MiB" if missing is not None else "not recorded"
        cards.append(f"""
<article>
  <h2>{title}</h2>
  <p class="badge {'good' if phase.get('pass') else 'bad'}">{escaped(status)}</p>
  {errors}
  <dl>
    <dt>Parent device count</dt><dd>{escaped(phase.get('parent_device_count'))}</dd>
    <dt>Parent recognizes OpenCL</dt><dd>{escaped(phase.get('parent_opencl', False))}</dd>
    <dt>OpenCL GPU-aware scheduling</dt><dd>{escaped(phase.get('gpu_scheduler', False))}</dd>
    <dt>Actual child layer offload</dt><dd>{escaped(phase.get('offload', 'not recorded'))}</dd>
    <dt>Loaded models after unload</dt><dd>{escaped(len(phase.get('models_after_unload', [])) if 'models_after_unload' in phase else 'not recorded')}</dd>
    <dt>Free-memory recovery</dt><dd>{escaped(phase.get('free_before', 'not recorded'))} -&gt; {escaped(phase.get('free_after', 'not recorded'))}</dd>
  </dl>
  <h3>Actual native probe JSON</h3><pre>{escaped(discovery)}</pre>
  <h3>Real Gemma answers</h3>
  <table><thead><tr><th>Test</th><th>Expected</th><th>Answer</th><th>Result</th></tr></thead><tbody>{tests}</tbody></table>
  {custom_section}
  <h3>Allocation reconciliation</h3>
  <table><tbody>{allocation_rows}
    <tr><th>Logged GPU total</th><td>{phase.get('logged_gpu_mib', 0):.2f} MiB</td></tr>
    <tr><th>/api/ps GPU total</th><td>{api_label}</td></tr>
    <tr><th>Missing accounting</th><td>{missing_label}</td></tr>
  </tbody></table>
  <h3>Assertions for this experiment</h3><table><tbody>{checks}</tbody></table>
  <details open><summary>Parent and child log evidence</summary><pre>{escaped(excerpt)}</pre></details>
  <p><a href="{escaped(phase['variant'])}.log">Full server log</a> |
     <a href="{escaped(phase['variant'])}-probe.stderr.log">Native probe stderr</a></p>
</article>""")
    overall = "PASS: all selected experiments validated" if report["pass"] else "FAIL: inspect evidence"
    global_errors = "".join(f"<p class='bad'>{escaped(error)}</p>" for error in report["errors"])
    document = f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Gemma 4 E2B: Adreno OpenCL discovery and accounting demo</title>
<style>
:root {{ color-scheme: dark; font-family: Segoe UI, Arial, sans-serif; background: #091321; color: #e8eef7; }}
body {{ max-width: 1540px; margin: auto; padding: 32px; }}
h1 {{ font-size: clamp(24px, 3vw, 40px); margin-bottom: 12px; }}
h2 {{ color: #91c7ff; margin-top: 0; }}
h3 {{ font-size: 17px; margin-top: 28px; }}
p {{ line-height: 1.6; }}
.intro, article {{ background: #111f32; border: 1px solid #2b405b; border-radius: 14px; padding: 24px; }}
.intro {{ margin-bottom: 24px; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 540px), 1fr)); gap: 24px; }}
article {{ min-width: 0; }}
.good {{ color: #79e2ae; }} .bad {{ color: #ffac9e; }}
.badge {{ display: inline-block; background: #1a2c43; border-radius: 6px; padding: 8px 12px; font-weight: 600; }}
dl {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px 16px; }}
dt {{ color: #adc0d8; }} dd {{ margin: 0; overflow-wrap: anywhere; }}
table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
td, th {{ border-bottom: 1px solid #2b405b; text-align: left; padding: 10px 6px; overflow-wrap: anywhere; }}
pre {{ background: #08111e; border-radius: 8px; padding: 14px; overflow: auto; white-space: pre-wrap; overflow-wrap: anywhere; font-size: 12px; line-height: 1.5; }}
code {{ font-family: Consolas, monospace; }}
a {{ color: #91c7ff; }} summary {{ cursor: pointer; margin-top: 20px; }}
footer {{ margin-top: 24px; color: #adc0d8; }}
@media print {{ :root {{ color-scheme: light; }} body {{ padding: 0; }} .grid {{ display: block; }} article {{ margin: 16px 0; break-inside: avoid; }} }}
</style></head>
<body>
<h1>Gemma 4 E2B on Qualcomm Adreno</h1>
<p>Real mainline Ollama -&gt; llama.cpp -&gt; OpenCL -&gt; Adreno inference</p>
<section class="intro">
<strong class="{'good' if report['pass'] else 'bad'}">{overall}</strong>
{global_errors}
<p><strong>The original bug:</strong> Ollama's parent reported CPU-only while its child already used OpenCL.
A correct model answer or nonzero GPU allocation alone did not prove discovery and scheduling worked.</p>
<p><strong>Controlled comparison:</strong> both binaries use the identical ARM64 native payload and exact same GGUF.
The fixed phase must prove parent discovery, GPU-aware scheduling, both KV caches, allocation reconciliation,
and unload/free-memory recovery. A baseline assertion passing means the bug was reproduced, not that the baseline is healthy.</p>
<p>Run time: {escaped(report['started_at'])}. Endpoint: <code>{escaped(report['endpoint'])}</code>.
Model: <code>{MODEL}</code>. No forced <code>num_gpu</code> or <code>use_mmap</code>.</p>
<p>Build source: Ollama <code>{escaped(report['ollama_commit'])}</code>,
branch <code>{escaped(report.get('build', {}).get('source', {}).get('branch', 'unknown'))}</code>;
llama.cpp <code>{escaped(report['llama_cpp_commit'])}</code> ({escaped(report['llama_cpp_ref'])}).
This is a locally patched fork of mainline, not a merged upstream release.
Binary/payload/model SHA256 values are in <a href="results.json">results.json</a>.</p>
</section>
<main class="grid">{''.join(cards)}</main>
<footer>Generated from this run's native probes, HTTP responses, and subprocess logs; no replay or simulated results.
Six prompt checks are smoke tests, not exhaustive numerical equivalence. Single-model text inference only.
Multi-GPU, concurrent placement, multimodal processing, and other drivers are not verified.
The backend's existing discrete-device classification is preserved.</footer>
</body></html>"""
    (output_dir / "report.html").write_text(document, encoding="utf-8")


def preflight(report, port, fixed_only):
    if os.name != "nt":
        raise RuntimeError("This packaged demo targets Windows ARM64")
    ensure_free_port(port)
    metadata_path = ROOT / "build-info.json"
    if not metadata_path.is_file():
        raise RuntimeError("Missing build-info.json; run scripts/adreno-opencl/build.ps1 first")
    report["build"] = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    report["ollama_commit"] = report["build"]["source"]["commit"]
    report["llama_cpp_commit"] = report["build"]["native"]["commit"]
    report["llama_cpp_ref"] = report["build"]["native"]["ref"]
    binaries = ["ollama-opencl.exe"]
    if not fixed_only:
        binaries.append("ollama-upstream.exe")
    native_files = list((ROOT / "lib/ollama").glob("*.dll"))
    native_files += list((ROOT / "lib/ollama").glob("*.exe"))
    runtime_files = [ROOT / name for name in (
        "libc++.dll", "libomp.dll", "libunwind.dll", "libwinpthread-1.dll",
    )]
    required = [ROOT / name for name in binaries] + native_files + runtime_files
    if not (ROOT / "lib/ollama/ggml-opencl.dll").is_file():
        raise RuntimeError("Missing native OpenCL payload")
    if not (ROOT / "lib/ollama/llama-server.exe").is_file():
        raise RuntimeError("Missing native llama-server")
    print("Checking ARM64 binaries, runtime dependencies, and exact GGUF identity...", flush=True)
    report["artifacts"] = {}
    for path in required:
        if not path.is_file():
            raise RuntimeError(f"Missing package file: {path}")
        machine = pe_machine(path)
        if machine != 0xAA64:
            raise RuntimeError(f"Architecture mismatch: {path.name} machine={machine:#x}, expected ARM64")
        report["artifacts"][str(path.relative_to(ROOT))] = {
            "machine": "ARM64", "sha256": file_hash(path), "bytes": path.stat().st_size,
        }
        if path.name in binaries:
            expected = report["build"].get("binaries", {}).get(path.name, {}).get("sha256")
            actual = report["artifacts"][str(path.relative_to(ROOT))]["sha256"]
            if expected != actual:
                raise RuntimeError(f"Build provenance does not match {path.name}; rebuild the package")
    store = ROOT / "models"
    manifests = [
        path for directory in ("manifests-v2", "manifests")
        for path in (store / directory).rglob("latest")
        if path.parent.name == MODEL
    ]
    if len(manifests) != 1:
        raise RuntimeError(f"Expected one registered {MODEL} manifest; found {len(manifests)}")
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    model_layers = [
        layer for layer in manifest.get("layers", [])
        if layer.get("mediaType") == "application/vnd.ollama.image.model"
    ]
    if len(model_layers) != 1 or model_layers[0]["digest"] != "sha256:" + MODEL_HASH:
        raise RuntimeError("Registered model is not the verified Gemma Q4_0 GGUF")
    blob = store / "blobs" / ("sha256-" + MODEL_HASH)
    if blob.stat().st_size != 2841481184 or file_hash(blob) != MODEL_HASH:
        raise RuntimeError("Model blob size or SHA256 differs from the verified GGUF")
    report["model"] = {
        "alias": MODEL, "sha256": MODEL_HASH, "bytes": blob.stat().st_size,
        "manifest": str(manifests[0].relative_to(ROOT)),
    }
    print("PASS: package architectures and 2.84 GB Gemma hash verified", flush=True)


def main():
    global ROOT
    parser = argparse.ArgumentParser(
        description="Run real baseline/fixed Gemma inference and verify OpenCL discovery/accounting.",
    )
    parser.add_argument("--port", type=int, default=11440)
    parser.add_argument("--package-dir", type=Path, default=ROOT)
    parser.add_argument("--fixed-only", action="store_true")
    parser.add_argument("--prompt", help="Additional fixed-phase prompt, not a correctness assertion")
    args = parser.parse_args()
    ROOT = args.package_dir.resolve()
    if not 1024 <= args.port <= 65535:
        parser.error("--port must be between 1024 and 65535")
    started = datetime.now().astimezone()
    output_dir = ROOT / "demo-runs" / started.strftime("%Y%m%d-%H%M%S-%f")
    output_dir.mkdir(parents=True)
    report = {
        "started_at": started.isoformat(),
        "endpoint": f"http://127.0.0.1:{args.port}",
        "ollama_commit": OLLAMA_COMMIT,
        "llama_cpp_commit": LLAMA_COMMIT,
        "llama_cpp_ref": "b12651",
        "source_status": "local mainline-based patch, not an upstream release",
        "options": OPTIONS,
        "think": False,
        "flash_attention": False,
        "phases": [],
        "errors": [],
        "pass": False,
    }
    interrupted = False
    print("Gemma 4 E2B: real BEFORE / AFTER OpenCL discovery demo", flush=True)
    print(f"Evidence directory: {output_dir}", flush=True)
    try:
        preflight(report, args.port, args.fixed_only)
        variants = ["after"] if args.fixed_only else ["before", "after"]
        for variant in variants:
            phase = {
                "variant": variant,
                "binary": "ollama-upstream.exe" if variant == "before" else "ollama-opencl.exe",
                "tests": [], "errors": [],
            }
            report["phases"].append(phase)
            try:
                run_phase(phase, output_dir, args.port, args.prompt)
            except (Exception, KeyboardInterrupt) as error:
                phase["errors"].append(f"{type(error).__name__}: {error}")
                print(f"FAIL: {phase['errors'][-1]}", flush=True)
                log_path = output_dir / f"{variant}.log"
                if log_path.exists():
                    collect_evidence(phase, log_path.read_text(encoding="utf-8", errors="replace"))
                assertions(phase)
                if isinstance(error, KeyboardInterrupt):
                    interrupted = True
                if interrupted or not phase.get("cleanup_complete"):
                    break
        report["pass"] = (
            len(report["phases"]) == len(variants)
            and all(phase.get("pass") for phase in report["phases"])
        )
    except (Exception, KeyboardInterrupt) as error:
        report["errors"].append(f"{type(error).__name__}: {error}")
        print(f"FAIL: {report['errors'][-1]}", flush=True)
    finally:
        report["finished_at"] = datetime.now().astimezone().isoformat()
        (output_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        render_report(report, output_dir)
        print(f"\nHTML report: {output_dir / 'report.html'}", flush=True)
        print(f"JSON evidence: {output_dir / 'results.json'}", flush=True)
    print("\nPASS: selected experiments verified" if report["pass"] else "\nFAIL: inspect the generated report", flush=True)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
