"""Private Modal RPC service. Deploy from this directory: modal deploy modal_app.py."""
import modal

app = modal.App("tool-router-v2")
weights = modal.Volume.from_name("tool-router-v2-weights", create_if_missing=True)
ledger = modal.Volume.from_name("tool-router-v2-ledger", create_if_missing=True)
image = (modal.Image.from_registry("nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04", add_python="3.12")
         .entrypoint([]).pip_install("vllm==0.10.2", "requests==2.32.5",
                                      "transformers==4.55.2", "huggingface-hub==0.34.4",
                                      "tokenizers==0.21.4", "numpy==2.2.6",
                                      "openai==1.101.0", "pydantic==2.11.7"))


@app.cls(image=image, gpu="A100-80GB", cpu=4, memory=98304,
         volumes={"/weights": weights, "/ledger": ledger},
         min_containers=0, max_containers=1, scaledown_window=60,
         timeout=240, startup_timeout=1800, retries=0)
class Model:
    model: str = modal.parameter()
    revision: str = modal.parameter()

    def log(self, event):
        import json, time
        event.update(container_id=self.container_id, model=self.model, revision=self.revision, utc_epoch=time.time())
        with open(f"/ledger/{self.container_id}.jsonl", "a") as f:
            f.write(json.dumps(event) + "\n")
        ledger.commit()

    @modal.enter()
    def start(self):
        import os, subprocess, time, uuid, requests
        self.container_id = uuid.uuid4().hex
        self.started = time.monotonic()
        self.log({"event": "startup_begin"})
        os.environ["HF_HOME"] = "/weights"
        command = ["vllm", "serve", self.model, "--revision", self.revision,
                   "--tokenizer-revision", self.revision, "--host", "127.0.0.1", "--port", "8000",
                   "--dtype", "bfloat16", "--max-model-len", "16384", "--max-num-seqs", "1",
                   "--gpu-memory-utilization", "0.94", "--enable-auto-tool-choice",
                   "--tool-call-parser", "hermes", "--seed", "42", "--enforce-eager"]
        self.process = subprocess.Popen(command)
        while time.monotonic() - self.started < 1700:
            if self.process.poll() is not None:
                raise RuntimeError("vLLM exited during startup; inspect Modal logs")
            try:
                if requests.get("http://127.0.0.1:8000/health", timeout=2).ok:
                    weights.commit()
                    self.log({"event": "ready", "startup_seconds": time.monotonic() - self.started})
                    return
            except requests.RequestException:
                pass
            time.sleep(2)
        raise TimeoutError("vLLM startup exceeded 1700 seconds")

    @modal.method()
    def complete(self, payload, request_id):
        import time, requests
        if payload["model"] != self.model:
            raise ValueError("Model mismatch")
        start = time.monotonic()
        self.log({"event": "request_begin", "request_id": request_id})
        start = time.monotonic()  # Ledger overhead excluded from active inference metric.
        try:
            response = requests.post("http://127.0.0.1:8000/v1/chat/completions", json=payload, timeout=180)
            elapsed = time.monotonic() - start
            response.raise_for_status()
            raw = response.json()
        except Exception as exc:
            self.log({"event": "request_error", "request_id": request_id,
                      "seconds": time.monotonic() - start, "error": str(exc)[:1000]})
            raise
        measurement = {"active_seconds": elapsed, "container_id": self.container_id,
                       "request_id": request_id, "revision": self.revision,
                       "gpu": "A100-80GB", "cpu_cores": 4, "memory_gib": 96,
                       "vllm_version": "0.10.2", "dtype": "bfloat16"}
        self.log({"event": "request_end", **measurement})
        raw["modal_measurement"] = measurement
        return raw

    @modal.exit()
    def stop(self):
        import time
        self.log({"event": "container_exit", "observed_lifetime_seconds": time.monotonic() - self.started})
        if hasattr(self, "process"):
            self.process.terminate()
