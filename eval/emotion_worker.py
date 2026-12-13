"""Offline CPU classifier. One JSON response per request, logs go to stderr."""
import json
import sys
import time
from contextlib import redirect_stdout

def main():
    protocol = sys.stdout
    with redirect_stdout(sys.stderr):
        from funasr import AutoModel
        model = AutoModel(model=sys.argv[1], device="cpu", disable_update=True, disable_pbar=True)
        print("ready", file=protocol, flush=True)
        for line in sys.stdin:
            start = time.perf_counter()
            result = model.generate(input=sys.argv[2], granularity="utterance", extract_embedding=False)[0]
            idx = max(range(len(result["scores"])), key=result["scores"].__getitem__)
            print(json.dumps(dict(label=result["labels"][idx], score=float(result["scores"][idx]),
                                  inference_s=time.perf_counter()-start)), file=protocol, flush=True)

if __name__ == "__main__":
    main()
