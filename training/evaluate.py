import json
m = json.load(open("models/evaluation_metrics.json"))
print("Test accuracy:", m["test_accuracy"], "| model ms:", m["inference_ms"])
for c,v in sorted(m["per_class"].items(), key=lambda kv: kv[1]["f1"]): print(c, {k:round(x,3) for k,x in v.items()})
