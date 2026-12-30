from pathlib import Path
from functools import lru_cache
import hashlib, json, random, sys

root = Path(sys.argv[1])
raw = root / "conversation_trace.jsonl"
expected = "b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df"
actual = hashlib.sha256(raw.read_bytes()).hexdigest()
assert actual == expected, actual
original = list(map(json.loads, raw.read_text().splitlines()))
assert len(original) == 12031
assert all(a["timestamp"] <= b["timestamp"] for a, b in zip(original, original[1:]))
assert all(len(r["hash_ids"]) == (r["input_length"] + 511) // 512 for r in original)
indexed = [(i,r) for i,r in enumerate(original) if r["input_length"] > 0 and r["output_length"] > 0
           and r["input_length"] + r["output_length"] <= 20480][:1000]
assert len(indexed) == 1000
shared = 0
for column in zip(*(r["hash_ids"] for _,r in indexed)):
    if len(set(column)) != 1:
        break
    shared += 1

@lru_cache(maxsize=22000)
def block(hash_id):
    rng = random.Random(hash_id)
    return [rng.randrange(1000,130000) for _ in range(512)]

def write(name, records):
    dataset = root / "datasets"
    dataset.mkdir(exist_ok=True)
    tmp = dataset / f"{name}.tmp"
    first = records[0][1]["timestamp"]
    with tmp.open("w") as f:
        f.write("[")
        for position, (i,r) in enumerate(records):
            ids = r["hash_ids"]
            tokens = [t for h in ids for t in block(h)][:r["input_length"]]
            assert len(tokens) == r["input_length"]
            group = f"prefix:{ids[shared]}" if len(ids) > shared else f"request:{i}"
            row = {"source_index":position,"original_index":i,"timestamp":(r["timestamp"]-first)/1000,
                   "prompt_token_ids":tokens,"prompt_sha256":hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                   "output_length":r["output_length"],"type":"text","chat_id":group,"parent_chat_id":-1,"turn":1}
            f.write(("\n" if position==0 else ",\n")+json.dumps(row,separators=(",",":")))
        f.write("\n]\n")
    tmp.replace(dataset / f"{name}.json")

write("mooncake",indexed)
print("selected",len(indexed),"source range",indexed[0][0],indexed[-1][0],"duration seconds",(indexed[-1][1]["timestamp"]-indexed[0][1]["timestamp"])/1000)
