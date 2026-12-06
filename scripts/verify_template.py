"""Read-only public catalog lookup. No RunPod credentials or GPU required."""

import json
from urllib.request import Request, urlopen

TEMPLATE = "runpod-torch-v280"
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
query = '{ podTemplate(id: "runpod-torch-v280") { id name imageName isRunpod isPublic ports } }'
req = Request(
    "https://api.runpod.io/graphql",
    data=json.dumps({"query": query}).encode(),
    headers={"Content-Type": "application/json", "User-Agent": "Dreamcade/0.1"},
)
with urlopen(req, timeout=15) as res:
    answer = json.load(res)
t = answer.get("data", {}).get("podTemplate")
if (
    not t
    or t["id"] != TEMPLATE
    or not t["isRunpod"]
    or not t["isPublic"]
    or t["imageName"] != IMAGE
    or "22/tcp" not in t["ports"]
):
    raise SystemExit(f"Unexpected template response: {answer}")
print(json.dumps(t, indent=2))
