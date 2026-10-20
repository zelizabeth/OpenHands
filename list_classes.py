import json

path = r"openhands/datasets/assets/wlasl_metadata/splits/asl100.json"
data = json.load(open(path))

for i, e in enumerate(data):
    train = sum(1 for inst in e["instances"] if inst["split"] == "train")
    test = sum(1 for inst in e["instances"] if inst["split"] == "test")
    print(f"{i:3d}  {e['gloss']:<15} train={train} test={test}")