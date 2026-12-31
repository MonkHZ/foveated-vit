"""Measure matched fixed-shape inference, eager vs CUDA graph replay.

python -m scripts.bench_imagenette --weights fovit-imagenette-weights.pt --out speed.json
"""
import argparse
import json
from pathlib import Path
import random
from statistics import median
import time

import torch

from scripts.imagenette_fixation import Fixation
from scripts.imagenette_scale import Config, network, normalize, sample, views


class GraphPredict:
    """Capture one eval-mode inference batch. The returned buffer is reused."""
    def __init__(self, fn, example):
        self.input = example.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                fn(self.input)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = fn(self.input)

    def __call__(self, x):
        if x.shape != self.input.shape or x.dtype != self.input.dtype or x.device != self.input.device:
            raise ValueError("Graph replay requires the same shape, dtype and device")
        self.input.copy_(x)
        self.graph.replay()
        return self.output


@torch.inference_mode()
def compare(weights, root, size, seed, repeats, batches):
    cfg = Config(**weights["config"])
    images, _, _ = sample(root, "val", (cfg.batch+9)//10, cfg.split_seed+1)
    x = views(images[:cfg.batch], size).cuda()
    # Allocate constants outside capture to avoid copying from pageable host memory.
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    std = x.new_tensor([.229, .224, .225])[None, :, None, None]
    torch.testing.assert_close((x-mean)/std, normalize(x))
    # Include normalization, argmax and an input copy on the graph path.
    # File reads, host transfer and one-time capture are outside the timed region.
    def load(variant):
        m = network(cfg, size, variant)
        m.load_state_dict(weights["models"][f"{size}-{variant}-s{seed}"])
        return m.cuda().eval()

    prior = load("prior")
    models = {"full": load("full"), "prior": prior}
    for mode in ("cls_only", "center", "adaptive"):
        models[mode] = Fixation(prior, mode).eval()
    methods = {}
    for name, model in models.items():
        def forward(batch, model=model):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return model((batch-mean)/std)
        methods[name, "eager"] = forward
        graph = GraphPredict(forward, x)
        methods[name, "graph"] = graph
        for check in (x, x.flip(-1)):
            torch.testing.assert_close(graph(check), forward(check), rtol=1e-4, atol=1e-5)

    speeds = {key: [] for key in methods}
    rng = random.Random(1)
    order = list(methods)
    for _ in range(repeats):
        rng.shuffle(order)
        for key in order:
            fn = methods[key]
            fn(x).argmax(1)
            torch.cuda.synchronize()
            tic = time.perf_counter()
            for _ in range(batches):
                fn(x).argmax(1)
            torch.cuda.synchronize()
            speeds[key].append(batches * len(x) / (time.perf_counter() - tic))
    rows = []
    for (model, engine), values in speeds.items():
        rate = median(values)
        rows.append(dict(size=size, model=model, engine=engine, images_per_second=rate,
                         relative_to_full=rate/median(speeds["full", engine]),
                         relative_to_prior=rate/median(speeds["prior", engine]), rounds=values))
        print(size, model, engine, round(rate, 1), flush=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True)
    p.add_argument("--root", default="data")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--batches", type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(2)
    data = torch.load(args.weights, map_location="cpu", weights_only=True)
    seed = data["config"]["seeds"][0]
    result = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  precision="torch.bfloat16", seed=seed, batch=data["config"]["batch"],
                  repeats=args.repeats, batches=args.batches, source=data["source"], rows=[])
    for size in data["config"]["sizes"]:
        result["rows"].extend(compare(data, args.root, size, seed, args.repeats, args.batches))
        args.out.write_text(json.dumps(result, indent=2) + "\n")
