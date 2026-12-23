"""Training-step time and peak memory of a model configured exactly as train.py builds it, on
real Moving MNIST batches (CUDA). Several copies can run at once to measure how much a GPU
shared by concurrent runs gives each of them.

    python -m scripts.profile_core --tag vit --steps 40 -- --core patch --dim 64 --mlp_hidden 128
    python -m scripts.profile_core --data_rate      # sequences per second of one data worker
    python -m scripts.profile_core --check_graph 30 -- --core patch ...   # graph == eager?

Add --cuda_graph to the train.py arguments to time the captured step.
"""
import argparse
import sys
import time

import torch

from moving_mnist.data import make_dataset
from moving_mnist.train import Runner, TrainStep, build_model, make_optimizer, parse_args, set_lr


def main():
    argv = sys.argv[1:]
    own, train_argv = (argv[:argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--data_rate", action="store_true")
    p.add_argument("--check_graph", type=int, default=0,
                   help="train this many steps eagerly and as a CUDA graph from the same init and "
                        "compare the parameters")
    p.add_argument("--check_lr", type=float, default=1e-3,
                   help="--check_graph: peak learning rate (0: parameters fixed, so the losses of "
                        "the two must agree step by step even when velocities depend on them)")
    a = p.parse_args(own)
    args = parse_args(["--model_seed", "1", "--save_dir", "/tmp/unused", *train_argv])
    ds = make_dataset(args.root, True, args.seq_len, args.input_frames, random=True)
    if a.data_rate:
        t0 = time.time()
        for i in range(500):
            ds[i]
        print(f"data: {500 / (time.time() - t0):.0f} sequences/s in one process", flush=True)
        return
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    items = [ds[i] for i in range(args.batch_size * 4)]
    batches = [(torch.stack([x for x, _, _ in items[s:s + args.batch_size]]).to(dev),
                torch.stack([m for _, _, m in items[s:s + args.batch_size]]).to(dev))
               for s in range(0, len(items), args.batch_size)]
    pred_len = args.seq_len - args.input_frames

    def setup(graph):
        args.cuda_graph = graph
        torch.manual_seed(0)
        model = build_model(args).to(dev)
        opt = make_optimizer(model, args, dev)
        return model, opt, TrainStep(Runner(model, args, dev), opt, args, pred_len, False)

    if a.check_graph:
        out = {}
        for graph in (False, True):
            model, opt, train_step = setup(graph)
            losses = []
            for i in range(a.check_graph):
                set_lr(opt, a.check_lr * (i + 1) / a.check_graph)
                losses.append(train_step(*batches[i % len(batches)])[0].item())
            out[graph] = (torch.cat([p.detach().flatten() for p in model.parameters()]), losses)
        (p0, l0), (p1, l1) = out[False], out[True]
        print(f"[{a.tag}] graph vs eager after {a.check_graph} steps: max |dparam| "
              f"{(p0 - p1).abs().max().item():.2e} (max |param| {p0.abs().max().item():.2e}); "
              f"losses eager {l0[0]:.5f} .. {l0[-1]:.5f}, graph {l1[0]:.5f} .. {l1[-1]:.5f}, "
              f"max |dloss| {max(abs(x - y) for x, y in zip(l0, l1)):.2e}", flush=True)
        return

    model, opt, train_step = setup(args.cuda_graph)
    set_lr(opt, 1e-4)
    for i in range(a.warmup):
        train_step(*batches[i % len(batches)])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for i in range(a.steps):
        loss = train_step(*batches[i % len(batches)])[0]
    loss.item()
    torch.cuda.synchronize()
    ms = 1000 * (time.time() - t0) / a.steps
    n = sum(p.numel() for p in model.parameters())
    print(f"[{a.tag}] {ms:7.1f} ms/step  peak {torch.cuda.max_memory_allocated() / 1e9:5.2f} GB  "
          f"batch {args.batch_size}  params {n:,}  core {getattr(args, 'core', 'conv')}  "
          f"lift {args.lift}/{args.velocity}  amp {args.amp}  graph {args.cuda_graph}  -> 50 epochs "
          f"of 1687 steps: {ms * 1687 * 50 / 3.6e6:.1f} h", flush=True)


if __name__ == "__main__":
    main()
