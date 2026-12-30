import argparse
import csv
import json

from .runner import MODEL, Experiment, mj, run


def suite():
    for mask in ("position", "velocity", "both"):
        yield Experiment(mask=mask)
    for noise in (0, 2):
        for seed in range(5 if noise else 1):
            for delay in range(0, 101, 20):
                for predict in [False, True] if delay else [False]:
                    yield Experiment(
                        delay_ms=delay, noise_mm=noise, predict=predict, seed=seed
                    )


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(required=True, dest="command")
    one = sub.add_parser("run")
    one.add_argument("--policy", default="step")
    one.add_argument("--live", action="store_true")
    one.add_argument("--predict", action="store_true")
    for key, default in vars(Experiment()).items():
        if key != "predict":
            one.add_argument(
                "--" + key.replace("_", "-"),
                type=float if key in ("seconds", "kick", "noise_mm") else type(default),
                default=default,
            )
    sweep = sub.add_parser("sweep")
    sweep.add_argument("--out", default="sweep.csv")
    args = vars(parser.parse_args())
    if args.pop("command") == "run":
        name = args.pop("policy")
        live = args.pop("live")
        print(json.dumps(run(name, Experiment(**args), live), indent=2))
    else:
        model = mj.MjModel.from_xml_path(str(MODEL))
        with open(args["out"], "w", newline="") as f:
            writer = None
            for name in ["step", "balance", "fast"]:
                for cfg in suite():
                    row = run(name, cfg, model=model)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                print(name, "complete", flush=True)


if __name__ == "__main__":
    main()
