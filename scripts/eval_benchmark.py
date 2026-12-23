"""Evaluate a policy on fixed Moving AI scenarios paired with LaCAM3 results."""

import csv
import time
from itertools import islice
from pathlib import Path

import hydra
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from hydra.utils import to_absolute_path
from joblib import Parallel, delayed, parallel_config
from loguru import logger
from tqdm import tqdm

from lagat.benchmark_worker import evaluate, init_worker
from lagat.grid_config_generator import get_obstacles_from_mapfile


def load_scenario(path, map_file, grid, count):
    """Read the first count agents, converting (x, y) to (row, column)."""
    starts, goals = [], []
    height, width = len(grid), len(grid[0])
    with path.open() as f:
        if next(f, "").strip() != "version 1":
            raise ValueError(f"{path}: expected a version 1 scenario")
        for line_no, line in enumerate(islice(f, count), start=2):
            _, name, w, h, sx, sy, gx, gy, *_ = line.split()
            if Path(name).name != map_file.name or (int(w), int(h)) != (width, height):
                raise ValueError(f"{path}:{line_no}: map mismatch with {map_file}")
            for points, row, col in ((starts, int(sy), int(sx)), (goals, int(gy), int(gx))):
                if not (0 <= row < height and 0 <= col < width) or grid[row][col]:
                    raise ValueError(f"{path}:{line_no}: invalid cell {(row, col)}")
                points.append((row, col))
    if len(starts) != count or len(set(starts)) != count or len(set(goals)) != count:
        raise ValueError(f"{path}: expected {count} distinct starts and distinct goals")
    return starts, goals


def benchmark_cases(cfg, name):
    map_file = Path(to_absolute_path(cfg.map_dir)) / f"{name}.map"
    grid = get_obstacles_from_mapfile(map_file)
    folder = Path(to_absolute_path(cfg.scen_dir)) / name
    paths = sorted(folder.glob("*.scen"))[: cfg.num_scenarios]
    if len(paths) != cfg.num_scenarios or not paths:
        raise ValueError(f"{folder}: expected {cfg.num_scenarios} scenarios, got {len(paths)}")

    csv_path = Path(to_absolute_path(cfg.reference_dir)) / name / "results.csv"
    ref = pd.read_csv(csv_path)
    ref = ref[ref.map_name.isin([name, map_file.name])]
    if cfg.reference_seed is not None:
        ref = ref[ref.seed == cfg.reference_seed]
    if ref.empty or not ref.solved.isin([0, 1]).all():
        raise ValueError(f"{csv_path}: missing or invalid LaCAM3 results for {name}")
    counts = cfg.num_agents
    if not len(counts) or min(counts) < 1 or len(set(counts)) != len(counts):
        raise ValueError(f"Invalid num_agents: {counts}")
    ref = ref.set_index(["scen", "num_agents"])
    if not ref.index.is_unique:
        raise ValueError(f"{csv_path}: duplicate cases, select reference_seed")
    refs = ref.to_dict("index")
    for path in paths:
        starts, goals = load_scenario(path, map_file, grid, int(max(counts)))
        for n in counts:
            n = int(n)
            if (path.name, n) not in refs:
                raise ValueError(f"{csv_path}: missing {path.name} with {n} agents")
            yield map_file.name, path.name, grid, starts[:n], goals[:n], refs[path.name, n]


def evaluate_cases(cfg, cases, jobs):
    if jobs == 1:
        init_worker(cfg)
        for case in cases:
            yield evaluate(case)
        return

    with parallel_config(backend="loky", inner_max_num_threads=cfg.num_threads):
        with Parallel(
            n_jobs=jobs,
            initializer=init_worker,
            initargs=(cfg,),
            return_as="generator_unordered",
            batch_size=1,
        ) as pool:
            yield from pool(delayed(evaluate)(case) for case in cases)


@hydra.main(version_base=None, config_path="conf", config_name="eval_benchmark")
def main(cfg):
    output = Path(HydraConfig.get().runtime.output_dir)
    # Validate all scenario/reference pairs before starting inference.
    cases = [case for name in cfg.maps for case in benchmark_cases(cfg, name)]
    if not cases:
        raise ValueError("No benchmark cases selected")
    if cfg.n_jobs < 1 or cfg.num_threads < 1:
        raise ValueError("n_jobs and num_threads must be positive")
    jobs = min(cfg.n_jobs, len(cases))
    if cfg.device != "cpu" and jobs > 1:
        logger.info(f"Using one worker for {cfg.device}")
        jobs = 1

    logger.info(f"Evaluating {len(cases)} cases with {jobs} worker(s) in {output}")
    start = time.perf_counter()
    results = output / "results.csv"
    successes = 0
    with results.open("w", newline="") as f, tqdm(
        total=len(cases), desc="Policy benchmark", unit="case"
    ) as progress:
        for completed, row in enumerate(evaluate_cases(cfg, cases, jobs), start=1):
            if completed == 1:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            successes += int(row["solved"])
            progress.set_postfix(success_rate=f"{successes / completed:.1%}", refresh=False)
            progress.update()
    elapsed = time.perf_counter() - start
    logger.info(f"Evaluation took {elapsed:.1f}s ({len(cases) / elapsed:.2f} cases/s)")

    df = pd.read_csv(results)
    summary = df.groupby(["map_name", "num_agents"]).agg(
        trials=("solved", "size"),
        successes=("solved", "sum"),
        success_rate=("solved", "mean"),
        lacam3_success_rate=("lacam3_solved", "mean"),
        soc=("soc", "mean"),
        makespan=("makespan", "mean"),
        soc_over_lb=("soc_over_lb", "mean"),
        makespan_over_lb=("makespan_over_lb", "mean"),
        soc_over_lacam3=("soc_over_lacam3", "mean"),
        makespan_over_lacam3=("makespan_over_lacam3", "mean"),
        soc_pairs=("soc_over_lacam3", "count"),
        makespan_pairs=("makespan_over_lacam3", "count"),
        elapsed_sec=("elapsed_sec", "mean"),
    )
    summary.to_csv(output / "summary.csv")
    logger.info(f"Saved results.csv and summary.csv in {output}")


if __name__ == "__main__":
    main()
