"""Read the two cameras using each episode's independent video timestamps."""

import json
from pathlib import Path
import av
import cv2
import duckdb
import numpy as np

VIEWS = ("front", "wrist")


def dataset(root):
    db = duckdb.connect(config={"threads": 2})
    rows = db.execute(
        'SELECT "index",episode_index,frame_index,task_index,"observation.state",action FROM read_parquet(?) ORDER BY "index"',
        [str(root / "data/*/*.parquet")],
    ).fetchall()
    assert len(rows) == 72272 and all(row[0] == i for i, row in enumerate(rows))
    tasks = dict(
        db.execute(
            "SELECT * FROM read_parquet(?)", [str(root / "meta/tasks.parquet")]
        ).fetchall()
    )
    query = db.execute(
        "SELECT * FROM read_parquet(?) ORDER BY episode_index",
        [str(root / "meta/episodes/*/*.parquet")],
    )
    names = [d[0] for d in query.description]
    meta = [dict(zip(names, r)) for r in query.fetchall()]
    db.close()
    assert len(meta) == 100
    episodes = np.array([r[1] for r in rows])
    ends = np.zeros(len(rows), dtype=int)
    splits = {"train": [], "validation": [], "test": []}
    rng = np.random.default_rng(42)
    for task in tasks.values():
        ids = [m["episode_index"] for m in meta if m["tasks"] == [task]]
        assert len(ids) == 50
        rng.shuffle(ids)
        for name, group in zip(splits, (ids[:40], ids[40:45], ids[45:])):
            splits[name].extend(group)
    for number, m in enumerate(meta):
        a, b = m["dataset_from_index"], m["dataset_to_index"]
        assert number == m["episode_index"] and b - a == m["length"]
        assert all(
            r[1] == number and r[2] == j and tasks[r[3]] == m["tasks"][0]
            for j, r in enumerate(rows[a:b])
        )
        ends[a:b] = b - 1
    indices = {
        name: np.flatnonzero(np.isin(episodes, ids)) for name, ids in splits.items()
    }
    states, actions = [
        np.asarray([r[column] for r in rows], dtype=np.float32) for column in (4, 5)
    ]
    stats = {}
    for key, data in (("observation.state", states), ("action", actions)):
        assert data.shape == (len(rows), 6) and np.isfinite(data).all()
        low, high = np.quantile(data[indices["train"]], [0.01, 0.99], axis=0)
        assert np.all(high > low)
        stats[key] = {"q01": low.tolist(), "q99": high.tolist()}
        data[:] = np.clip(2 * (data - low) / (high - low + 1e-6) - 1, -1, 1)
    return meta, splits, indices, states, actions, ends, stats


def load_frames(root, meta, n):
    # Keep compact RGB frames in host RAM, so random batches never seek into AV1.
    frames = np.empty((n, 2, 224, 224, 3), dtype=np.uint8)
    for camera, view in enumerate(VIEWS):
        prefix = f"videos/observation.images.{view}/"
        assigned = np.zeros(n, dtype=bool)
        files = sorted({m[prefix + "file_index"] for m in meta})
        for shard in files:
            mapping = {}
            for m in meta:
                if m[prefix + "file_index"] != shard:
                    continue
                first = round(m[prefix + "from_timestamp"] * 30)
                stop = round(m[prefix + "to_timestamp"] * 30)
                assert abs(stop - first - m["length"]) <= 2
                for j in range(m["length"]):
                    mapping.setdefault(min(first + j, stop - 1), []).append(
                        m["dataset_from_index"] + j
                    )
            path = (
                root
                / f"videos/observation.images.{view}/chunk-000/file-{shard:03d}.mp4"
            )
            with av.open(str(path)) as video:
                video.streams.video[0].thread_count = 4
                for i, frame in enumerate(video.decode(video=0)):
                    if i in mapping:
                        rgb = frame.to_ndarray(format="rgb24")
                        frames[mapping[i], camera] = cv2.resize(
                            rgb, (224, 224), interpolation=cv2.INTER_AREA
                        )
                        assigned[mapping[i]] = True
            print("decoded", view, shard, assigned.sum(), flush=True)
        for episode in meta:
            a, b = episode["dataset_from_index"], episode["dataset_to_index"]
            if not assigned[a:b].all():
                raise ValueError(
                    f"Missing {view} frames in episode {episode['episode_index']}"
                )
    return frames


if __name__ == "__main__":
    source = Path("roomrunner_stack")
    meta, splits, indices, states, actions, ends, stats = dataset(source)
    print({k: len(v) for k, v in indices.items()})
    print(json.dumps(splits))
