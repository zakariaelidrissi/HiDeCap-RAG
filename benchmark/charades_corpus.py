"""
Index the Charades-STA videos with the HiDeCap-RAG pipeline, to search all of them at once.

The steps are those of VideoRAG.build_index_from_videos, with the same classes:
scenes (TransNetV2), clips (optical flow), captions of the video, its scenes and its clips
(LLaVA-NeXT-Video), vectors (SBERT and CLIP), and one FAISS index per level. They run one
after the other on all videos, because the models do not fit together in 16 GB of GPU memory.

Run from the Code folder, in this order:

    python -m benchmark.charades_corpus split   --videos <folder> --annotations <folder> --split dev
    python -m benchmark.charades_corpus encode  --videos <folder> --annotations <folder> --split dev
    python -m benchmark.charades_corpus caption --videos <folder> --annotations <folder> --split dev
    python -m benchmark.charades_corpus build   --annotations <folder> --split dev

Every step writes one file per video and can be stopped and started again. `time` measures
the captioning of the original pipeline (one LLaVA call per frame, then a summary).
"""

import argparse
import contextlib
import io
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from benchmark.charades_sta import MODELS, PROMPTS, Captioner, find_videos, load_split

OUT = Path(__file__).resolve().parent / "charades_corpus"
FRAME_RATE = 3       # Frames per second taken from a clip, as in VideoRAG
MAX_FRAMES = 8       # Frames given to LLaVA for one caption
LONG_PROMPT = (
    "Name only the actions that you can see the person do in this video, and the objects used. "
    "Answer in one or two short sentences. Do not guess. Do not describe the room, the clothes, "
    "or the mood.", 80
)


# ============================================================================
# SCENES AND CLIPS
# ============================================================================

_decomposer = None


def _start_worker():
    global _decomposer
    cv2.setNumThreads(1)
    import torch
    torch.set_num_threads(1)
    from hierarchicalDecomposer.hierarchical_video_decomposer import HierarchicalVideoDecomposer
    with contextlib.redirect_stdout(io.StringIO()):
        # Same settings as VideoRAG
        _decomposer = HierarchicalVideoDecomposer(
            frame_sample_rate=FRAME_RATE, min_clip_duration=2.0, max_clip_duration=4.0,
            motion_threshold=1.5, scene_threshold=27.0, use_transnetv2=True
        )


def split_video(path: str, video: str):
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        parts = _decomposer.decompose_video(path, video, extract_frames=False, extract_audio=False)
    duration = parts["video"][0].duration
    pack = lambda segments: [[s.segment_id, s.parent_id, float(s.t_start), float(s.t_end)] for s in segments]
    result = {"duration": float(duration), "scenes": pack(parts["scenes"]), "clips": pack(parts["clips"])}
    result["fallback"] = "falling back" in log.getvalue()
    if not result["clips"]:   # Nothing detected: the whole video is one scene with one clip
        scene = f"{video}_scene_0"
        result.update(
            scenes=[[scene, video, 0.0, float(duration)]],
            clips=[[f"{scene}_clip_0", scene, 0.0, float(duration)]],
            fallback=True,
        )
    return video, result


def split(args):
    from tqdm import tqdm
    paths, wanted = find_videos(args.videos), selected(args)
    todo = [v for v in wanted if not path_of("segments", v).exists()]
    path_of("segments", "x").parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(wanted)} videos in {args.split}, {len(todo)} to split")
    if todo:
        with ProcessPoolExecutor(args.workers, initializer=_start_worker) as pool:
            jobs = [pool.submit(split_video, str(paths[v]), v) for v in todo]
            for job in tqdm(as_completed(jobs), total=len(jobs), desc="Scenes and clips"):
                video, result = job.result()
                write_json(path_of("segments", video), result)
    data = [read_json(path_of("segments", v)) for v in wanted]
    lengths = [c[3] - c[2] for d in data for c in d["clips"]]
    print(f"{sum(len(d['scenes']) for d in data)} scenes, {len(lengths)} clips of {np.mean(lengths):.2f} s "
          f"on average, {sum(d['fallback'] for d in data)} videos without TransNetV2")


# ============================================================================
# FRAMES
# ============================================================================

def clip_frames(path: str, clips):
    """Frames of every clip, chosen as in HierarchicalVideoDecomposer.sample_frames, in one reading"""
    video = cv2.VideoCapture(str(path))
    fps = video.get(cv2.CAP_PROP_FPS)
    interval = max(1, int(fps / FRAME_RATE))
    ranges = [(int(c[2] * fps), int(c[3] * fps)) for c in clips]
    frames, position = [[] for _ in clips], 0
    while video.grab():
        users = [i for i, (a, b) in enumerate(ranges) if a <= position < b and (position - a) % interval == 0]
        if users:
            ok, image = video.retrieve()
            if ok:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                for i in users:
                    frames[i].append(image)
        position += 1
    video.release()
    return frames


def pick(frames, count):
    return [frames[i] for i in np.linspace(0, len(frames) - 1, count).round().astype(int)]


def levels(video: str, data, frames):
    """[(segment id, frames)] for the video, its scenes, and its clips, without empty segments"""
    of_scene = {s[0]: [] for s in data["scenes"]}
    for clip, own in zip(data["clips"], frames):
        of_scene[clip[1]] += own
    return {
        "video": [(video, [f for own in frames for f in own])],
        "scenes": [(s, f) for s, f in of_scene.items() if f],
        "clips": [(c[0], f) for c, f in zip(data["clips"], frames) if f],
    }


# ============================================================================
# CLIP VECTORS AND CAPTIONS
# ============================================================================

def encode(args):
    """One CLIP vector for each video, scene, and clip, pooled as in DirectEmbeddingEncoder"""
    from tqdm import tqdm
    from benchmark.charades_sta import FrameEncoder
    paths, wanted = find_videos(args.videos), selected(args)
    todo = [v for v in wanted if not path_of("visual", v, ".npz").exists()]
    path_of("visual", "x").parent.mkdir(parents=True, exist_ok=True)
    encoder = FrameEncoder() if todo else None
    for video in tqdm(todo, desc="CLIP"):
        data = read_json(path_of("segments", video))
        frames = clip_frames(paths[video], data["clips"])
        flat = [f for own in frames for f in own]
        if not flat:
            raise SystemExit(f"{paths[video]} cannot be read")
        features = np.concatenate([encoder.images(flat[i:i + 32]) for i in range(0, len(flat), 32)])
        bounds = np.cumsum([0] + [len(own) for own in frames])
        per_clip = [list(features[a:b]) for a, b in zip(bounds, bounds[1:])]
        vectors = {
            name: pool(np.stack(rows))
            for level in levels(video, data, per_clip).values() for name, rows in level
        }
        temporary = path_of("visual", video, ".tmp.npz")
        np.savez(temporary, **vectors)
        os.replace(temporary, path_of("visual", video, ".npz"))


def pool(features):
    best = features.max(axis=0)
    return (best / np.linalg.norm(best)).astype(np.float32)


def caption(args):
    """One caption for each video, scene, and clip"""
    from tqdm import tqdm
    paths, wanted = find_videos(args.videos), selected(args)
    todo = [v for v in wanted if not path_of("captions", v).exists()]
    path_of("captions", "x").parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(wanted)} videos in {args.split}, {len(todo)} to describe")
    if not todo:
        return
    model = Captioner(args.llava, False, "short")

    def describe(frames, prompt):
        text, model.max_tokens = prompt
        model.prompt = f"USER: <video>\n{text} ASSISTANT:"
        return model([np.stack(pick(frames, MAX_FRAMES))])[0]

    for video in tqdm(todo, desc="Captions"):
        data = read_json(path_of("segments", video))
        parts = levels(video, data, clip_frames(paths[video], data["clips"]))
        captions = {}
        for level, segments in parts.items():
            prompt = PROMPTS["short"] if level == "clips" else LONG_PROMPT
            for name, frames in segments:
                same = level == "scenes" and len(segments) == 1   # One scene: it is the whole video
                captions[name] = captions[video] if same else describe(frames, prompt)
        write_json(path_of("captions", video), captions)


def measure(args):
    """Time of the original captioning on the first clips, to plan a full run"""
    from multimodalEncoding.dense_captioning_model import DenseCaptioningModel
    video = selected(args)[0]
    data = read_json(path_of("segments", video))
    parts = levels(video, data, clip_frames(find_videos(args.videos)[video], data["clips"]))
    model = DenseCaptioningModel()
    for name, frames in parts["clips"][:3]:
        start = time.perf_counter()
        text = model.caption_video_llava(frames, summarize_token=150)
        print(f"{name}: {len(frames)} frames, {time.perf_counter() - start:.1f} s\n   {text}\n", flush=True)


# ============================================================================
# FAISS INDEX
# ============================================================================

def build(args):
    """Three FAISS indexes (videos, scenes, clips) with all the videos of a split"""
    import torch
    from dataStructures.data_structures import Caption, MultimodalEmbedding
    from hierarchicalIndex.hierarchical_vector_index import HierarchicalVectorIndex
    from sentence_transformers import SentenceTransformer

    segments = {"video": [], "scene": [], "clip": []}
    for video in selected(args):
        data, captions = read_json(path_of("segments", video)), read_json(path_of("captions", video))
        visual = np.load(path_of("visual", video, ".npz"))
        rows = [("video", video, 0.0, data["duration"])]
        rows += [("scene", s[0], s[2], s[3]) for s in data["scenes"]]
        rows += [("clip", c[0], c[2], c[3]) for c in data["clips"]]
        for level, name, start, end in rows:
            if name in captions and name in visual:
                segments[level].append((video, name, start, end, captions[name], visual[name]))

    sbert = SentenceTransformer(str(MODELS / "SentenceTransformer_MPNet"))
    index = HierarchicalVectorIndex(embedding_dim=768)
    add = {"video": index.add_video_embeddings, "scene": index.add_scene_embeddings, "clip": index.add_clip_embeddings}
    for level, rows in segments.items():
        vectors = sbert.encode([r[4] for r in rows], batch_size=128, convert_to_tensor=True)
        with contextlib.redirect_stdout(io.StringIO()) as log:
            add[level]([
                MultimodalEmbedding(
                    segment_id=name, segment_type=level, video_id=video, t_start=start, t_end=end,
                    visual_embedding=torch.from_numpy(clip_vector), text_embedding=vector,
                    captions=[Caption(text=text, level=level, segment_id=name)]
                )
                for (video, name, start, end, text, clip_vector), vector in zip(rows, vectors)
            ])
        if "Error" in log.getvalue() or getattr(index, f"{level}_index").ntotal != len(rows):
            raise SystemExit(f"The {level} level was not fully indexed:\n{log.getvalue()[:2000]}")
    index.save(str(OUT / f"index_{args.split}"))


# ============================================================================
# FILES
# ============================================================================

def path_of(kind: str, video: str, suffix: str = ".json") -> Path:
    return OUT / kind / f"{video}{suffix}"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data):
    """Written in two steps, so that a stopped run never leaves half a file"""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def selected(args):
    return sorted({r[0] for r in load_split(args.annotations, args.split)})[:args.limit]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = {"split": split, "encode": encode, "caption": caption, "build": build, "time": measure}
    parser.add_argument("command", choices=list(commands))
    parser.add_argument("--videos", type=Path)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--llava", default=str(MODELS / "LLaVA_NEXT_7B"))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--limit", type=int, help="Only the first videos, to try the program")
    args = parser.parse_args()
    if args.command != "build" and args.videos is None:
        parser.error(f"{args.command} needs --videos")
    commands[args.command](args)


if __name__ == "__main__":
    main()
