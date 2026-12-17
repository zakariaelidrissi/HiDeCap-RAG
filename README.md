# HiDeCap-RAG

**Hierarchical Dense Captioning for Enhanced Video Retrieval-Augmented Generation with Multimodal Embeddings**

HiDeCap-RAG finds the exact moment of a video that answers a text query. You type a sentence such as *"Show me the moment when the person hides his finger"*. The system searches a collection of videos and returns the matching clips with their start and end times.

It uses existing models as they are, with no training. On 1,694 test queries from 40 videos, it ranks the right clip first in **86.0%** of cases, with a mean reciprocal rank of **0.913**. One search takes about **36 ms**. We also test it on the public benchmark [Charades-STA](#test-on-charades-sta).

![HiDeCap-RAG architecture](docs/architecture.png)

## How it works

**1. Split each video into a hierarchy (once per video).**
- TransNetV2 cuts the video into scenes. PySceneDetect is the fallback.
- Optical flow cuts each scene into short clips of about 2 seconds.
- The result has three levels: video, scenes and clips.

**2. Describe and index every level.**
- LLaVA-NeXT-Video-7B writes a caption for each clip, each scene and the full video.
- SBERT (`all-mpnet-base-v2`) turns the captions into 768-value vectors.
- CLIP ViT-L/14 encodes frames sampled at 3 per second.
- The caption vectors go into three FAISS indexes, one per level.

**3. Search in two steps.**
- Every clip gets four scores:
  - **meaning**: SBERT similarity between the query and the caption
  - **keywords**: BM25
  - **images**: CLIP similarity between the query and the frames
  - **context**: how well the parent scene and video fit the query
- The four scores are put on the same scale (z-score) and averaged with the weights 1, 1, 0.2 and 0.2.
- A cross-encoder (`ms-marco-MiniLM-L-6-v2`) reads the query next to the captions of the 50 best clips. Its score is combined with the first one in equal parts.

## Results

Test split: 1,694 queries from 40 videos. None of these videos was used to choose the settings.

| Metric | Value |
|---|---|
| Recall@1 | 86.01% |
| Recall@5 | 97.82% |
| Recall@10 | 99.41% |
| Recall@50 | 99.94% |
| MRR / mAP | 0.913 |
| Right video at rank 1 | 94.33% |
| Mean IoU / median IoU | 0.860 / 1.000 |
| Mean latency / P99 latency | 36.4 ms / 59.0 ms |
| Queries per second | 27.4 |

Latency was measured on an NVIDIA GeForce RTX 5080. It does not include building the index.

**Contribution of each component** (Recall@1 on the 987 dev queries):

| Configuration | Recall@1 |
|---|---|
| Full system | **85.21%** |
| Without BM25 | 72.24% |
| Without re-ranking | 81.97% |
| Without context | 84.90% |
| Without CLIP | 85.21% |
| BM25 only | 80.34% |
| SBERT only | 59.47% |
| CLIP only | 10.84% |

![Contribution of each component](docs/ablation.png)

## Test on Charades-STA

Charades-STA is a public benchmark with 3,720 test queries on 1,334 home videos. The queries come from descriptions written by people, so they do not depend on our captions. No model is trained for these tests. The settings were chosen on 200 videos (458 queries) of the training part.

**1. The video is known.** The system must find when the moment starts and ends.

| Version | R@1, IoU 0.3 | R@1, IoU 0.5 | R@1, IoU 0.7 | Mean IoU |
|---|---|---|---|---|
| Images and captions | **61.53%** | **39.68%** | **20.27%** | **40.33%** |
| Images only | 60.22% | 37.72% | 18.20% | 39.11% |
| Captions only | 56.02% | 34.17% | 16.88% | 36.41% |

**2. The video is not known.** The system searches all 1,334 videos at once, with only the query. An answer is correct when it comes from the right video and its IoU with the true moment is high enough.

| Version | R@1, IoU 0.5 | R@10, IoU 0.5 | R@100, IoU 0.5 | R@1, IoU 0.7 | R@10, IoU 0.7 | R@100, IoU 0.7 |
|---|---|---|---|---|---|---|
| Full method | 0.40% | 4.17% | 17.42% | 0.27% | 2.34% | 9.70% |
| Clips only (no scene or video level) | 0.43% | 4.38% | 17.74% | 0.22% | 2.53% | 9.92% |
| Captions only | 0.46% | 3.60% | 16.67% | 0.35% | 2.07% | 9.22% |
| Images only | 0.27% | 2.18% | 10.32% | 0.16% | 1.29% | 5.73% |

This second test is much harder, and the first answer is rarely the right one. Captions bring most of the score. The scene and video levels do not help here, because nearly all Charades videos have a single scene.

## Dataset

The evaluation uses 64 videos with 1,690 scenes and 2,681 queries. Each query is linked to one relevant clip. The videos come from our earlier study on video captioning [1] and are available [here](https://github.com/zakariaelidrissi/video-captioning-comparison-between-sota-models/tree/main/DatasetDivided/DownScaler).

The queries are in [`ground_truth_dataset.json`](https://github.com/zakariaelidrissi/HiViD/blob/main/dataset/dataset_labels/for_v_rag/ground_truth_dataset.json), in our HiViD repository. Each entry looks like this:

```json
{
  "id": "q001",
  "query_text": "Find video of diverse group standing in front of ornate archway with intricate designs",
  "category": "scene_description",
  "relevant_clips": [
    {
      "video_id": "CSM_v_7",
      "clip_id": "CSM_v_7_scene_0_clip_0",
      "t_start": 0.0,
      "t_end": 2.25225,
      "relevance": 1.0,
      "description": "Picture a bunch of people gathered in front of a huge ..."
    }
  ]
}
```

Query categories: `scene_description` (1,428), `human_activity` (632), `object_interaction` (555), `emotion` (56) and `behavior` (10).

The queries are split by video, so the two splits share no video:
- **dev**: 987 queries from 24 videos. Use it to choose settings.
- **test**: 1,694 queries from 40 videos. Use it to report results.

The split is computed from a hash of the video name, so it is the same on every machine.

The ready-made index of the 64 videos is in [`metadata/`](metadata). You can reproduce the results without downloading the videos.

## Installation

Python 3.10 is recommended.

```bash
git clone https://github.com/zakariaelidrissi/HiDeCap-RAG.git
cd HiDeCap-RAG

# PyTorch with CUDA first (pick the CUDA version of your GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt
```

On a CPU-only machine, install the CPU build of PyTorch instead and add `--device cpu` to the commands below.

### Download the models

```bash
python models/download_models.py
```

This downloads the models that search needs into `models/Models/`: SBERT, CLIP, the cross-encoder and Whisper. It then checks every large file against its official SHA-256 checksum. Run it again at any time: intact files are kept and damaged ones are downloaded again.

To index new videos, you also need the captioning model (about 15 GB):

```bash
python models/download_models.py LLaVA_NEXT_7B
```

## Usage

Run every command from the root of the repository.

### Reproduce the results

First download the queries into the root of this repository:

```bash
curl -L -o ground_truth_dataset.json https://raw.githubusercontent.com/zakariaelidrissi/HiViD/main/dataset/dataset_labels/for_v_rag/ground_truth_dataset.json
```

Then run the evaluation:

```bash
# Quick check of the setup (first 100 queries)
python -m evaluation.evaluate --index metadata --dataset ground_truth_dataset.json --quick

# Numbers reported in the paper (test split)
python -m evaluation.evaluate --index metadata --dataset ground_truth_dataset.json --split test --output evaluation/eval_results

# Contribution of each component (dev split)
python -m evaluation.evaluate --index metadata --dataset ground_truth_dataset.json --split dev --ablation --output evaluation/eval_results
```

We cleaned the punctuation of some queries after measuring the results above. With this version, Recall@1 on the test split is 86.19% instead of 86.01%.

Each run saves the metrics in a JSON file. It also saves one record per query (`per_query_results_*.json`), so every number can be checked again.

Before searching, the script runs two checks:
- It stops if the index does not match the dataset.
- It stops if the SBERT model does not give the vectors stored in the index. This usually means a damaged download: run `python models/download_models.py` again.

### Reproduce the Charades-STA tests

You need three things:
- the [Charades videos](https://prior.allenai.org/projects/charades) (480p version, about 16 GB)
- the two annotation files `charades_sta_train.txt` and `charades_sta_test.txt`, shared by the [authors of Charades-STA](https://github.com/jiyanggao/TALL)
- the captioning model: `python models/download_models.py LLaVA_NEXT_7B`

Replace `VIDEOS` and `ANNOTATIONS` with your own folders. `dev` is the sample of 200 training videos.

```bash
# 1. The video is known
python -m benchmark.charades_sta index --videos VIDEOS --annotations ANNOTATIONS --split dev
python -m benchmark.charades_sta tune --annotations ANNOTATIONS
python -m benchmark.charades_sta index --videos VIDEOS --annotations ANNOTATIONS --split test
python -m benchmark.charades_sta evaluate --annotations ANNOTATIONS

# 2. The video is not known: build the index (run these four lines for dev, then again with --split test)
python -m benchmark.charades_corpus split --videos VIDEOS --annotations ANNOTATIONS --split dev
python -m benchmark.charades_corpus encode --videos VIDEOS --annotations ANNOTATIONS --split dev
python -m benchmark.charades_corpus caption --videos VIDEOS --annotations ANNOTATIONS --split dev
python -m benchmark.charades_corpus build --annotations ANNOTATIONS --split dev

# Then choose the settings on dev and read the test part
python -m benchmark.charades_search tune --annotations ANNOTATIONS
python -m benchmark.charades_search evaluate --annotations ANNOTATIONS
```

Writing the captions takes several hours on a GPU. You can stop the `index`, `split`, `encode` and `caption` steps at any time and start them again. Our results and settings are saved in `benchmark/charades_sta/` and `benchmark/charades_corpus/`. These commands write in the same folders, so keep a copy if you want to compare.

### Draw the figures

To draw the figures from the results on our own dataset:

```bash
python plot_evaluation_results.py --results evaluation/eval_results --output figures
```

### Search from Python

```python
from inference.videoRAG import VideoRAG

pipeline = VideoRAG(index_path="metadata", device="cuda")

results = pipeline.search(query_text="A man standing in front of an ornate archway", top_k=5)

for r in results:
    print(r["video_id"], r["segment_id"], f'{r["t_start"]:.1f}s to {r["t_end"]:.1f}s', r["overall_score"])
```

Each result also holds its captions, its scene, and its duration. The weights of the four scores are set in `SearchConfig` (in [`dataStructures/data_structures.py`](dataStructures/data_structures.py)), and you can pass your own:

```python
from dataStructures.data_structures import SearchConfig

results = pipeline.search(query_text="...", config=SearchConfig(lexical_weight=0))  # without BM25
```

### Index your own videos

```python
from inference.videoRAG import VideoRAG

pipeline = VideoRAG(build_mode=True, device="cuda")
pipeline.build_index_from_videos(
    video_paths=["videos/video1.mp4", "videos/video2.mp4"],
    video_ids=["video1", "video2"],
    save_path="my_index",
)
```

Then load it with `VideoRAG(index_path="my_index")`.

You can also use the interactive menu to build an index, load one and search it:

```bash
python -m inference.inference
```

## Repository structure

| Folder | Content |
|---|---|
| `hierarchicalDecomposer/` | Splits a video into scenes and clips |
| `multimodalEncoding/` | Dense captions (LLaVA-NeXT-Video), SBERT and CLIP encoders |
| `hierarchicalIndex/` | The three FAISS indexes and their metadata |
| `multimodalQuery/` | Encodes the text query (SBERT and CLIP) |
| `videoRetrieval/` | Scoring (SBERT, BM25, CLIP, context), fusion and cross-encoder re-ranking |
| `inference/` | `VideoRAG` pipeline and interactive menu |
| `evaluation/` | Evaluation script, metrics and saved results |
| `benchmark/` | Charades-STA tests, with their settings and results |
| `dataStructures/` | Shared data classes, model paths and `SearchConfig` |
| `models/` | Download and loading of the models |
| `metadata/` | Ready-made index of the 64 videos |

## Citation

The HiDeCap-RAG paper is under review. Its reference will be added here once it is published.

The videos come from:

```bibtex
@article{elidrissi2026videocaptioning,
  author  = {El Idrissi, Zakaria and Chadi, Mohamed-Amine and Mouchawrab, Samar},
  title   = {Video captioning: a comparative study between {ChatGPT}, {Claude}, and {Gemini}},
  journal = {Multimedia Tools and Applications},
  volume  = {85},
  year    = {2026},
  doi     = {10.1007/s11042-026-21764-y}
}
```

## Authors

- **Zakaria EL IDRISSI**, Mundiapolis University, Casablanca, Morocco
- **Mohamed-Amine CHADI**, Cadi Ayyad University, Marrakech, Morocco
- **Samar MOUCHAWRAB**, Mundiapolis University, Casablanca, Morocco

[1] Z. El Idrissi, M.-A. Chadi, S. Mouchawrab. *Video captioning: a comparative study between ChatGPT, Claude, and Gemini*. Multimedia Tools and Applications, 85, 2026.
